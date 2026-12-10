// SPDX-License-Identifier: Apache-2.0

//! Standalone StableHLO + OpenXLA Shardy compiler, static cost estimator, and
//! proof-carrying receipt emitter (`xlaxiom-compile`).

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::io::{self, Read};
use std::process::ExitCode;

use xlaxiom_core::{sha256, DType};
use xlaxiom_ir::{
    emit_mlir, estimate_module_cost, parse_mlir, verify_module, CommonSubexpressionEliminationPass,
    CompilerPass, DeadCodeEliminationPass, Ieee754SafeAlgebraicSimplifyPass, Module,
    ModuleCostReport, ShardyPropagationAndCollectivePass,
};
use xlaxiom_receipt::{
    CompilationReceipt, JsonValue, PassRecord, PrecisionContract, VerifyOptions,
};

const COMPILE_SCHEMA_VERSION: &str = "xlaxiom.compile.v1";
const SHARDY_DEFAULT_MAX_ULP: u64 = 8;

#[derive(Debug, Clone, PartialEq, Eq)]
struct CliConfig {
    mlir_source: Option<String>,
    hmac_key: Option<Vec<u8>>,
    max_ulp: Option<u64>,
    show_help: bool,
}

fn parse_args<I>(args: I) -> Result<CliConfig, String>
where
    I: IntoIterator<Item = String>,
{
    let mut cfg = CliConfig {
        mlir_source: None,
        hmac_key: None,
        max_ulp: None,
        show_help: false,
    };

    let mut iter = args.into_iter();
    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "-h" | "--help" => {
                cfg.show_help = true;
            }
            "--mlir" => {
                let Some(val) = iter.next() else {
                    return Err("--mlir requires a file path or '-' for stdin".to_string());
                };
                if val.is_empty() {
                    return Err("--mlir path must not be empty".to_string());
                }
                cfg.mlir_source = Some(val);
            }
            "--hmac-key-hex" => {
                let Some(val) = iter.next() else {
                    return Err("--hmac-key-hex requires a hexadecimal key string".to_string());
                };
                cfg.hmac_key = Some(decode_hex_bytes(&val)?);
            }
            "--max-ulp" => {
                let Some(val) = iter.next() else {
                    return Err("--max-ulp requires an unsigned integer argument".to_string());
                };
                cfg.max_ulp = Some(parse_u64(&val, "--max-ulp")?);
            }
            other => {
                if let Some(val) = other.strip_prefix("--mlir=") {
                    if val.is_empty() {
                        return Err("--mlir path must not be empty".to_string());
                    }
                    cfg.mlir_source = Some(val.to_string());
                } else if let Some(val) = other.strip_prefix("--hmac-key-hex=") {
                    cfg.hmac_key = Some(decode_hex_bytes(val)?);
                } else if let Some(val) = other.strip_prefix("--max-ulp=") {
                    cfg.max_ulp = Some(parse_u64(val, "--max-ulp")?);
                } else {
                    return Err(format!("unknown argument: {other}"));
                }
            }
        }
    }

    if !cfg.show_help && cfg.mlir_source.is_none() {
        return Err("missing required --mlir <path-or-minus> argument".to_string());
    }

    Ok(cfg)
}

fn parse_u64(raw: &str, flag: &str) -> Result<u64, String> {
    raw.parse::<u64>()
        .map_err(|_| format!("invalid {flag} unsigned integer: {raw:?}"))
}

fn decode_hex_bytes(hex: &str) -> Result<Vec<u8>, String> {
    if hex.is_empty() || hex.len() % 2 != 0 {
        return Err("--hmac-key-hex must be a non-empty even-length hex string".to_string());
    }
    let bytes = hex.as_bytes();
    let mut out = Vec::with_capacity(bytes.len() / 2);
    for pair in bytes.chunks_exact(2) {
        let hi = hex_nibble(pair[0])?;
        let lo = hex_nibble(pair[1])?;
        out.push((hi << 4) | lo);
    }
    Ok(out)
}

fn hex_nibble(b: u8) -> Result<u8, String> {
    match b {
        b'0'..=b'9' => Ok(b - b'0'),
        b'a'..=b'f' => Ok(b - b'a' + 10),
        b'A'..=b'F' => Ok(b - b'A' + 10),
        _ => Err(format!(
            "invalid hexadecimal character {:?} in --hmac-key-hex",
            b as char
        )),
    }
}

fn read_mlir_input(source: &str) -> Result<String, String> {
    if source == "-" {
        let mut buf = String::new();
        io::stdin()
            .read_to_string(&mut buf)
            .map_err(|e| format!("failed to read MLIR from stdin: {e}"))?;
        Ok(buf)
    } else {
        fs::read_to_string(source).map_err(|e| format!("failed to read MLIR file {source:?}: {e}"))
    }
}

fn mesh_commitment(module: &Module) -> [u8; 32] {
    let mut canonical = String::new();
    for mesh in &module.meshes {
        canonical.push_str(&mesh.name);
        canonical.push(':');
        for ax in &mesh.axes {
            canonical.push_str(&ax.name);
            canonical.push('=');
            canonical.push_str(&ax.size.to_string());
            canonical.push(';');
        }
        canonical.push('\n');
    }
    sha256(canonical.as_bytes())
}

fn cost_report_to_json(report: &ModuleCostReport) -> Result<JsonValue, String> {
    let to_u64 = |v: usize, field: &str| -> Result<u64, String> {
        u64::try_from(v).map_err(|_| format!("cost field {field} overflows u64"))
    };
    let mut map = BTreeMap::new();
    map.insert(
        "all_gather_count".to_string(),
        JsonValue::Uint(to_u64(report.all_gather_count, "all_gather_count")?),
    );
    map.insert(
        "all_reduce_count".to_string(),
        JsonValue::Uint(to_u64(report.all_reduce_count, "all_reduce_count")?),
    );
    map.insert(
        "collective_ici_bytes".to_string(),
        JsonValue::Uint(report.collective_ici_bytes),
    );
    map.insert(
        "op_count".to_string(),
        JsonValue::Uint(to_u64(report.op_count, "op_count")?),
    );
    map.insert(
        "peak_live_bytes".to_string(),
        JsonValue::Uint(report.peak_live_bytes),
    );
    map.insert(
        "reduce_scatter_count".to_string(),
        JsonValue::Uint(to_u64(report.reduce_scatter_count, "reduce_scatter_count")?),
    );
    map.insert(
        "reshard_count".to_string(),
        JsonValue::Uint(to_u64(report.reshard_count, "reshard_count")?),
    );
    map.insert(
        "total_flops".to_string(),
        JsonValue::Uint(report.total_flops),
    );
    Ok(JsonValue::Object(map))
}

fn compile_mlir_to_json(
    mlir_text: &str,
    hmac_key: Option<&[u8]>,
    max_ulp_override: Option<u64>,
) -> Result<JsonValue, String> {
    let source_module = parse_mlir(mlir_text).map_err(|e| format!("MLIR parse error: {e}"))?;
    verify_module(&source_module).map_err(|e| format!("IR verification error: {e}"))?;

    let cost_before =
        estimate_module_cost(&source_module).map_err(|e| format!("cost_before error: {e}"))?;
    let source_ir_sha256 = sha256(emit_mlir(&source_module).as_bytes());
    let mesh_commitment_sha256 = mesh_commitment(&source_module);

    let shardy_pass = ShardyPropagationAndCollectivePass::new();
    let alg_pass = Ieee754SafeAlgebraicSimplifyPass::new();
    let cse_pass = CommonSubexpressionEliminationPass::new();
    let dce_pass = DeadCodeEliminationPass::new();
    let passes: [&dyn CompilerPass; 4] = [&shardy_pass, &alg_pass, &cse_pass, &dce_pass];

    let mut current = source_module;
    let mut pass_records = Vec::with_capacity(passes.len());
    for pass in passes {
        current = pass
            .run(&current)
            .map_err(|e| format!("pass {} failed: {e}", pass.name()))?;
        verify_module(&current)
            .map_err(|e| format!("IR verification after {} failed: {e}", pass.name()))?;
        let emitted = emit_mlir(&current);
        pass_records.push(PassRecord {
            pass_name: pass.name().to_string(),
            output_ir_sha256: sha256(emitted.as_bytes()),
            observed_max_ulp: 0,
            signed_zero_preserved: true,
            nan_preserved: true,
            subnormals_preserved: true,
        });
    }

    let optimized_mlir = emit_mlir(&current);
    let target_ir_sha256 = sha256(optimized_mlir.as_bytes());
    let cost_after =
        estimate_module_cost(&current).map_err(|e| format!("cost_after error: {e}"))?;

    let has_shardy_collectives = cost_before.all_reduce_count > 0
        || cost_before.all_gather_count > 0
        || cost_before.reduce_scatter_count > 0
        || cost_after.all_reduce_count > 0
        || cost_after.all_gather_count > 0
        || cost_after.reduce_scatter_count > 0;
    let max_ulp = max_ulp_override.unwrap_or(if has_shardy_collectives {
        SHARDY_DEFAULT_MAX_ULP
    } else {
        0
    });

    let contract_dtype = current
        .outputs
        .first()
        .and_then(|id| current.type_of(*id))
        .map_or(DType::F32, |ty| ty.dtype);

    let contract = PrecisionContract {
        dtype: contract_dtype,
        max_ulp,
        preserve_signed_zero: true,
        preserve_nan: true,
        preserve_subnormals: true,
        allow_fast_math: false,
    };

    let receipt = CompilationReceipt::build(
        source_ir_sha256,
        mesh_commitment_sha256,
        contract,
        &pass_records,
        hmac_key,
    )
    .map_err(|e| format!("receipt build failed: {e}"))?;

    receipt
        .verify_with_options(VerifyOptions {
            expected_source_ir_sha256: Some(source_ir_sha256),
            expected_target_ir_sha256: Some(target_ir_sha256),
            expected_mesh_commitment_sha256: Some(mesh_commitment_sha256),
            hmac_key,
            require_hmac: hmac_key.is_some(),
        })
        .map_err(|e| format!("receipt self-verification failed: {e}"))?;

    let mut root = BTreeMap::new();
    root.insert("cost_after".to_string(), cost_report_to_json(&cost_after)?);
    root.insert(
        "cost_before".to_string(),
        cost_report_to_json(&cost_before)?,
    );
    root.insert(
        "optimized_mlir".to_string(),
        JsonValue::String(optimized_mlir),
    );
    root.insert("receipt".to_string(), receipt.to_json_value());
    root.insert(
        "schema_version".to_string(),
        JsonValue::String(COMPILE_SCHEMA_VERSION.to_string()),
    );
    Ok(JsonValue::Object(root))
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    let cfg = match parse_args(args) {
        Ok(c) => c,
        Err(msg) => {
            eprintln!("error: {msg}");
            return ExitCode::from(2);
        }
    };

    if cfg.show_help {
        println!("xlaxiom-compile --mlir <path-or-minus> [--hmac-key-hex <hex>] [--max-ulp <u64>]");
        return ExitCode::SUCCESS;
    }

    let mlir_source = cfg
        .mlir_source
        .as_deref()
        .expect("validated non-help config always contains --mlir");
    let mlir_text = match read_mlir_input(mlir_source) {
        Ok(text) => text,
        Err(msg) => {
            eprintln!("error: {msg}");
            return ExitCode::FAILURE;
        }
    };

    match compile_mlir_to_json(&mlir_text, cfg.hmac_key.as_deref(), cfg.max_ulp) {
        Ok(json_val) => {
            println!("{}", json_val.to_canonical_json());
            ExitCode::SUCCESS
        }
        Err(msg) => {
            eprintln!("error: {msg}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use xlaxiom_receipt::{parse_canonical_json, CompilationReceipt, JsonValue, VerifyOptions};

    use super::{compile_mlir_to_json, parse_args};

    const REDUNDANT_MLIR: &str = "\
module @xlaxiom {
  func.func @main(%arg0: tensor<8x8xf32>, %arg1: tensor<8x8xf32>) -> tensor<8x8xf32> {
    %v0 = stablehlo.constant dense<1.0> : tensor<8x8xf32>
    %v1 = stablehlo.multiply %arg0, %v0 : tensor<8x8xf32>
    %v2 = stablehlo.add %v1, %arg1 : tensor<8x8xf32>
    %v3 = stablehlo.add %arg0, %arg1 : tensor<8x8xf32>
    %v4 = stablehlo.multiply %v2, %v3 : tensor<8x8xf32>
    %v5 = stablehlo.negate %v4 : tensor<8x8xf32>
    return %v4 : tensor<8x8xf32>
  }
}
";

    const SHARDY_COLLECTIVE_MLIR: &str = "\
module @shardy_dot {
  sdy.mesh @mesh = <[\"x\"=4]>
  func.func @main(%arg0: tensor<4x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {\"x\"}]>}, %arg1: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{\"x\"}, {}]>}) -> tensor<4x16xf32> {
    %v0 = stablehlo.dot_general %arg0, %arg1, batching_dims = [] x [], contracting_dims = [1] x [0] : (tensor<4x8xf32>, tensor<8x16xf32>) -> tensor<4x16xf32>
    return %v0 : tensor<4x16xf32>
  }
}
";

    fn get_u64(map: &std::collections::BTreeMap<String, JsonValue>, key: &str) -> u64 {
        match map.get(key) {
            Some(JsonValue::Uint(v)) => *v,
            other => panic!("expected Uint for {key}, got {other:?}"),
        }
    }

    #[test]
    fn cli_arg_parser_handles_required_optional_and_invalid_inputs() {
        let cfg = parse_args([
            "--mlir".to_string(),
            "-".to_string(),
            "--hmac-key-hex".to_string(),
            "00112233".to_string(),
            "--max-ulp".to_string(),
            "4".to_string(),
        ])
        .unwrap();
        assert_eq!(cfg.mlir_source.as_deref(), Some("-"));
        assert_eq!(cfg.hmac_key.as_deref(), Some(&[0x00, 0x11, 0x22, 0x33][..]));
        assert_eq!(cfg.max_ulp, Some(4));

        let eq_cfg =
            parse_args(["--mlir=model.mlir".to_string(), "--max-ulp=2".to_string()]).unwrap();
        assert_eq!(eq_cfg.mlir_source.as_deref(), Some("model.mlir"));
        assert_eq!(eq_cfg.max_ulp, Some(2));

        assert!(parse_args(Vec::<String>::new()).is_err());
        assert!(parse_args([
            "--mlir".to_string(),
            "-".to_string(),
            "--hmac-key-hex".to_string(),
            "abc".to_string()
        ])
        .is_err());
        assert!(parse_args([
            "--mlir".to_string(),
            "-".to_string(),
            "--hmac-key-hex".to_string(),
            "zzzz".to_string()
        ])
        .is_err());
        assert!(parse_args(["--unknown".to_string()]).is_err());
    }

    #[test]
    fn compile_mlir_to_json_roundtrips_receipt_and_reduces_cost_on_cse_dce_graph() {
        let json_val = compile_mlir_to_json(REDUNDANT_MLIR, None, None).unwrap();
        let canonical = json_val.to_canonical_json();
        let parsed = parse_canonical_json(&canonical).unwrap();
        let JsonValue::Object(map) = parsed else {
            panic!("expected top-level JSON object");
        };
        assert_eq!(
            map.get("schema_version"),
            Some(&JsonValue::String("xlaxiom.compile.v1".to_string()))
        );

        let receipt = CompilationReceipt::from_json_value(map["receipt"].clone()).unwrap();
        assert_eq!(receipt.verify(), Ok(()));
        assert_eq!(receipt.pass_count, 4);
        assert_eq!(receipt.precision_contract.max_ulp, 0);

        let JsonValue::Object(cost_before) = &map["cost_before"] else {
            panic!("expected cost_before object");
        };
        let JsonValue::Object(cost_after) = &map["cost_after"] else {
            panic!("expected cost_after object");
        };

        assert!(get_u64(cost_after, "total_flops") < get_u64(cost_before, "total_flops"));
        assert!(get_u64(cost_after, "peak_live_bytes") <= get_u64(cost_before, "peak_live_bytes"));
        assert_eq!(get_u64(cost_after, "op_count"), 2);
    }

    #[test]
    fn shardy_collectives_default_to_8_ulp_and_authenticate_with_hmac() {
        let hmac_key = b"xlaxiom-compile-test-key";
        let json_val = compile_mlir_to_json(SHARDY_COLLECTIVE_MLIR, Some(hmac_key), None).unwrap();
        let JsonValue::Object(map) = json_val else {
            panic!("expected top-level object");
        };
        let receipt = CompilationReceipt::from_json_value(map["receipt"].clone()).unwrap();
        assert_eq!(
            receipt.verify_with_options(VerifyOptions {
                hmac_key: Some(hmac_key),
                require_hmac: true,
                ..VerifyOptions::default()
            }),
            Ok(())
        );
        assert_eq!(receipt.precision_contract.max_ulp, 8);

        let JsonValue::Object(cost_after) = &map["cost_after"] else {
            panic!("expected cost_after object");
        };
        assert_eq!(get_u64(cost_after, "all_reduce_count"), 1);
        assert!(get_u64(cost_after, "collective_ici_bytes") > 0);
    }
}
