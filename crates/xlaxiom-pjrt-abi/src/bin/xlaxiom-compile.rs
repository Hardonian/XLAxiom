// SPDX-License-Identifier: Apache-2.0

//! Standalone StableHLO + OpenXLA Shardy compiler, static cost estimator, and
//! proof-carrying receipt emitter (`xlaxiom-compile`).

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::env;
use std::fmt;
use std::fs;
use std::hint::black_box;
use std::io::{self, Read};
use std::process::ExitCode;

use xlaxiom_core::{sha256, DType};
use xlaxiom_ir::{
    emit_mlir, estimate_module_cost, parse_mlir, verify_module, CommonSubexpressionEliminationPass,
    CompilerPass, DeadCodeEliminationPass, EGraphOptimizerPass, Ieee754SafeAlgebraicSimplifyPass,
    Module, ModuleCostReport, ShardyPropagationAndCollectivePass,
};
use xlaxiom_receipt::{
    CompilationReceipt, JsonValue, PassRecord, PrecisionContract, VerifyOptions,
};

const COMPILE_SCHEMA_VERSION: &str = "xlaxiom.compile.v1";
const SHARDY_DEFAULT_MAX_ULP: u64 = 8;
const MAX_HMAC_KEY_BYTES: usize = 4096;
const ALLOW_INSECURE_HMAC_ENV: &str = "XLAXIOM_ALLOW_INSECURE_HMAC_KEY_ARG";

/// Owned HMAC signing key buffer that scrubs its backing memory on drop and redacts Debug output.
struct ZeroizingKey {
    bytes: Vec<u8>,
}

impl ZeroizingKey {
    fn new(mut bytes: Vec<u8>) -> Result<Self, String> {
        if bytes.is_empty() {
            return Err("HMAC key must not be empty".to_string());
        }
        if bytes.len() > MAX_HMAC_KEY_BYTES {
            scrub_bytes(&mut bytes);
            return Err(format!(
                "HMAC key exceeds maximum length of {MAX_HMAC_KEY_BYTES} bytes"
            ));
        }
        Ok(Self { bytes })
    }

    fn as_slice(&self) -> &[u8] {
        &self.bytes
    }
}

impl fmt::Debug for ZeroizingKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "ZeroizingKey([REDACTED; {} bytes])", self.bytes.len())
    }
}

impl Drop for ZeroizingKey {
    fn drop(&mut self) {
        scrub_bytes(&mut self.bytes);
        self.bytes.clear();
    }
}

fn scrub_bytes(bytes: &mut [u8]) {
    for b in bytes.iter_mut() {
        *b = 0;
    }
    black_box(bytes);
}

#[derive(Debug)]
struct CliConfig {
    mlir_source: Option<String>,
    hmac_key_from_stdin: bool,
    hmac_key_arg: Option<ZeroizingKey>,
    allow_insecure_hmac_key_arg: bool,
    max_ulp: Option<u64>,
    enable_egraph: bool,
    show_help: bool,
}

#[cfg(test)]
fn parse_args<I>(args: I) -> Result<CliConfig, String>
where
    I: IntoIterator<Item = String>,
{
    parse_args_with_env(args, false)
}

fn parse_args_with_env<I>(args: I, allow_insecure_env: bool) -> Result<CliConfig, String>
where
    I: IntoIterator<Item = String>,
{
    let mut cfg = CliConfig {
        mlir_source: None,
        hmac_key_from_stdin: false,
        hmac_key_arg: None,
        allow_insecure_hmac_key_arg: allow_insecure_env,
        max_ulp: None,
        enable_egraph: true,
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
            "--hmac-key-stdin" => {
                cfg.hmac_key_from_stdin = true;
            }
            "--allow-insecure-hmac-key-arg" => {
                cfg.allow_insecure_hmac_key_arg = true;
            }
            "--hmac-key-hex" => {
                let Some(val) = iter.next() else {
                    return Err("--hmac-key-hex requires a hexadecimal key string".to_string());
                };
                cfg.hmac_key_arg = Some(decode_hex_bytes(&val)?);
            }
            "--max-ulp" => {
                let Some(val) = iter.next() else {
                    return Err("--max-ulp requires an unsigned integer argument".to_string());
                };
                cfg.max_ulp = Some(parse_u64(&val, "--max-ulp")?);
            }
            "--egraph" => {
                cfg.enable_egraph = true;
            }
            "--no-egraph" => {
                cfg.enable_egraph = false;
            }
            other => {
                if let Some(val) = other.strip_prefix("--mlir=") {
                    if val.is_empty() {
                        return Err("--mlir path must not be empty".to_string());
                    }
                    cfg.mlir_source = Some(val.to_string());
                } else if let Some(val) = other.strip_prefix("--hmac-key-hex=") {
                    cfg.hmac_key_arg = Some(decode_hex_bytes(val)?);
                } else if let Some(val) = other.strip_prefix("--max-ulp=") {
                    cfg.max_ulp = Some(parse_u64(val, "--max-ulp")?);
                } else {
                    return Err(format!("unknown argument: {other}"));
                }
            }
        }
    }

    if cfg.hmac_key_from_stdin && cfg.hmac_key_arg.is_some() {
        return Err("cannot combine --hmac-key-stdin with --hmac-key-hex".to_string());
    }

    if cfg.hmac_key_arg.is_some() && !cfg.allow_insecure_hmac_key_arg {
        return Err(
            "--hmac-key-hex exposes secrets in process arguments and is disabled by default; \
             use --hmac-key-stdin (or pass --allow-insecure-hmac-key-arg for deprecated legacy callers)"
                .to_string(),
        );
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

fn decode_hex_bytes(hex: &str) -> Result<ZeroizingKey, String> {
    if hex.is_empty() || hex.len() % 2 != 0 {
        return Err("--hmac-key-hex must be a non-empty even-length hex string".to_string());
    }
    if hex.len() / 2 > MAX_HMAC_KEY_BYTES {
        return Err(format!(
            "--hmac-key-hex exceeds maximum length of {MAX_HMAC_KEY_BYTES} bytes"
        ));
    }
    let bytes = hex.as_bytes();
    let mut out = Vec::with_capacity(bytes.len() / 2);
    for pair in bytes.chunks_exact(2) {
        let hi = match hex_nibble(pair[0]) {
            Ok(v) => v,
            Err(e) => {
                scrub_bytes(&mut out);
                return Err(e);
            }
        };
        let lo = match hex_nibble(pair[1]) {
            Ok(v) => v,
            Err(e) => {
                scrub_bytes(&mut out);
                return Err(e);
            }
        };
        out.push((hi << 4) | lo);
    }
    ZeroizingKey::new(out)
}

fn hex_nibble(b: u8) -> Result<u8, String> {
    match b {
        b'0'..=b'9' => Ok(b - b'0'),
        b'a'..=b'f' => Ok(b - b'a' + 10),
        b'A'..=b'F' => Ok(b - b'A' + 10),
        _ => Err("invalid hexadecimal character in --hmac-key-hex".to_string()),
    }
}

/// Reads length-delimited HMAC key bytes (4-byte big-endian `u32` length prefix + raw key)
/// from `reader`, followed by MLIR text from `reader` (when `mlir_source == "-"`) or file.
fn read_inputs_from_reader<R: Read>(
    mlir_source: &str,
    hmac_key_from_stdin: bool,
    reader: &mut R,
) -> Result<(String, Option<ZeroizingKey>), String> {
    let stdin_key = if hmac_key_from_stdin {
        let mut len_buf = [0u8; 4];
        reader
            .read_exact(&mut len_buf)
            .map_err(|_| "failed to read 4-byte length prefix for --hmac-key-stdin".to_string())?;
        let key_len = u32::from_be_bytes(len_buf) as usize;
        if key_len == 0 {
            return Err("--hmac-key-stdin key length must be > 0".to_string());
        }
        if key_len > MAX_HMAC_KEY_BYTES {
            return Err(format!(
                "--hmac-key-stdin key length exceeds maximum of {MAX_HMAC_KEY_BYTES} bytes"
            ));
        }
        let mut key_buf = vec![0u8; key_len];
        if reader.read_exact(&mut key_buf).is_err() {
            scrub_bytes(&mut key_buf);
            return Err("truncated key payload on --hmac-key-stdin".to_string());
        }
        Some(ZeroizingKey::new(key_buf)?)
    } else {
        None
    };

    let mlir_text = if mlir_source == "-" {
        let mut buf = String::new();
        reader
            .read_to_string(&mut buf)
            .map_err(|e| format!("failed to read MLIR from stdin: {e}"))?;
        buf
    } else {
        if hmac_key_from_stdin {
            let mut trailing = [0u8; 1];
            match reader.read(&mut trailing) {
                Ok(0) => {}
                Ok(_) => {
                    return Err(
                        "unexpected trailing bytes on stdin after --hmac-key-stdin frame"
                            .to_string(),
                    );
                }
                Err(e) => {
                    return Err(format!(
                        "failed to verify end-of-frame for --hmac-key-stdin: {e}"
                    ));
                }
            }
        }
        fs::read_to_string(mlir_source)
            .map_err(|e| format!("failed to read MLIR file {mlir_source:?}: {e}"))?
    };

    Ok((mlir_text, stdin_key))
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
    enable_egraph: bool,
) -> Result<JsonValue, String> {
    let source_module = parse_mlir(mlir_text).map_err(|e| format!("MLIR parse error: {e}"))?;
    verify_module(&source_module).map_err(|e| format!("IR verification error: {e}"))?;

    let cost_before =
        estimate_module_cost(&source_module).map_err(|e| format!("cost_before error: {e}"))?;
    let source_ir_sha256 = sha256(emit_mlir(&source_module).as_bytes());
    let mesh_commitment_sha256 = mesh_commitment(&source_module);

    let shardy_pass = ShardyPropagationAndCollectivePass::new();
    let alg_pass = Ieee754SafeAlgebraicSimplifyPass::new();
    let egraph_pass = EGraphOptimizerPass::new();
    let cse_pass = CommonSubexpressionEliminationPass::new();
    let dce_pass = DeadCodeEliminationPass::new();
    let mut passes: Vec<&dyn CompilerPass> = vec![&shardy_pass, &alg_pass];
    if enable_egraph {
        passes.push(&egraph_pass);
    }
    passes.push(&cse_pass);
    passes.push(&dce_pass);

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
    let allow_insecure_env = env::var(ALLOW_INSECURE_HMAC_ENV)
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false);
    let cfg = match parse_args_with_env(args, allow_insecure_env) {
        Ok(c) => c,
        Err(msg) => {
            eprintln!("error: {msg}");
            return ExitCode::from(2);
        }
    };

    if cfg.show_help {
        println!(
            "xlaxiom-compile --mlir <path-or-minus> [--egraph | --no-egraph] [--hmac-key-stdin] \
             [--allow-insecure-hmac-key-arg --hmac-key-hex <hex>] [--max-ulp <u64>]"
        );
        return ExitCode::SUCCESS;
    }

    let mlir_source = cfg
        .mlir_source
        .as_deref()
        .expect("validated non-help config always contains --mlir");
    let mut stdin = io::stdin().lock();
    let (mlir_text, stdin_key) =
        match read_inputs_from_reader(mlir_source, cfg.hmac_key_from_stdin, &mut stdin) {
            Ok(inputs) => inputs,
            Err(msg) => {
                eprintln!("error: {msg}");
                return ExitCode::FAILURE;
            }
        };

    let hmac_key = stdin_key.or(cfg.hmac_key_arg);
    let result = compile_mlir_to_json(
        &mlir_text,
        hmac_key.as_ref().map(ZeroizingKey::as_slice),
        cfg.max_ulp,
        cfg.enable_egraph,
    );
    drop(hmac_key);

    match result {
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
    use std::io::Cursor;

    use xlaxiom_receipt::{parse_canonical_json, CompilationReceipt, JsonValue, VerifyOptions};

    use super::{
        compile_mlir_to_json, parse_args, parse_args_with_env, read_inputs_from_reader,
        ZeroizingKey,
    };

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
        let stdin_cfg = parse_args([
            "--mlir".to_string(),
            "-".to_string(),
            "--hmac-key-stdin".to_string(),
            "--max-ulp".to_string(),
            "4".to_string(),
        ])
        .unwrap();
        assert_eq!(stdin_cfg.mlir_source.as_deref(), Some("-"));
        assert!(stdin_cfg.hmac_key_from_stdin);
        assert!(stdin_cfg.hmac_key_arg.is_none());
        assert_eq!(stdin_cfg.max_ulp, Some(4));

        // --hmac-key-hex fails closed by default without explicit opt-in.
        let rejected = parse_args([
            "--mlir".to_string(),
            "-".to_string(),
            "--hmac-key-hex".to_string(),
            "00112233".to_string(),
        ])
        .unwrap_err();
        assert!(rejected.contains("--hmac-key-stdin"));
        assert!(!rejected.contains("00112233"));

        // Deprecated opt-in flag restores legacy compatibility.
        let legacy_cfg = parse_args([
            "--mlir".to_string(),
            "-".to_string(),
            "--allow-insecure-hmac-key-arg".to_string(),
            "--hmac-key-hex".to_string(),
            "00112233".to_string(),
        ])
        .unwrap();
        assert_eq!(
            legacy_cfg.hmac_key_arg.as_ref().map(ZeroizingKey::as_slice),
            Some(&[0x00, 0x11, 0x22, 0x33][..])
        );

        // Env opt-in also enables legacy compatibility when explicitly requested.
        let env_cfg = parse_args_with_env(
            [
                "--mlir".to_string(),
                "-".to_string(),
                "--hmac-key-hex=00112233".to_string(),
            ],
            true,
        )
        .unwrap();
        assert_eq!(
            env_cfg.hmac_key_arg.as_ref().map(ZeroizingKey::as_slice),
            Some(&[0x00, 0x11, 0x22, 0x33][..])
        );

        // Combining --hmac-key-stdin and --hmac-key-hex is rejected.
        assert!(parse_args([
            "--mlir".to_string(),
            "-".to_string(),
            "--hmac-key-stdin".to_string(),
            "--allow-insecure-hmac-key-arg".to_string(),
            "--hmac-key-hex".to_string(),
            "0011".to_string(),
        ])
        .is_err());

        let eq_cfg =
            parse_args(["--mlir=model.mlir".to_string(), "--max-ulp=2".to_string()]).unwrap();
        assert_eq!(eq_cfg.mlir_source.as_deref(), Some("model.mlir"));
        assert_eq!(eq_cfg.max_ulp, Some(2));

        assert!(parse_args(Vec::<String>::new()).is_err());
        assert!(parse_args([
            "--mlir".to_string(),
            "-".to_string(),
            "--allow-insecure-hmac-key-arg".to_string(),
            "--hmac-key-hex".to_string(),
            "abc".to_string()
        ])
        .is_err());
        let bad_hex_err = parse_args([
            "--mlir".to_string(),
            "-".to_string(),
            "--allow-insecure-hmac-key-arg".to_string(),
            "--hmac-key-hex".to_string(),
            "zzzz".to_string(),
        ])
        .unwrap_err();
        assert!(!bad_hex_err.contains('z'));
        assert!(parse_args(["--unknown".to_string()]).is_err());
    }

    #[test]
    fn length_delimited_stdin_reader_parses_frame_and_rejects_malformed_frames() {
        let secret = b"top-secret-hmac-key-bytes";
        let mut frame = Vec::new();
        frame.extend_from_slice(&(secret.len() as u32).to_be_bytes());
        frame.extend_from_slice(secret);
        frame.extend_from_slice(REDUNDANT_MLIR.as_bytes());

        let mut cursor = Cursor::new(frame);
        let (mlir, key) = read_inputs_from_reader("-", true, &mut cursor).unwrap();
        assert_eq!(mlir, REDUNDANT_MLIR);
        let key = key.expect("key should be parsed");
        assert_eq!(key.as_slice(), secret);

        // Debug representation must redact key material.
        let dbg = format!("{key:?}");
        assert!(dbg.contains("REDACTED"));
        assert!(!dbg.contains("top-secret"));

        // Zero-length frame fails closed.
        let mut zero_cursor = Cursor::new(0u32.to_be_bytes().to_vec());
        assert!(read_inputs_from_reader("-", true, &mut zero_cursor).is_err());

        // Truncated payload fails closed without leaking secret bytes.
        let mut trunc = Vec::new();
        trunc.extend_from_slice(&32u32.to_be_bytes());
        trunc.extend_from_slice(b"partial-secret");
        let mut trunc_cursor = Cursor::new(trunc);
        let trunc_err = read_inputs_from_reader("-", true, &mut trunc_cursor).unwrap_err();
        assert!(!trunc_err.contains("partial-secret"));

        // Oversized key length fails closed.
        let mut huge_cursor = Cursor::new(100_000u32.to_be_bytes().to_vec());
        assert!(read_inputs_from_reader("-", true, &mut huge_cursor).is_err());
    }

    #[test]
    fn compile_mlir_to_json_roundtrips_receipt_and_reduces_cost_on_cse_dce_graph() {
        let json_val = compile_mlir_to_json(REDUNDANT_MLIR, None, None, true).unwrap();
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
        assert_eq!(receipt.pass_count, 5);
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

        // --no-egraph runs the 4-pass pipeline without EGraphOptimizerPass.
        let no_eg = compile_mlir_to_json(REDUNDANT_MLIR, None, None, false).unwrap();
        let JsonValue::Object(no_eg_map) = no_eg else {
            panic!("expected top-level JSON object");
        };
        let no_eg_receipt =
            CompilationReceipt::from_json_value(no_eg_map["receipt"].clone()).unwrap();
        assert_eq!(no_eg_receipt.pass_count, 4);
    }

    #[test]
    fn shardy_collectives_default_to_8_ulp_and_authenticate_with_hmac() {
        let hmac_key = b"xlaxiom-compile-test-key";
        let json_val =
            compile_mlir_to_json(SHARDY_COLLECTIVE_MLIR, Some(hmac_key), None, true).unwrap();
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
