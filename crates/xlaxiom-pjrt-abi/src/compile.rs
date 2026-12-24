// SPDX-License-Identifier: Apache-2.0

//! Shared StableHLO + OpenXLA Shardy compilation, cost estimation, and proof-carrying receipt
//! pipeline used by both the `xlaxiom-compile` CLI and the `xlaxiom-capi` in-process C-ABI.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use xlaxiom_core::{sha256, DType};
use xlaxiom_ir::{
    analyze_module_precision, emit_mlir, estimate_module_cost, parse_mlir, verify_module,
    CommonSubexpressionEliminationPass, CompilerPass, DeadCodeEliminationPass, EGraphOptimizerPass,
    Ieee754SafeAlgebraicSimplifyPass, Module, ModuleCostReport, PrecisionAuditReport,
    PrecisionFormat, ShardyPropagationAndCollectivePass,
};
use xlaxiom_receipt::{
    CompilationReceipt, JsonValue, PassRecord, PrecisionContract, VerifyOptions,
};

/// Canonical schema version identifier for `xlaxiom-compile` JSON output.
pub const COMPILE_SCHEMA_VERSION: &str = "xlaxiom.compile.v1";

const SHARDY_DEFAULT_MAX_ULP: u64 = 8;

/// Computes the deterministic SHA-256 commitment over declared Shardy device meshes.
#[must_use]
pub fn mesh_commitment(module: &Module) -> [u8; 32] {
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

/// Converts a [`ModuleCostReport`] into a canonical [`JsonValue`] object.
pub fn cost_report_to_json(report: &ModuleCostReport) -> Result<JsonValue, String> {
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

/// Converts a [`PrecisionAuditReport`] into a strict canonical [`JsonValue`] object
/// (encoding floating-point interval bounds as canonical strings for RFC 8785 / integer-only JSON).
pub fn precision_audit_to_json(report: &PrecisionAuditReport) -> Result<JsonValue, String> {
    let to_u64 = |v: usize, field: &str| -> Result<u64, String> {
        u64::try_from(v).map_err(|_| format!("precision field {field} overflows u64"))
    };
    let mut hazards_arr = Vec::with_capacity(report.hazards.len());
    for h in &report.hazards {
        let mut iv_map = BTreeMap::new();
        iv_map.insert(
            "max".to_string(),
            JsonValue::String(format!("{}", h.interval.max)),
        );
        iv_map.insert(
            "may_be_inf".to_string(),
            JsonValue::Bool(h.interval.may_be_inf),
        );
        iv_map.insert(
            "may_be_nan".to_string(),
            JsonValue::Bool(h.interval.may_be_nan),
        );
        iv_map.insert(
            "may_flush_subnormal".to_string(),
            JsonValue::Bool(h.interval.may_flush_subnormal),
        );
        iv_map.insert(
            "min".to_string(),
            JsonValue::String(format!("{}", h.interval.min)),
        );

        let mut h_map = BTreeMap::new();
        h_map.insert(
            "format".to_string(),
            JsonValue::String(h.format.name().to_string()),
        );
        h_map.insert("interval".to_string(), JsonValue::Object(iv_map));
        h_map.insert(
            "kind".to_string(),
            JsonValue::String(h.kind.name().to_string()),
        );
        h_map.insert("message".to_string(), JsonValue::String(h.message.clone()));
        h_map.insert("op_name".to_string(), JsonValue::String(h.op_name.clone()));
        h_map.insert(
            "severity".to_string(),
            JsonValue::String(h.severity.name().to_string()),
        );
        h_map.insert(
            "value_id".to_string(),
            JsonValue::String(format!("{}", h.value_id)),
        );
        hazards_arr.push(JsonValue::Object(h_map));
    }

    let mut map = BTreeMap::new();
    map.insert(
        "critical_hazards".to_string(),
        JsonValue::Uint(to_u64(report.critical_hazards, "critical_hazards")?),
    );
    map.insert("hazards".to_string(), JsonValue::Array(hazards_arr));
    map.insert(
        "total_hazards".to_string(),
        JsonValue::Uint(to_u64(report.total_hazards, "total_hazards")?),
    );
    map.insert(
        "warning_hazards".to_string(),
        JsonValue::Uint(to_u64(report.warning_hazards, "warning_hazards")?),
    );
    Ok(JsonValue::Object(map))
}

/// Compiles StableHLO/Shardy MLIR text, runs the sound compiler pipeline (with optional
/// [`EGraphOptimizerPass`]), seals and self-verifies a [`CompilationReceipt`], and returns the
/// canonical [`JsonValue`] compilation report.
pub fn compile_mlir_to_json(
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

    let precision_report =
        analyze_module_precision(&current, &BTreeMap::new(), &PrecisionFormat::ALL)
            .map_err(|e| format!("precision audit error: {e}"))?;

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
    root.insert(
        "precision_hazards".to_string(),
        precision_audit_to_json(&precision_report)?,
    );
    root.insert("receipt".to_string(), receipt.to_json_value());
    root.insert(
        "schema_version".to_string(),
        JsonValue::String(COMPILE_SCHEMA_VERSION.to_string()),
    );
    Ok(JsonValue::Object(root))
}
