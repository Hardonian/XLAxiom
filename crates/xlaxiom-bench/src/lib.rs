// SPDX-License-Identifier: Apache-2.0

//! Deterministic Rust compiler, receipt, and PJRT SRAM performance benchmark gate.

#![forbid(unsafe_code)]

pub mod json_io;

use std::collections::BTreeSet;
use std::hint::black_box;
use std::time::Instant;

use xlaxiom_core::{
    f32_to_bf16_bits_rne, hex_encode, sha256, ulp_distance_f32, ulp_distance_f64, Sha256,
    SplitMix64,
};
use xlaxiom_ir::{
    emit_mlir, eval_reference, parse_mlir, run_passes, CommonSubexpressionEliminationPass,
    CompilerPass, DeadCodeEliminationPass, Ieee754SafeAlgebraicSimplifyPass,
    ShardyPropagationAndCollectivePass, TensorValue,
};
use xlaxiom_pjrt_abi::SafePjrtClient;
use xlaxiom_receipt::{deterministic_sample_receipt, CompilationReceipt};

/// Benchmark JSON schema identifier.
pub const BENCH_SCHEMA_VERSION: &str = "xlaxiom.bench.v1";

/// Canonical Rust CPU benchmark backend identifier.
pub const BENCH_BACKEND: &str = "xlaxiom-rust-cpu";

/// Fixed measured sample count per workload.
pub const DEFAULT_MEASUREMENTS: usize = 15;

/// Fixed warmup sample count per workload.
pub const DEFAULT_WARMUP: usize = 3;

/// Conservative regression ceiling (`3.0` => up to 4x baseline median permitted under CI load).
pub const DEFAULT_MAX_RELATIVE_REGRESSION: f64 = 3.0;

/// Fixed SRAM budget for `pjrt_abi.sram_compile_execute`.
pub const DEFAULT_SRAM_BUDGET_BYTES: usize = 32768;

/// Single workload benchmark record matching `xlaxiom.performance.compare_benchmarks`.
#[derive(Debug, Clone, PartialEq)]
pub struct WorkloadRecord {
    pub name: String,
    pub schema_version: String,
    pub backend: String,
    pub workload_sha256: String,
    pub measurements: usize,
    pub median_ms: f64,
    pub p95_ms: f64,
    pub ops_per_sec: f64,
    pub peak_sram_bytes: usize,
    pub sram_budget_bytes: usize,
    pub heap_allocations_in_sram_path: usize,
}

/// Complete benchmark suite output matching `benchmarks/baseline.json`.
#[derive(Debug, Clone, PartialEq)]
pub struct BenchmarkSuiteReport {
    pub schema_version: String,
    pub backend: String,
    pub measurements: usize,
    pub workloads: Vec<WorkloadRecord>,
}

/// Configuration controlling warmup, sample count, and inner iteration multiplier.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BenchConfig {
    pub warmup_runs: usize,
    pub measurements: usize,
    pub inner_multiplier: usize,
    pub inner_divisor: usize,
    pub sram_budget_bytes: usize,
}

impl Default for BenchConfig {
    fn default() -> Self {
        Self {
            warmup_runs: DEFAULT_WARMUP,
            measurements: DEFAULT_MEASUREMENTS,
            inner_multiplier: 1,
            inner_divisor: 1,
            sram_budget_bytes: DEFAULT_SRAM_BUDGET_BYTES,
        }
    }
}

impl BenchConfig {
    fn scaled_iters(&self, base: usize) -> usize {
        base.saturating_mul(self.inner_multiplier)
            .checked_div(self.inner_divisor.max(1))
            .unwrap_or(1)
            .max(1)
    }
}

const BENCH_IR_MLIR: &str = "\
module @bench_shardy_4pass {
  sdy.mesh @mesh = <[\"x\"=2, \"y\"=2]>
  func.func @main(%arg0: tensor<4x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{\"x\"}, {\"y\"}]>}, %arg1: tensor<4x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{\"y\"}, {}]>}) -> tensor<4x4xf32> {
    %v0 = stablehlo.constant dense<0x80000000> : tensor<4x4xf32>
    %v1 = stablehlo.constant dense<1.000000e+00> : tensor<4x4xf32>
    %v2 = stablehlo.add %arg0, %v0 : tensor<4x4xf32>
    %v3 = stablehlo.multiply %v2, %v1 : tensor<4x4xf32>
    %v4 = stablehlo.dot_general %v3, %arg1, batching_dims = [] x [], contracting_dims = [1] x [0] : (tensor<4x4xf32>, tensor<4x4xf32>) -> tensor<4x4xf32>
    %v5 = stablehlo.add %v4, %v0 : tensor<4x4xf32>
    %v6 = sdy.sharding_constraint %v5 #sdy.sharding<@mesh, [{\"x\"}, {\"y\"}]> : tensor<4x4xf32>
    return %v6 : tensor<4x4xf32>
  }
}
";

const PJRT_SRAM_MLIR: &str = "\
module @pjrt_sram_bench {
  sdy.mesh @mesh = <[\"x\"=2]>
  func.func @main(%arg0: tensor<2x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{\"x\"}, {}]>}) -> tensor<2x8xf32> {
    %v0 = stablehlo.constant dense<0x80000000> : tensor<2x8xf32>
    %v1 = stablehlo.constant dense<1.500000e+00> : tensor<2x8xf32>
    %v2 = stablehlo.constant dense<2.500000e-01> : tensor<2x8xf32>
    %v3 = stablehlo.add %arg0, %v0 : tensor<2x8xf32>
    %v4 = stablehlo.multiply %v3, %v1 : tensor<2x8xf32>
    %v5 = stablehlo.add %v4, %v2 : tensor<2x8xf32>
    return %v5 : tensor<2x8xf32>
  }
}
";

/// Runs all 4 deterministic XLAxiom workloads and returns a complete [`BenchmarkSuiteReport`].
pub fn run_all_workloads(config: &BenchConfig) -> Result<BenchmarkSuiteReport, String> {
    if config.measurements == 0 {
        return Err("measurements must be >= 1".to_string());
    }
    if config.inner_multiplier == 0 {
        return Err("inner_multiplier must be >= 1".to_string());
    }

    let workloads = vec![
        run_core_sha256_ulp_64k(config)?,
        run_ir_4pass_compile(config)?,
        run_receipt_merkle_prove_verify(config)?,
        run_pjrt_sram_compile_execute(config)?,
    ];

    Ok(BenchmarkSuiteReport {
        schema_version: BENCH_SCHEMA_VERSION.to_string(),
        backend: BENCH_BACKEND.to_string(),
        measurements: config.measurements,
        workloads,
    })
}

/// Verifies `candidate` against `baseline` enforcing schema, identity, SRAM budget, zero-heap
/// SRAM execution, and `max_relative_regression`.
pub fn verify_against_baseline(
    baseline: &BenchmarkSuiteReport,
    candidate: &BenchmarkSuiteReport,
    max_relative_regression: f64,
) -> Result<(), String> {
    if !(0.0..=10.0).contains(&max_relative_regression) || !max_relative_regression.is_finite() {
        return Err("max_relative_regression must be within [0, 10]".to_string());
    }
    if baseline.schema_version != BENCH_SCHEMA_VERSION
        || candidate.schema_version != BENCH_SCHEMA_VERSION
    {
        return Err("benchmark schema_version mismatch".to_string());
    }
    if baseline.backend != BENCH_BACKEND || candidate.backend != BENCH_BACKEND {
        return Err("benchmark backend mismatch".to_string());
    }
    if baseline.workloads.len() != candidate.workloads.len() {
        return Err(format!(
            "workload count mismatch: baseline {}, candidate {}",
            baseline.workloads.len(),
            candidate.workloads.len()
        ));
    }

    let mut base_names = BTreeSet::new();
    for b in &baseline.workloads {
        if !base_names.insert(b.name.as_str()) {
            return Err(format!("duplicate workload {:?} in baseline", b.name));
        }
    }
    let mut cand_names = BTreeSet::new();
    for c in &candidate.workloads {
        if !cand_names.insert(c.name.as_str()) {
            return Err(format!("duplicate workload {:?} in candidate", c.name));
        }
    }

    for base in &baseline.workloads {
        let Some(cand) = candidate.workloads.iter().find(|w| w.name == base.name) else {
            return Err(format!("missing workload {:?} in candidate", base.name));
        };
        if base.backend != cand.backend || base.workload_sha256 != cand.workload_sha256 {
            return Err(format!(
                "workload {:?} identity mismatch between baseline and candidate",
                base.name
            ));
        }
        if base.measurements != cand.measurements {
            return Err(format!(
                "workload {:?} sample count mismatch: {} vs {}",
                base.name, base.measurements, cand.measurements
            ));
        }
        if !base.median_ms.is_finite()
            || base.median_ms <= 0.0
            || !cand.median_ms.is_finite()
            || cand.median_ms <= 0.0
        {
            return Err(format!("workload {:?} has invalid median_ms", base.name));
        }
        if cand.peak_sram_bytes > cand.sram_budget_bytes {
            return Err(format!(
                "workload {:?} exceeded SRAM budget: {} > {}",
                base.name, cand.peak_sram_bytes, cand.sram_budget_bytes
            ));
        }
        if cand.heap_allocations_in_sram_path != 0 {
            return Err(format!(
                "workload {:?} performed {} heap allocations in SRAM path (expected 0)",
                base.name, cand.heap_allocations_in_sram_path
            ));
        }
        if cand.name == "pjrt_abi.sram_compile_execute"
            && (cand.peak_sram_bytes == 0 || cand.sram_budget_bytes == 0)
        {
            return Err(
                "pjrt_abi.sram_compile_execute must record non-zero peak_sram_bytes and sram_budget_bytes"
                    .to_string(),
            );
        }

        let ratio = cand.median_ms / base.median_ms;
        let regression = ratio - 1.0;
        if regression > max_relative_regression {
            return Err(format!(
                "workload {:?} regressed: candidate median {:.6} ms vs baseline {:.6} ms (regression {:.3} > {:.3})",
                base.name, cand.median_ms, base.median_ms, regression, max_relative_regression
            ));
        }
    }

    Ok(())
}

fn measure_samples<F>(
    config: &BenchConfig,
    inner_ops: usize,
    mut body: F,
) -> Result<(f64, f64, f64), String>
where
    F: FnMut() -> Result<(), String>,
{
    for _ in 0..config.warmup_runs {
        body()?;
    }
    let mut samples_ms = Vec::with_capacity(config.measurements);
    for _ in 0..config.measurements {
        let start = Instant::now();
        body()?;
        let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
        if !elapsed_ms.is_finite() || elapsed_ms <= 0.0 {
            return Err("non-positive timer observation in benchmark sample".to_string());
        }
        samples_ms.push(elapsed_ms);
    }
    samples_ms.sort_by(|a, b| a.total_cmp(b));
    let median_ms = samples_ms[samples_ms.len() / 2];
    let p95_idx = ((samples_ms.len() * 95).div_ceil(100))
        .saturating_sub(1)
        .min(samples_ms.len() - 1);
    let p95_ms = samples_ms[p95_idx];
    let ops_per_sec = (inner_ops as f64) / (median_ms / 1000.0);
    Ok((median_ms, p95_ms, ops_per_sec))
}

fn workload_digest(tag: &str, material: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(tag.as_bytes());
    hasher.update(b":");
    hasher.update(material);
    hex_encode(&hasher.finalize())
}

fn run_core_sha256_ulp_64k(config: &BenchConfig) -> Result<WorkloadRecord, String> {
    let mut rng = SplitMix64::new(0x584c_4158_434f_5245);
    let mut buf = vec![0u8; 65536];
    for chunk in buf.chunks_exact_mut(8) {
        chunk.copy_from_slice(&rng.next_u64().to_le_bytes());
    }
    let mut f32_a = Vec::with_capacity(1024);
    let mut f32_b = Vec::with_capacity(1024);
    let mut f64_a = Vec::with_capacity(1024);
    let mut f64_b = Vec::with_capacity(1024);
    for i in 0..1024 {
        f32_a.push(rng.next_edge_f32());
        f32_b.push(rng.next_edge_f32());
        f64_a.push(f64::from(f32_a[i]));
        f64_b.push(f64::from(f32_b[i]));
    }

    let id_hash = sha256(&buf);
    let workload_sha256 = workload_digest("core.sha256_ulp_64k.v1", &id_hash);
    let inner_iters = config.scaled_iters(200);

    let (median_ms, p95_ms, ops_per_sec) = measure_samples(config, inner_iters, || {
        let mut acc: u64 = 0;
        for _ in 0..inner_iters {
            let digest = sha256(black_box(&buf));
            acc ^= u64::from_le_bytes([
                digest[0], digest[1], digest[2], digest[3], digest[4], digest[5], digest[6],
                digest[7],
            ]);
            for j in 0..256 {
                let d32 = ulp_distance_f32(f32_a[j], f32_b[j]);
                let d64 = ulp_distance_f64(f64_a[j], f64_b[j]);
                let bf = u64::from(f32_to_bf16_bits_rne(f32_a[j]));
                acc = acc.wrapping_add(d32 ^ d64 ^ bf);
            }
        }
        black_box(acc);
        Ok(())
    })?;

    Ok(WorkloadRecord {
        name: "core.sha256_ulp_64k".to_string(),
        schema_version: BENCH_SCHEMA_VERSION.to_string(),
        backend: BENCH_BACKEND.to_string(),
        workload_sha256,
        measurements: config.measurements,
        median_ms,
        p95_ms,
        ops_per_sec,
        peak_sram_bytes: 0,
        sram_budget_bytes: 0,
        heap_allocations_in_sram_path: 0,
    })
}

fn run_ir_4pass_compile(config: &BenchConfig) -> Result<WorkloadRecord, String> {
    let workload_sha256 = workload_digest(
        "ir.stablehlo_shardy_4pass_compile.v1",
        BENCH_IR_MLIR.as_bytes(),
    );
    let shardy = ShardyPropagationAndCollectivePass::new();
    let alg = Ieee754SafeAlgebraicSimplifyPass::new();
    let cse = CommonSubexpressionEliminationPass::new();
    let dce = DeadCodeEliminationPass::new();
    let passes: [&dyn CompilerPass; 4] = [&shardy, &alg, &cse, &dce];

    let in_vals = [
        TensorValue::from_f32(vec![4, 4], (0..16).map(|x| x as f32 * 0.25 - 1.5).collect())
            .map_err(|e| e.to_string())?,
        TensorValue::from_f32(
            vec![4, 4],
            (0..16).map(|x| (16 - x) as f32 * 0.125).collect(),
        )
        .map_err(|e| e.to_string())?,
    ];
    let inner_iters = config.scaled_iters(60);

    let (median_ms, p95_ms, ops_per_sec) = measure_samples(config, inner_iters, || {
        let mut acc: usize = 0;
        for _ in 0..inner_iters {
            let parsed = parse_mlir(black_box(BENCH_IR_MLIR)).map_err(|e| e.to_string())?;
            let compiled = run_passes(&parsed, &passes).map_err(|e| e.to_string())?;
            let mlir_out = emit_mlir(&compiled);
            let outputs = eval_reference(&compiled, &in_vals).map_err(|e| e.to_string())?;
            acc = acc.wrapping_add(mlir_out.len() + outputs.len());
        }
        black_box(acc);
        Ok(())
    })?;

    Ok(WorkloadRecord {
        name: "ir.stablehlo_shardy_4pass_compile".to_string(),
        schema_version: BENCH_SCHEMA_VERSION.to_string(),
        backend: BENCH_BACKEND.to_string(),
        workload_sha256,
        measurements: config.measurements,
        median_ms,
        p95_ms,
        ops_per_sec,
        peak_sram_bytes: 0,
        sram_budget_bytes: 0,
        heap_allocations_in_sram_path: 0,
    })
}

fn run_receipt_merkle_prove_verify(config: &BenchConfig) -> Result<WorkloadRecord, String> {
    let seed = 0x584c_4158_5245_4350u64;
    let pass_count = 16usize;
    let hmac_key = b"xlaxiom-bench-receipt-hmac-key";
    let sample_json = deterministic_sample_receipt(seed, pass_count, Some(hmac_key))
        .to_canonical_json()
        .into_bytes();
    let workload_sha256 = workload_digest("receipt.merkle_prove_verify.v1", &sample_json);
    let inner_iters = config.scaled_iters(50);

    let (median_ms, p95_ms, ops_per_sec) = measure_samples(config, inner_iters, || {
        let mut acc: u8 = 0;
        for idx in 0..inner_iters {
            let receipt = deterministic_sample_receipt(
                seed ^ (idx as u64 & 0x0f),
                pass_count,
                Some(hmac_key),
            );
            let json = receipt.to_canonical_json();
            let parsed =
                CompilationReceipt::from_canonical_json(&json).map_err(|e| e.to_string())?;
            parsed
                .verify_with_hmac(hmac_key)
                .map_err(|e| e.to_string())?;
            let leaf_idx = idx % pass_count;
            let proof = parsed
                .merkle_inclusion_proof(leaf_idx)
                .map_err(|e| e.to_string())?;
            parsed
                .verify_pass_inclusion(leaf_idx, &proof)
                .map_err(|e| e.to_string())?;
            acc ^= parsed.receipt_sha256[0] ^ proof.leaf_hash[0];
        }
        black_box(acc);
        Ok(())
    })?;

    Ok(WorkloadRecord {
        name: "receipt.merkle_prove_verify".to_string(),
        schema_version: BENCH_SCHEMA_VERSION.to_string(),
        backend: BENCH_BACKEND.to_string(),
        workload_sha256,
        measurements: config.measurements,
        median_ms,
        p95_ms,
        ops_per_sec,
        peak_sram_bytes: 0,
        sram_budget_bytes: 0,
        heap_allocations_in_sram_path: 0,
    })
}

fn run_pjrt_sram_compile_execute(config: &BenchConfig) -> Result<WorkloadRecord, String> {
    let workload_sha256 = workload_digest(
        "pjrt_abi.sram_compile_execute.v1",
        PJRT_SRAM_MLIR.as_bytes(),
    );
    let mut sram_backing = vec![0u8; config.sram_budget_bytes];
    let mut input = [0.0_f32; 16];
    for (i, slot) in input.iter_mut().enumerate() {
        *slot = if i == 0 {
            -0.0_f32
        } else {
            (i as f32) * 0.5 - 2.0
        };
    }
    let mut output = [0.0_f32; 16];
    let mut max_peak_sram = 0usize;
    let mut observed_heap_in_sram = 0usize;
    let inner_iters = config.scaled_iters(80);

    let (median_ms, p95_ms, ops_per_sec) = measure_samples(config, inner_iters, || {
        let mut acc: u32 = 0;
        for _ in 0..inner_iters {
            sram_backing.fill(0);
            let mut client = SafePjrtClient::new_cpu_sram(&mut sram_backing)
                .map_err(|e| format!("client create failed: {e}"))?;
            let exec = client
                .compile(black_box(PJRT_SRAM_MLIR.as_bytes()))
                .map_err(|e| format!("compile failed: {e}"))?;
            let digest = exec
                .receipt_digest()
                .map_err(|e| format!("receipt digest failed: {e}"))?;
            let metrics = client
                .execute_single_f32_in_client_sram(&exec, &input, &[2, 8], &mut output)
                .map_err(|e| format!("execute failed: {e}"))?;
            max_peak_sram = max_peak_sram.max(metrics.peak_sram_bytes);
            observed_heap_in_sram =
                observed_heap_in_sram.max(metrics.heap_allocations_in_sram_path);
            acc = acc.wrapping_add(output[0].to_bits() ^ u32::from(digest[0]));
        }
        black_box(acc);
        Ok(())
    })?;

    if max_peak_sram == 0 || max_peak_sram > config.sram_budget_bytes {
        return Err(format!(
            "pjrt_abi.sram_compile_execute invalid peak SRAM {max_peak_sram} (budget {})",
            config.sram_budget_bytes
        ));
    }

    Ok(WorkloadRecord {
        name: "pjrt_abi.sram_compile_execute".to_string(),
        schema_version: BENCH_SCHEMA_VERSION.to_string(),
        backend: BENCH_BACKEND.to_string(),
        workload_sha256,
        measurements: config.measurements,
        median_ms,
        p95_ms,
        ops_per_sec,
        peak_sram_bytes: max_peak_sram,
        sram_budget_bytes: config.sram_budget_bytes,
        heap_allocations_in_sram_path: observed_heap_in_sram,
    })
}

#[cfg(test)]
mod tests {
    use super::{
        json_io::{parse_report_json, to_pretty_json},
        run_all_workloads, verify_against_baseline, BenchConfig, DEFAULT_MAX_RELATIVE_REGRESSION,
    };

    #[test]
    fn benchmark_suite_runs_roundtrips_json_and_detects_regressions() {
        let cfg = BenchConfig {
            warmup_runs: 1,
            measurements: 3,
            inner_multiplier: 1,
            inner_divisor: 20,
            sram_budget_bytes: 32768,
        };
        let report = run_all_workloads(&cfg).expect("benchmark run succeeds");
        assert_eq!(report.workloads.len(), 4);

        let json = to_pretty_json(&report);
        let parsed = parse_report_json(&json).expect("JSON roundtrip succeeds");
        assert_eq!(parsed.workloads.len(), 4);
        assert!(verify_against_baseline(&report, &parsed, DEFAULT_MAX_RELATIVE_REGRESSION).is_ok());

        for w in &parsed.workloads {
            assert!(w.median_ms > 0.0);
            assert!(w.p95_ms >= w.median_ms);
            assert!(w.ops_per_sec > 0.0);
            assert!(w.peak_sram_bytes <= w.sram_budget_bytes);
            assert_eq!(w.heap_allocations_in_sram_path, 0);
        }

        // Regression above ceiling is caught cleanly.
        let mut regressed = parsed.clone();
        regressed.workloads[0].median_ms *= 5.0;
        let err = verify_against_baseline(&report, &regressed, DEFAULT_MAX_RELATIVE_REGRESSION)
            .unwrap_err();
        assert!(err.contains("regressed"));

        // Non-zero heap allocations in SRAM path are rejected.
        let mut heap_leak = parsed.clone();
        heap_leak.workloads[3].heap_allocations_in_sram_path = 1;
        let err = verify_against_baseline(&report, &heap_leak, DEFAULT_MAX_RELATIVE_REGRESSION)
            .unwrap_err();
        assert!(err.contains("heap allocations"));

        // Duplicate workload names are rejected cleanly.
        let mut dup_cand = parsed.clone();
        dup_cand.workloads[1].name = dup_cand.workloads[0].name.clone();
        let err = verify_against_baseline(&report, &dup_cand, DEFAULT_MAX_RELATIVE_REGRESSION)
            .unwrap_err();
        assert!(err.contains("duplicate workload"));
    }
}
