// SPDX-License-Identifier: Apache-2.0

//! Bounded differential fuzzing and mutation-sharpness verification CLI (`xlaxiom-diff-fuzz`).

#![forbid(unsafe_code)]

use std::env;
use std::process;

use xlaxiom_ir::{run_differential_fuzz, FuzzConfig};

fn main() {
    match parse_args(env::args().skip(1)) {
        Ok(Some(config)) => match run_differential_fuzz(&config) {
            Ok(report) => {
                println!("xlaxiom-diff-fuzz: PASS");
                println!("iterations: {}", report.iterations_completed);
                println!("mlir_roundtrips: {}", report.mlir_roundtrips_verified);
                println!("passes_verified: {}", report.passes_verified);
                println!("spmd_executions: {}", report.spmd_executions_verified);
                println!(
                    "mutation_fast_math: caught={} (ops {}->{}, elems {}->{})",
                    report.mutation_sharpness.fast_math_caught,
                    report.mutation_sharpness.fast_math_orig_ops,
                    report.mutation_sharpness.fast_math_min_ops,
                    report.mutation_sharpness.fast_math_orig_elems,
                    report.mutation_sharpness.fast_math_min_elems
                );
                println!(
                    "mutation_omitted_all_reduce: caught={} (ops {}->{}, elems {}->{})",
                    report.mutation_sharpness.omitted_all_reduce_caught,
                    report.mutation_sharpness.omitted_all_reduce_orig_ops,
                    report.mutation_sharpness.omitted_all_reduce_min_ops,
                    report.mutation_sharpness.omitted_all_reduce_orig_elems,
                    report.mutation_sharpness.omitted_all_reduce_min_elems
                );
            }
            Err(err) => {
                eprintln!("xlaxiom-diff-fuzz: FAIL: {err}");
                process::exit(1);
            }
        },
        Ok(None) => {
            println!("Usage: xlaxiom-diff-fuzz [--iterations <N>] [--seed <U64>]");
        }
        Err(msg) => {
            eprintln!("error: {msg}");
            eprintln!("Usage: xlaxiom-diff-fuzz [--iterations <N>] [--seed <U64>]");
            process::exit(2);
        }
    }
}

fn parse_args<I>(mut args: I) -> Result<Option<FuzzConfig>, String>
where
    I: Iterator<Item = String>,
{
    let mut config = FuzzConfig::default();
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--help" | "-h" => return Ok(None),
            "--iterations" => {
                let val = args.next().ok_or_else(|| {
                    "--iterations requires a positive integer argument".to_string()
                })?;
                let n = val
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --iterations value: {val:?}"))?;
                if n == 0 {
                    return Err("--iterations must be >= 1".to_string());
                }
                config.iterations = n;
            }
            "--seed" => {
                let val = args
                    .next()
                    .ok_or_else(|| "--seed requires a u64 integer argument".to_string())?;
                let seed = val
                    .parse::<u64>()
                    .map_err(|_| format!("invalid --seed value: {val:?}"))?;
                config.seed = seed;
            }
            other => {
                return Err(format!("unknown argument: {other:?}"));
            }
        }
    }
    Ok(Some(config))
}
