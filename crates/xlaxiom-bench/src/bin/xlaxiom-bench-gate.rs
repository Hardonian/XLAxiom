// SPDX-License-Identifier: Apache-2.0

//! Benchmark regression gate CLI (`xlaxiom-bench-gate`).

#![forbid(unsafe_code)]

use std::env;
use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;

use xlaxiom_bench::json_io::{parse_report_json, to_pretty_json};
use xlaxiom_bench::{
    run_all_workloads, verify_against_baseline, BenchConfig, DEFAULT_MAX_RELATIVE_REGRESSION,
};

const DEFAULT_BASELINE_PATH: &str = "benchmarks/baseline.json";

#[derive(Debug, Clone, PartialEq, Eq)]
enum Mode {
    Verify { baseline_path: PathBuf },
    WriteBaseline { out_path: PathBuf },
    Help,
}

fn parse_args<I>(args: I) -> Result<Mode, String>
where
    I: IntoIterator<Item = String>,
{
    let mut baseline_path = PathBuf::from(DEFAULT_BASELINE_PATH);
    let mut write_path: Option<PathBuf> = None;

    let mut iter = args.into_iter();
    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "-h" | "--help" => return Ok(Mode::Help),
            "--baseline" => {
                let val = iter
                    .next()
                    .ok_or_else(|| "--baseline requires a file path".to_string())?;
                baseline_path = PathBuf::from(val);
            }
            "--write-baseline" => {
                let val = iter
                    .next()
                    .ok_or_else(|| "--write-baseline requires a file path".to_string())?;
                write_path = Some(PathBuf::from(val));
            }
            other => {
                if let Some(val) = other.strip_prefix("--baseline=") {
                    baseline_path = PathBuf::from(val);
                } else if let Some(val) = other.strip_prefix("--write-baseline=") {
                    write_path = Some(PathBuf::from(val));
                } else {
                    return Err(format!("unknown argument: {other}"));
                }
            }
        }
    }

    Ok(match write_path {
        Some(out_path) => Mode::WriteBaseline { out_path },
        None => Mode::Verify { baseline_path },
    })
}

fn main() -> ExitCode {
    let mode = match parse_args(env::args().skip(1)) {
        Ok(m) => m,
        Err(msg) => {
            eprintln!("error: {msg}");
            eprintln!("Usage: xlaxiom-bench-gate [--baseline <path>] [--write-baseline <path>]");
            return ExitCode::from(2);
        }
    };

    if matches!(mode, Mode::Help) {
        println!("Usage: xlaxiom-bench-gate [--baseline <path>] [--write-baseline <path>]");
        return ExitCode::SUCCESS;
    }

    let config = BenchConfig::default();
    let candidate = match run_all_workloads(&config) {
        Ok(r) => r,
        Err(err) => {
            eprintln!("xlaxiom-bench-gate: FAIL running benchmarks: {err}");
            return ExitCode::from(1);
        }
    };

    match mode {
        Mode::WriteBaseline { out_path } => {
            if let Some(parent) = out_path.parent() {
                if !parent.as_os_str().is_empty() {
                    if let Err(err) = fs::create_dir_all(parent) {
                        eprintln!(
                            "xlaxiom-bench-gate: FAIL creating directory {}: {err}",
                            parent.display()
                        );
                        return ExitCode::from(1);
                    }
                }
            }
            let json = to_pretty_json(&candidate);
            if let Err(err) = fs::write(&out_path, json.as_bytes()) {
                eprintln!(
                    "xlaxiom-bench-gate: FAIL writing {}: {err}",
                    out_path.display()
                );
                return ExitCode::from(1);
            }
            println!(
                "xlaxiom-bench-gate: wrote {} ({} workloads, {} measurements)",
                out_path.display(),
                candidate.workloads.len(),
                candidate.measurements
            );
            for w in &candidate.workloads {
                println!(
                    "  {} median_ms={:.3} p95_ms={:.3} ops_per_sec={:.1} peak_sram={}/{} heap_sram={}",
                    w.name,
                    w.median_ms,
                    w.p95_ms,
                    w.ops_per_sec,
                    w.peak_sram_bytes,
                    w.sram_budget_bytes,
                    w.heap_allocations_in_sram_path
                );
            }
            ExitCode::SUCCESS
        }
        Mode::Verify { baseline_path } => {
            let raw = match fs::read_to_string(&baseline_path) {
                Ok(s) => s,
                Err(err) => {
                    eprintln!(
                        "xlaxiom-bench-gate: FAIL reading baseline {}: {err}",
                        baseline_path.display()
                    );
                    return ExitCode::from(1);
                }
            };
            let baseline = match parse_report_json(&raw) {
                Ok(b) => b,
                Err(err) => {
                    eprintln!(
                        "xlaxiom-bench-gate: FAIL parsing baseline {}: {err}",
                        baseline_path.display()
                    );
                    return ExitCode::from(1);
                }
            };
            if let Err(err) =
                verify_against_baseline(&baseline, &candidate, DEFAULT_MAX_RELATIVE_REGRESSION)
            {
                eprintln!("xlaxiom-bench-gate: FAIL: {err}");
                return ExitCode::from(1);
            }
            println!(
                "xlaxiom-bench-gate: PASS ({} workloads verified against {}, max_relative_regression={:.1})",
                candidate.workloads.len(),
                baseline_path.display(),
                DEFAULT_MAX_RELATIVE_REGRESSION
            );
            for w in &candidate.workloads {
                println!(
                    "  {} median_ms={:.3} p95_ms={:.3} ops_per_sec={:.1} peak_sram={}/{} heap_sram={}",
                    w.name,
                    w.median_ms,
                    w.p95_ms,
                    w.ops_per_sec,
                    w.peak_sram_bytes,
                    w.sram_budget_bytes,
                    w.heap_allocations_in_sram_path
                );
            }
            ExitCode::SUCCESS
        }
        Mode::Help => ExitCode::SUCCESS,
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::{parse_args, Mode};

    #[test]
    fn cli_parses_defaults_and_flags() {
        assert_eq!(
            parse_args(Vec::<String>::new()),
            Ok(Mode::Verify {
                baseline_path: PathBuf::from("benchmarks/baseline.json")
            })
        );
        assert_eq!(
            parse_args(["--write-baseline".to_string(), "out.json".to_string()]),
            Ok(Mode::WriteBaseline {
                out_path: PathBuf::from("out.json")
            })
        );
        assert_eq!(
            parse_args(["--baseline=custom.json".to_string()]),
            Ok(Mode::Verify {
                baseline_path: PathBuf::from("custom.json")
            })
        );
        assert!(parse_args(["--unknown".to_string()]).is_err());
    }
}
