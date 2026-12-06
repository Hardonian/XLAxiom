// SPDX-License-Identifier: Apache-2.0

//! CLI verification gate for deterministic `xlaxiom.receipt.v1` replay and 10-vector tamper detection.

#![forbid(unsafe_code)]

use std::env;
use std::process::ExitCode;

use xlaxiom_core::{hex_encode, Sha256, SplitMix64};
use xlaxiom_receipt::{
    deterministic_sample_receipt, run_10_vector_tamper_suite, CompilationReceipt, VerifyOptions,
};

const DEFAULT_ITERATIONS: usize = 2500;
const REPLAY_SEED_BASE: u64 = 0x584c_4158_494f_4d31;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct CliConfig {
    iterations: usize,
    emit_replay_digest: bool,
    dump_canonical_fixture: bool,
    show_help: bool,
}

fn parse_args<I>(args: I) -> Result<CliConfig, String>
where
    I: IntoIterator<Item = String>,
{
    let mut cfg = CliConfig {
        iterations: DEFAULT_ITERATIONS,
        emit_replay_digest: false,
        dump_canonical_fixture: false,
        show_help: false,
    };
    let mut iter = args.into_iter();
    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "-h" | "--help" => {
                cfg.show_help = true;
            }
            "--emit-replay-digest" => {
                cfg.emit_replay_digest = true;
            }
            "--dump-canonical-fixture" => {
                cfg.dump_canonical_fixture = true;
            }
            "--iterations" => {
                let Some(val) = iter.next() else {
                    return Err("--iterations requires a positive integer argument".to_string());
                };
                cfg.iterations = parse_positive_usize(&val)?;
            }
            other => {
                if let Some(val) = other.strip_prefix("--iterations=") {
                    cfg.iterations = parse_positive_usize(val)?;
                } else {
                    return Err(format!("unknown argument: {other}"));
                }
            }
        }
    }
    Ok(cfg)
}

fn parse_positive_usize(raw: &str) -> Result<usize, String> {
    let n = raw
        .parse::<usize>()
        .map_err(|_| format!("invalid --iterations integer: {raw:?}"))?;
    if n == 0 {
        return Err("--iterations must be >= 1".to_string());
    }
    Ok(n)
}

fn run_replay_verification(iterations: usize) -> Result<String, String> {
    let hmac_key = b"xlaxiom-phase3-replay-hmac-key";
    let mut rng = SplitMix64::new(REPLAY_SEED_BASE);
    let mut replay_hasher = Sha256::new();

    for idx in 0..iterations {
        let seed = rng.next_u64() ^ (idx as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        let pass_count = ((seed % 9) + 1) as usize;
        let use_hmac = (idx & 1) == 0;
        let key_opt = if use_hmac {
            Some(hmac_key.as_slice())
        } else {
            None
        };

        let receipt_a = deterministic_sample_receipt(seed, pass_count, key_opt);
        let receipt_b = deterministic_sample_receipt(seed, pass_count, key_opt);
        let json_a = receipt_a.to_canonical_json();
        let json_b = receipt_b.to_canonical_json();
        if json_a != json_b {
            return Err(format!(
                "nondeterministic canonical serialization at iteration {idx}"
            ));
        }

        let parsed = CompilationReceipt::from_canonical_json(&json_a)
            .map_err(|e| format!("canonical JSON parse failed at iteration {idx}: {e}"))?;
        if parsed.to_canonical_json() != json_a {
            return Err(format!(
                "canonical JSON roundtrip drifted at iteration {idx}"
            ));
        }

        parsed
            .verify_with_options(VerifyOptions {
                expected_source_ir_sha256: Some(receipt_a.source_ir_sha256),
                expected_target_ir_sha256: Some(receipt_a.target_ir_sha256),
                expected_mesh_commitment_sha256: Some(receipt_a.mesh_commitment_sha256),
                hmac_key: key_opt,
                require_hmac: use_hmac,
            })
            .map_err(|e| format!("receipt verification failed at iteration {idx}: {e}"))?;

        let target_leaf = idx % pass_count;
        let proof = parsed
            .merkle_inclusion_proof(target_leaf)
            .map_err(|e| format!("inclusion proof generation failed at iteration {idx}: {e}"))?;
        parsed
            .verify_pass_inclusion(target_leaf, &proof)
            .map_err(|e| format!("inclusion proof verification failed at iteration {idx}: {e}"))?;

        replay_hasher.update(json_a.as_bytes());
        replay_hasher.update(b"\n");
        replay_hasher.update(proof.to_canonical_json().as_bytes());
        replay_hasher.update(b"\n");
    }

    Ok(hex_encode(&replay_hasher.finalize()))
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
        println!(
            "xlaxiom-receipt-verify [--iterations <N>] [--emit-replay-digest] [--dump-canonical-fixture]"
        );
        return ExitCode::SUCCESS;
    }

    if cfg.dump_canonical_fixture {
        let key = b"xlaxiom-cross-lang-fixture-key";
        let receipt = deterministic_sample_receipt(20_261_206, 5, Some(key));
        let proof = match receipt.merkle_inclusion_proof(2) {
            Ok(p) => p,
            Err(e) => {
                eprintln!("fixture proof error: {e}");
                return ExitCode::FAILURE;
            }
        };
        println!("RECEIPT_JSON={}", receipt.to_canonical_json());
        println!("PROOF_2_JSON={}", proof.to_canonical_json());
        return ExitCode::SUCCESS;
    }

    let tamper_results = match run_10_vector_tamper_suite() {
        Ok(res) => res,
        Err(err) => {
            eprintln!("TAMPER SUITE FAILURE: {err}");
            return ExitCode::FAILURE;
        }
    };

    let replay_digest = match run_replay_verification(cfg.iterations) {
        Ok(digest) => digest,
        Err(err) => {
            eprintln!("REPLAY VERIFICATION FAILURE: {err}");
            return ExitCode::FAILURE;
        }
    };

    if cfg.emit_replay_digest {
        println!(
            "xlaxiom-receipt-verify: iterations={} tamper_vectors={}/10 replay_sha256={}",
            cfg.iterations,
            tamper_results.len(),
            replay_digest
        );
    } else {
        println!(
            "xlaxiom-receipt-verify: PASS iterations={} tamper_vectors={}/10",
            cfg.iterations,
            tamper_results.len()
        );
    }
    ExitCode::SUCCESS
}

#[cfg(test)]
mod tests {
    use super::{parse_args, run_replay_verification, DEFAULT_ITERATIONS};

    #[test]
    fn cli_arg_parser_handles_defaults_flags_and_errors() {
        let def = parse_args(Vec::<String>::new()).unwrap();
        assert_eq!(def.iterations, DEFAULT_ITERATIONS);
        assert!(!def.emit_replay_digest);

        let custom = parse_args([
            "--iterations".to_string(),
            "10000".to_string(),
            "--emit-replay-digest".to_string(),
        ])
        .unwrap();
        assert_eq!(custom.iterations, 10_000);
        assert!(custom.emit_replay_digest);

        let eq_form = parse_args(["--iterations=42".to_string()]).unwrap();
        assert_eq!(eq_form.iterations, 42);

        assert!(parse_args(["--iterations".to_string(), "0".to_string()]).is_err());
        assert!(parse_args(["--unknown-flag".to_string()]).is_err());
    }

    #[test]
    fn deterministic_replay_is_identical_across_runs() {
        let d1 = run_replay_verification(64).unwrap();
        let d2 = run_replay_verification(64).unwrap();
        assert_eq!(d1, d2);
        assert_eq!(d1.len(), 64);
    }
}
