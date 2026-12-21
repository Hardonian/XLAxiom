// SPDX-License-Identifier: Apache-2.0

//! End-to-end binary integration tests for `xlaxiom-compile`.

#![forbid(unsafe_code)]

#[cfg(all(feature = "std", not(miri)))]
mod cli_tests {
    use std::io::Write;
    use std::process::{Command, Stdio};

    use xlaxiom_receipt::{parse_canonical_json, CompilationReceipt, JsonValue, VerifyOptions};

    const REDUNDANT_MLIR: &str = "\
module @xlaxiom {
  func.func @main(%arg0: tensor<4x4xf32>, %arg1: tensor<4x4xf32>) -> tensor<4x4xf32> {
    %v0 = stablehlo.add %arg0, %arg1 : tensor<4x4xf32>
    %v1 = stablehlo.add %arg0, %arg1 : tensor<4x4xf32>
    %v2 = stablehlo.multiply %v0, %v1 : tensor<4x4xf32>
    %v3 = stablehlo.negate %arg0 : tensor<4x4xf32>
    return %v2 : tensor<4x4xf32>
  }
}
";

    fn extract_u64(map: &std::collections::BTreeMap<String, JsonValue>, key: &str) -> u64 {
        match map.get(key) {
            Some(JsonValue::Uint(v)) => *v,
            other => panic!("expected Uint for {key}, got {other:?}"),
        }
    }

    #[test]
    fn xlaxiom_compile_binary_roundtrips_stdin_and_reduces_cost() {
        let bin = env!("CARGO_BIN_EXE_xlaxiom-compile");
        let hmac_key = b"cli-integration-hmac-key";

        let mut child = Command::new(bin)
            .args(["--mlir", "-", "--hmac-key-stdin"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("xlaxiom-compile binary should spawn");

        {
            let stdin = child.stdin.as_mut().expect("stdin pipe should be open");
            stdin
                .write_all(&(hmac_key.len() as u32).to_be_bytes())
                .expect("write key length prefix");
            stdin.write_all(hmac_key).expect("write HMAC key bytes");
            stdin
                .write_all(REDUNDANT_MLIR.as_bytes())
                .expect("write MLIR to stdin");
        }

        let output = child.wait_with_output().expect("wait for xlaxiom-compile");
        assert!(
            output.status.success(),
            "xlaxiom-compile failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );

        let stdout = String::from_utf8(output.stdout).expect("stdout must be UTF-8");
        let parsed = parse_canonical_json(stdout.trim()).expect("output must be canonical JSON");
        let JsonValue::Object(map) = parsed else {
            panic!("expected JSON object output");
        };
        assert_eq!(
            map.get("schema_version"),
            Some(&JsonValue::String("xlaxiom.compile.v1".to_string()))
        );

        let receipt = CompilationReceipt::from_json_value(map["receipt"].clone()).unwrap();
        assert_eq!(
            receipt.verify_with_options(VerifyOptions {
                hmac_key: Some(hmac_key),
                require_hmac: true,
                ..VerifyOptions::default()
            }),
            Ok(())
        );

        let JsonValue::Object(cost_before) = &map["cost_before"] else {
            panic!("expected cost_before object");
        };
        let JsonValue::Object(cost_after) = &map["cost_after"] else {
            panic!("expected cost_after object");
        };
        assert!(extract_u64(cost_after, "total_flops") < extract_u64(cost_before, "total_flops"));
        assert!(
            extract_u64(cost_after, "peak_live_bytes")
                <= extract_u64(cost_before, "peak_live_bytes")
        );
        assert_eq!(extract_u64(cost_after, "op_count"), 2);
    }

    #[test]
    fn xlaxiom_compile_rejects_hmac_key_hex_without_opt_in_and_never_leaks_key() {
        let bin = env!("CARGO_BIN_EXE_xlaxiom-compile");
        let hmac_key = b"never-leak-this-secret-key";
        let hmac_hex: String = hmac_key.iter().map(|b| format!("{b:02x}")).collect();

        // Fail closed when --hmac-key-hex is passed without --allow-insecure-hmac-key-arg.
        let rejected = Command::new(bin)
            .env_remove("XLAXIOM_ALLOW_INSECURE_HMAC_KEY_ARG")
            .args(["--mlir", "-", "--hmac-key-hex", &hmac_hex])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .output()
            .expect("spawn xlaxiom-compile");
        assert!(!rejected.status.success());
        let stderr = String::from_utf8_lossy(&rejected.stderr);
        assert!(!stderr.contains(&hmac_hex));
        assert!(!stderr.contains("never-leak-this-secret-key"));

        // Malformed MLIR after valid framed key must not leak the key into stderr.
        let mut child = Command::new(bin)
            .args(["--mlir", "-", "--hmac-key-stdin"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn xlaxiom-compile");
        {
            let stdin = child.stdin.as_mut().expect("stdin pipe should be open");
            stdin
                .write_all(&(hmac_key.len() as u32).to_be_bytes())
                .expect("write length");
            stdin.write_all(hmac_key).expect("write key");
            stdin.write_all(b"not valid mlir").expect("write bad mlir");
        }
        let bad_mlir = child.wait_with_output().expect("wait");
        assert!(!bad_mlir.status.success());
        let bad_stderr = String::from_utf8_lossy(&bad_mlir.stderr);
        assert!(!bad_stderr.contains(&hmac_hex));
        assert!(!bad_stderr.contains("never-leak-this-secret-key"));
    }

    #[test]
    fn xlaxiom_compile_binary_rejects_malformed_mlir_fail_closed() {
        let bin = env!("CARGO_BIN_EXE_xlaxiom-compile");
        let mut child = Command::new(bin)
            .args(["--mlir", "-"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("xlaxiom-compile binary should spawn");

        child
            .stdin
            .as_mut()
            .expect("stdin pipe should be open")
            .write_all(b"not valid mlir")
            .expect("write invalid MLIR");

        let output = child.wait_with_output().expect("wait for xlaxiom-compile");
        assert!(!output.status.success());
    }
}
