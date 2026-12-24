// SPDX-License-Identifier: Apache-2.0

//! Deterministic cryptographic binding manifest (`xlaxiom.artifact-binding.v1`) linking a built
//! artifact's SHA-256 digest, `CompilationReceipt` (`receipt_sha256`, `merkle_root`), `rustc` /
//! toolchain version, git commit SHA, and canonicalized build/verification parameters.

use std::collections::BTreeMap;

use xlaxiom_core::{ct_eq_32, hex_decode_32, hex_encode, hmac_sha256, Sha256};

use crate::error::ReceiptError;
use crate::receipt::{parse_canonical_json, parse_json_strict, CompilationReceipt, JsonValue};

/// Canonical schema version identifier for artifact-to-receipt binding manifests.
pub const ARTIFACT_BINDING_SCHEMA_VERSION: &str = "xlaxiom.artifact-binding.v1";

/// Domain separation prefix for `binding_sha256`.
pub const ARTIFACT_BINDING_DOMAIN: &[u8] = b"xlaxiom.artifact-binding.v1\0";

/// Domain separation prefix for detached Ed25519 signatures over `binding_sha256`.
pub const ARTIFACT_BINDING_ED25519_DOMAIN: &[u8] = b"xlaxiom.artifact-binding.v1.ed25519\0";

/// Callback signature for verifying detached Ed25519 signatures `(public_key, message, signature)`.
pub type Ed25519VerifyFn<'a> = &'a dyn Fn(&[u8; 32], &[u8], &[u8; 64]) -> bool;

/// Optional external expectations and authentication requirements for
/// [`ArtifactBindingManifest::verify_with_options`].
#[derive(Default)]
pub struct ArtifactBindingVerifyOptions<'a> {
    /// Expected built artifact SHA-256 digest (e.g., hashed from the binary/object/IR file on disk).
    pub expected_artifact_sha256: Option<[u8; 32]>,
    /// Expected `CompilationReceipt` to verify and cross-check (`receipt_sha256` + `merkle_root`).
    pub expected_receipt: Option<&'a CompilationReceipt>,
    /// Expected `rustc` / toolchain version string.
    pub expected_toolchain_version: Option<&'a str>,
    /// Expected lowercase git commit SHA (40 or 64 hex chars).
    pub expected_git_commit_sha: Option<&'a str>,
    /// Expected exact canonicalized parameter map.
    pub expected_parameters: Option<&'a BTreeMap<String, String>>,
    /// Optional secret HMAC-SHA256 verification key.
    pub hmac_key: Option<&'a [u8]>,
    /// Require both `hmac_key` and a valid `hmac_sha256_tag`.
    pub require_hmac: bool,
    /// Optional expected 32-byte Ed25519 public key.
    pub expected_ed25519_public_key: Option<[u8; 32]>,
    /// Optional external Ed25519 verification callback `(pubkey_32, message, sig_64) -> bool`.
    pub ed25519_verifier: Option<Ed25519VerifyFn<'a>>,
    /// Require an Ed25519 signature pair and successful verification via `ed25519_verifier`.
    pub require_ed25519: bool,
}

impl std::fmt::Debug for ArtifactBindingVerifyOptions<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ArtifactBindingVerifyOptions")
            .field("expected_artifact_sha256", &self.expected_artifact_sha256)
            .field("has_expected_receipt", &self.expected_receipt.is_some())
            .field(
                "expected_toolchain_version",
                &self.expected_toolchain_version,
            )
            .field("expected_git_commit_sha", &self.expected_git_commit_sha)
            .field("expected_parameters", &self.expected_parameters)
            .field("has_hmac_key", &self.hmac_key.is_some())
            .field("require_hmac", &self.require_hmac)
            .field(
                "expected_ed25519_public_key",
                &self.expected_ed25519_public_key,
            )
            .field("has_ed25519_verifier", &self.ed25519_verifier.is_some())
            .field("require_ed25519", &self.require_ed25519)
            .finish()
    }
}

/// Deterministic cryptographic manifest binding a built artifact to its compilation receipt,
/// toolchain version, git commit SHA, and canonicalized build/verification parameters.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ArtifactBindingManifest {
    /// Schema identifier (`"xlaxiom.artifact-binding.v1"`).
    pub schema_version: String,
    /// Non-empty logical artifact name (e.g., `"xlaxiom-compile"` or `"optimized.mlir"`).
    pub artifact_name: String,
    /// Exact SHA-256 digest of the built artifact bytes.
    pub artifact_sha256: [u8; 32],
    /// Exact `CompilationReceipt::receipt_sha256` bound to this artifact.
    pub receipt_sha256: [u8; 32],
    /// Exact `CompilationReceipt::merkle_root` bound to this artifact.
    pub merkle_root: [u8; 32],
    /// Exact `rustc` / toolchain version string used to produce or verify the artifact.
    pub toolchain_version: String,
    /// Lowercase git commit SHA (40-hex SHA-1 or 64-hex SHA-256).
    pub git_commit_sha: String,
    /// Lexicographically sorted canonical build/verification parameters.
    pub parameters: BTreeMap<String, String>,
    /// Domain-separated SHA-256 digest over the canonical binding body.
    pub binding_sha256: [u8; 32],
    /// Optional RFC 2104/4231 HMAC-SHA256 tag over `binding_sha256`.
    pub hmac_sha256_tag: Option<[u8; 32]>,
    /// Optional 32-byte raw Ed25519 public key (64 lowercase hex chars).
    pub ed25519_public_key_hex: Option<String>,
    /// Optional 64-byte raw Ed25519 signature over `ARTIFACT_BINDING_ED25519_DOMAIN || binding_sha256`.
    pub ed25519_signature_hex: Option<String>,
}

impl ArtifactBindingManifest {
    /// Builds and seals a deterministic [`ArtifactBindingManifest`] from a verified
    /// [`CompilationReceipt`] and exact artifact/toolchain/git/parameter commitments.
    #[allow(clippy::too_many_arguments)]
    pub fn build(
        artifact_name: impl Into<String>,
        artifact_sha256: [u8; 32],
        receipt: &CompilationReceipt,
        toolchain_version: impl Into<String>,
        git_commit_sha: impl Into<String>,
        parameters: BTreeMap<String, String>,
        hmac_key: Option<&[u8]>,
    ) -> Result<Self, ReceiptError> {
        receipt.verify()?;
        Self::build_from_digests(
            artifact_name,
            artifact_sha256,
            receipt.receipt_sha256,
            receipt.merkle_root,
            toolchain_version,
            git_commit_sha,
            parameters,
            hmac_key,
        )
    }

    /// Builds and seals an [`ArtifactBindingManifest`] directly from pre-verified receipt digests.
    #[allow(clippy::too_many_arguments)]
    pub fn build_from_digests(
        artifact_name: impl Into<String>,
        artifact_sha256: [u8; 32],
        receipt_sha256: [u8; 32],
        merkle_root: [u8; 32],
        toolchain_version: impl Into<String>,
        git_commit_sha: impl Into<String>,
        parameters: BTreeMap<String, String>,
        hmac_key: Option<&[u8]>,
    ) -> Result<Self, ReceiptError> {
        let artifact_name = artifact_name.into();
        let toolchain_version = toolchain_version.into();
        let git_commit_sha = git_commit_sha.into();
        validate_binding_metadata(&artifact_name, &toolchain_version, &git_commit_sha)?;

        let mut manifest = Self {
            schema_version: ARTIFACT_BINDING_SCHEMA_VERSION.to_string(),
            artifact_name,
            artifact_sha256,
            receipt_sha256,
            merkle_root,
            toolchain_version,
            git_commit_sha,
            parameters,
            binding_sha256: [0u8; 32],
            hmac_sha256_tag: None,
            ed25519_public_key_hex: None,
            ed25519_signature_hex: None,
        };
        manifest.binding_sha256 = manifest.compute_binding_sha256();
        if let Some(key) = hmac_key {
            if key.is_empty() {
                return Err(ReceiptError::ArtifactBindingInvalid {
                    reason: "hmac_key must not be empty".to_string(),
                });
            }
            manifest.hmac_sha256_tag = Some(hmac_sha256(key, &manifest.binding_sha256));
        }
        Ok(manifest)
    }

    /// Returns the exact domain-separated message signed by detached Ed25519 signers:
    /// `ARTIFACT_BINDING_ED25519_DOMAIN || binding_sha256`.
    #[must_use]
    pub fn ed25519_signing_message(&self) -> Vec<u8> {
        let mut msg = Vec::with_capacity(ARTIFACT_BINDING_ED25519_DOMAIN.len() + 32);
        msg.extend_from_slice(ARTIFACT_BINDING_ED25519_DOMAIN);
        msg.extend_from_slice(&self.binding_sha256);
        msg
    }

    /// Attaches a validated 32-byte Ed25519 public key and 64-byte signature without altering
    /// `binding_sha256`.
    pub fn attach_ed25519_signature(
        &mut self,
        public_key: &[u8; 32],
        signature: &[u8; 64],
    ) -> Result<(), ReceiptError> {
        self.ed25519_public_key_hex = Some(hex_encode(public_key));
        self.ed25519_signature_hex = Some(hex_encode(signature));
        Ok(())
    }

    fn body_json_map(&self) -> BTreeMap<String, JsonValue> {
        let mut params_map = BTreeMap::new();
        for (k, v) in &self.parameters {
            params_map.insert(k.clone(), JsonValue::String(v.clone()));
        }
        let mut map = BTreeMap::new();
        map.insert(
            "artifact_name".to_string(),
            JsonValue::String(self.artifact_name.clone()),
        );
        map.insert(
            "artifact_sha256".to_string(),
            JsonValue::String(hex_encode(&self.artifact_sha256)),
        );
        map.insert(
            "git_commit_sha".to_string(),
            JsonValue::String(self.git_commit_sha.clone()),
        );
        map.insert(
            "merkle_root".to_string(),
            JsonValue::String(hex_encode(&self.merkle_root)),
        );
        map.insert("parameters".to_string(), JsonValue::Object(params_map));
        map.insert(
            "receipt_sha256".to_string(),
            JsonValue::String(hex_encode(&self.receipt_sha256)),
        );
        map.insert(
            "schema_version".to_string(),
            JsonValue::String(self.schema_version.clone()),
        );
        map.insert(
            "toolchain_version".to_string(),
            JsonValue::String(self.toolchain_version.clone()),
        );
        map
    }

    /// Computes the deterministic domain-separated `binding_sha256` over the canonical body.
    #[must_use]
    pub fn compute_binding_sha256(&self) -> [u8; 32] {
        let body = JsonValue::Object(self.body_json_map()).to_canonical_json();
        let mut hasher = Sha256::new();
        hasher.update(ARTIFACT_BINDING_DOMAIN);
        hasher.update(body.as_bytes());
        hasher.finalize()
    }

    /// Converts the complete manifest to a sorted canonical [`JsonValue`].
    #[must_use]
    pub fn to_json_value(&self) -> JsonValue {
        let mut map = self.body_json_map();
        map.insert(
            "binding_sha256".to_string(),
            JsonValue::String(hex_encode(&self.binding_sha256)),
        );
        map.insert(
            "ed25519_public_key_hex".to_string(),
            match &self.ed25519_public_key_hex {
                Some(pk) => JsonValue::String(pk.clone()),
                None => JsonValue::Null,
            },
        );
        map.insert(
            "ed25519_signature_hex".to_string(),
            match &self.ed25519_signature_hex {
                Some(sig) => JsonValue::String(sig.clone()),
                None => JsonValue::Null,
            },
        );
        map.insert(
            "hmac_sha256_tag".to_string(),
            match &self.hmac_sha256_tag {
                Some(tag) => JsonValue::String(hex_encode(tag)),
                None => JsonValue::Null,
            },
        );
        JsonValue::Object(map)
    }

    /// Serializes the manifest into strict compact sorted-key canonical JSON.
    #[must_use]
    pub fn to_canonical_json(&self) -> String {
        self.to_json_value().to_canonical_json()
    }

    /// Parses an [`ArtifactBindingManifest`] from strict canonical JSON.
    pub fn from_canonical_json(input: &str) -> Result<Self, ReceiptError> {
        let val = parse_canonical_json(input)?;
        Self::from_json_value(val)
    }

    /// Parses an [`ArtifactBindingManifest`] from strict JSON allowing whitespace/key reordering.
    pub fn from_json_strict(input: &str) -> Result<Self, ReceiptError> {
        let val = parse_json_strict(input)?;
        Self::from_json_value(val)
    }

    /// Decodes an [`ArtifactBindingManifest`] from a validated [`JsonValue`], rejecting missing or
    /// unknown fields.
    pub fn from_json_value(value: JsonValue) -> Result<Self, ReceiptError> {
        const CTX: &str = "ArtifactBindingManifest";
        let mut map = match value {
            JsonValue::Object(m) => m,
            _ => {
                return Err(ReceiptError::JsonTypeMismatch {
                    field: CTX.to_string(),
                    expected: "object",
                });
            }
        };

        let artifact_name = pop_string(&mut map, CTX, "artifact_name")?;
        let artifact_sha256 = pop_hash32(&mut map, CTX, "artifact_sha256")?;
        let binding_sha256 = pop_hash32(&mut map, CTX, "binding_sha256")?;
        let ed25519_public_key_hex = pop_opt_string(&mut map, CTX, "ed25519_public_key_hex")?;
        let ed25519_signature_hex = pop_opt_string(&mut map, CTX, "ed25519_signature_hex")?;
        let git_commit_sha = pop_string(&mut map, CTX, "git_commit_sha")?;
        let hmac_sha256_tag = pop_opt_hash32(&mut map, CTX, "hmac_sha256_tag")?;
        let merkle_root = pop_hash32(&mut map, CTX, "merkle_root")?;
        let params_val = map
            .remove("parameters")
            .ok_or(ReceiptError::MissingJsonField {
                context: CTX,
                key: "parameters",
            })?;
        let params_obj = match params_val {
            JsonValue::Object(m) => m,
            _ => {
                return Err(ReceiptError::JsonTypeMismatch {
                    field: "binding.parameters".to_string(),
                    expected: "object",
                });
            }
        };
        let mut parameters = BTreeMap::new();
        for (k, v) in params_obj {
            match v {
                JsonValue::String(s) => {
                    parameters.insert(k, s);
                }
                _ => {
                    return Err(ReceiptError::JsonTypeMismatch {
                        field: format!("binding.parameters.{k}"),
                        expected: "string",
                    });
                }
            }
        }
        let receipt_sha256 = pop_hash32(&mut map, CTX, "receipt_sha256")?;
        let schema_version = pop_string(&mut map, CTX, "schema_version")?;
        let toolchain_version = pop_string(&mut map, CTX, "toolchain_version")?;

        if let Some((unknown_key, _)) = map.into_iter().next() {
            return Err(ReceiptError::UnknownJsonField {
                context: CTX,
                key: unknown_key,
            });
        }

        Ok(Self {
            schema_version,
            artifact_name,
            artifact_sha256,
            receipt_sha256,
            merkle_root,
            toolchain_version,
            git_commit_sha,
            parameters,
            binding_sha256,
            hmac_sha256_tag,
            ed25519_public_key_hex,
            ed25519_signature_hex,
        })
    }

    /// Verifies structural and digest integrity without external expectations.
    pub fn verify(&self) -> Result<(), ReceiptError> {
        self.verify_with_options(ArtifactBindingVerifyOptions::default())
    }

    /// Performs full fail-closed verification of schema, metadata, `binding_sha256`, external
    /// artifact/receipt/toolchain/git/parameter expectations, HMAC-SHA256, and Ed25519 bindings.
    pub fn verify_with_options(
        &self,
        options: ArtifactBindingVerifyOptions<'_>,
    ) -> Result<(), ReceiptError> {
        if self.schema_version != ARTIFACT_BINDING_SCHEMA_VERSION {
            return Err(ReceiptError::SchemaVersionMismatch {
                expected: ARTIFACT_BINDING_SCHEMA_VERSION,
                actual: self.schema_version.clone(),
            });
        }
        validate_binding_metadata(
            &self.artifact_name,
            &self.toolchain_version,
            &self.git_commit_sha,
        )?;

        let expected_binding = self.compute_binding_sha256();
        if !ct_eq_32(&self.binding_sha256, &expected_binding) {
            return Err(ReceiptError::ArtifactBindingInvalid {
                reason: "binding_sha256 digest mismatch".to_string(),
            });
        }

        if let Some(expected_art) = &options.expected_artifact_sha256 {
            if !ct_eq_32(&self.artifact_sha256, expected_art) {
                return Err(ReceiptError::ArtifactBindingInvalid {
                    reason: "artifact_sha256 mismatch against built artifact".to_string(),
                });
            }
        }
        if let Some(receipt) = options.expected_receipt {
            receipt.verify()?;
            if !ct_eq_32(&self.receipt_sha256, &receipt.receipt_sha256) {
                return Err(ReceiptError::ArtifactBindingInvalid {
                    reason: "receipt_sha256 mismatch against CompilationReceipt".to_string(),
                });
            }
            if !ct_eq_32(&self.merkle_root, &receipt.merkle_root) {
                return Err(ReceiptError::ArtifactBindingInvalid {
                    reason: "merkle_root mismatch against CompilationReceipt".to_string(),
                });
            }
        }
        if let Some(expected_tc) = options.expected_toolchain_version {
            if self.toolchain_version != expected_tc {
                return Err(ReceiptError::ArtifactBindingInvalid {
                    reason: "toolchain_version mismatch".to_string(),
                });
            }
        }
        if let Some(expected_git) = options.expected_git_commit_sha {
            if self.git_commit_sha != expected_git {
                return Err(ReceiptError::ArtifactBindingInvalid {
                    reason: "git_commit_sha mismatch".to_string(),
                });
            }
        }
        if let Some(expected_params) = options.expected_parameters {
            if &self.parameters != expected_params {
                return Err(ReceiptError::ArtifactBindingInvalid {
                    reason: "canonicalized parameters mismatch".to_string(),
                });
            }
        }

        if options.require_hmac && options.hmac_key.is_none() {
            return Err(ReceiptError::MissingHmacKey);
        }
        if let Some(key) = options.hmac_key {
            let Some(tag) = &self.hmac_sha256_tag else {
                return Err(ReceiptError::MissingHmacTag);
            };
            let expected_tag = hmac_sha256(key, &self.binding_sha256);
            if !ct_eq_32(tag, &expected_tag) {
                return Err(ReceiptError::HmacTagMismatch);
            }
        }

        let ed25519_pair = match (&self.ed25519_public_key_hex, &self.ed25519_signature_hex) {
            (None, None) => None,
            (Some(pk_hex), Some(sig_hex)) => {
                let pk = hex_decode_32(pk_hex)?;
                let sig = decode_lower_hex_64(sig_hex)?;
                Some((pk, sig))
            }
            _ => {
                return Err(ReceiptError::ArtifactBindingInvalid {
                    reason: "ed25519_public_key_hex and ed25519_signature_hex must both be set or both be null".to_string(),
                });
            }
        };

        if let Some(expected_pk) = &options.expected_ed25519_public_key {
            let Some((pk, _)) = &ed25519_pair else {
                return Err(ReceiptError::ArtifactBindingInvalid {
                    reason: "missing Ed25519 public key/signature pair".to_string(),
                });
            };
            if !ct_eq_32(pk, expected_pk) {
                return Err(ReceiptError::ArtifactBindingInvalid {
                    reason: "ed25519_public_key_hex mismatch".to_string(),
                });
            }
        }

        if options.require_ed25519 {
            let Some((pk, sig)) = &ed25519_pair else {
                return Err(ReceiptError::ArtifactBindingInvalid {
                    reason: "required Ed25519 signature is missing".to_string(),
                });
            };
            let Some(verifier) = options.ed25519_verifier else {
                return Err(ReceiptError::ArtifactBindingInvalid {
                    reason: "require_ed25519 set without ed25519_verifier callback".to_string(),
                });
            };
            let msg = self.ed25519_signing_message();
            if !verifier(pk, &msg, sig) {
                return Err(ReceiptError::ArtifactBindingInvalid {
                    reason: "Ed25519 signature verification failed".to_string(),
                });
            }
        } else if let (Some((pk, sig)), Some(verifier)) = (&ed25519_pair, options.ed25519_verifier)
        {
            let msg = self.ed25519_signing_message();
            if !verifier(pk, &msg, sig) {
                return Err(ReceiptError::ArtifactBindingInvalid {
                    reason: "Ed25519 signature verification failed".to_string(),
                });
            }
        }

        Ok(())
    }
}

fn validate_binding_metadata(
    artifact_name: &str,
    toolchain_version: &str,
    git_commit_sha: &str,
) -> Result<(), ReceiptError> {
    if artifact_name.is_empty() {
        return Err(ReceiptError::ArtifactBindingInvalid {
            reason: "artifact_name must not be empty".to_string(),
        });
    }
    if toolchain_version.is_empty() {
        return Err(ReceiptError::ArtifactBindingInvalid {
            reason: "toolchain_version must not be empty".to_string(),
        });
    }
    let valid_len = git_commit_sha.len() == 40 || git_commit_sha.len() == 64;
    let valid_hex = git_commit_sha
        .bytes()
        .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b));
    if !valid_len || !valid_hex {
        return Err(ReceiptError::ArtifactBindingInvalid {
            reason: "git_commit_sha must be 40 or 64 lowercase hexadecimal characters".to_string(),
        });
    }
    Ok(())
}

fn decode_lower_hex_64(hex: &str) -> Result<[u8; 64], ReceiptError> {
    if hex.len() != 128 {
        return Err(ReceiptError::ArtifactBindingInvalid {
            reason: format!(
                "ed25519_signature_hex must be 128 lowercase hex chars, got {}",
                hex.len()
            ),
        });
    }
    let first = hex_decode_32(&hex[..64])?;
    let second = hex_decode_32(&hex[64..])?;
    let mut out = [0u8; 64];
    out[..32].copy_from_slice(&first);
    out[32..].copy_from_slice(&second);
    Ok(out)
}

fn pop_string(
    map: &mut BTreeMap<String, JsonValue>,
    ctx: &'static str,
    key: &'static str,
) -> Result<String, ReceiptError> {
    match map
        .remove(key)
        .ok_or(ReceiptError::MissingJsonField { context: ctx, key })?
    {
        JsonValue::String(s) => Ok(s),
        _ => Err(ReceiptError::JsonTypeMismatch {
            field: format!("{ctx}.{key}"),
            expected: "string",
        }),
    }
}

fn pop_opt_string(
    map: &mut BTreeMap<String, JsonValue>,
    ctx: &'static str,
    key: &'static str,
) -> Result<Option<String>, ReceiptError> {
    match map
        .remove(key)
        .ok_or(ReceiptError::MissingJsonField { context: ctx, key })?
    {
        JsonValue::Null => Ok(None),
        JsonValue::String(s) => Ok(Some(s)),
        _ => Err(ReceiptError::JsonTypeMismatch {
            field: format!("{ctx}.{key}"),
            expected: "string or null",
        }),
    }
}

fn pop_hash32(
    map: &mut BTreeMap<String, JsonValue>,
    ctx: &'static str,
    key: &'static str,
) -> Result<[u8; 32], ReceiptError> {
    let s = pop_string(map, ctx, key)?;
    Ok(hex_decode_32(&s)?)
}

fn pop_opt_hash32(
    map: &mut BTreeMap<String, JsonValue>,
    ctx: &'static str,
    key: &'static str,
) -> Result<Option<[u8; 32]>, ReceiptError> {
    match pop_opt_string(map, ctx, key)? {
        None => Ok(None),
        Some(s) => Ok(Some(hex_decode_32(&s)?)),
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use xlaxiom_core::sha256;

    use super::{
        ArtifactBindingManifest, ArtifactBindingVerifyOptions, ARTIFACT_BINDING_SCHEMA_VERSION,
    };
    use crate::error::ReceiptError;
    use crate::receipt::deterministic_sample_receipt;

    #[test]
    fn artifact_binding_roundtrip_and_tamper_detection() {
        let hmac_key = b"xlaxiom-artifact-binding-test-key";
        let receipt = deterministic_sample_receipt(20_261_206, 5, Some(hmac_key));
        let artifact_bytes = b"compiled-xlaxiom-binary-or-ir-payload";
        let artifact_sha = sha256(artifact_bytes);
        let toolchain = "rustc 1.100.1 (20ddd0171 2026-11-25)";
        let commit = "99c9ef0123456789abcdef0123456789abcdef01";

        let mut params = BTreeMap::new();
        params.insert("profile".to_string(), "release".to_string());
        params.insert("target".to_string(), "x86_64-unknown-linux-gnu".to_string());

        let manifest = ArtifactBindingManifest::build(
            "xlaxiom-compile",
            artifact_sha,
            &receipt,
            toolchain,
            commit,
            params.clone(),
            Some(hmac_key),
        )
        .unwrap();

        assert_eq!(manifest.schema_version, ARTIFACT_BINDING_SCHEMA_VERSION);
        let canonical = manifest.to_canonical_json();
        let parsed = ArtifactBindingManifest::from_canonical_json(&canonical).unwrap();
        assert_eq!(parsed, manifest);
        assert_eq!(parsed.to_canonical_json(), canonical);

        assert_eq!(
            parsed.verify_with_options(ArtifactBindingVerifyOptions {
                expected_artifact_sha256: Some(artifact_sha),
                expected_receipt: Some(&receipt),
                expected_toolchain_version: Some(toolchain),
                expected_git_commit_sha: Some(commit),
                expected_parameters: Some(&params),
                hmac_key: Some(hmac_key),
                require_hmac: true,
                ..ArtifactBindingVerifyOptions::default()
            }),
            Ok(())
        );

        // 1. Built artifact bit-flip fails closed.
        let mut wrong_artifact = artifact_sha;
        wrong_artifact[0] ^= 0x01;
        assert!(matches!(
            parsed.verify_with_options(ArtifactBindingVerifyOptions {
                expected_artifact_sha256: Some(wrong_artifact),
                ..ArtifactBindingVerifyOptions::default()
            }),
            Err(ReceiptError::ArtifactBindingInvalid { .. })
        ));

        // 2. Toolchain tamper fails closed.
        let mut tc_tampered = parsed.clone();
        tc_tampered.toolchain_version = "rustc 1.99.0".to_string();
        assert!(matches!(
            tc_tampered.verify(),
            Err(ReceiptError::ArtifactBindingInvalid { .. })
        ));

        // 3. Git commit tamper fails closed.
        let mut git_tampered = parsed.clone();
        git_tampered.git_commit_sha = "0".repeat(40);
        assert!(matches!(
            git_tampered.verify(),
            Err(ReceiptError::ArtifactBindingInvalid { .. })
        ));

        // 4. Parameter tamper fails closed.
        let mut param_tampered = parsed.clone();
        param_tampered
            .parameters
            .insert("profile".to_string(), "debug".to_string());
        assert!(matches!(
            param_tampered.verify(),
            Err(ReceiptError::ArtifactBindingInvalid { .. })
        ));

        // 5. Receipt swap fails closed against expected_receipt.
        let other_receipt = deterministic_sample_receipt(999, 5, Some(hmac_key));
        assert!(matches!(
            parsed.verify_with_options(ArtifactBindingVerifyOptions {
                expected_receipt: Some(&other_receipt),
                ..ArtifactBindingVerifyOptions::default()
            }),
            Err(ReceiptError::ArtifactBindingInvalid { .. })
        ));

        // 6. Unknown JSON field injection rejected.
        let injected = canonical.replacen('{', "{\"a_evil\":\"1\",", 1);
        assert!(matches!(
            ArtifactBindingManifest::from_canonical_json(&injected),
            Err(ReceiptError::UnknownJsonField { .. })
        ));

        // 7. Ed25519 require_ed25519 fails closed when unsigned, and enforces verifier callback.
        assert!(matches!(
            parsed.verify_with_options(ArtifactBindingVerifyOptions {
                require_ed25519: true,
                ..ArtifactBindingVerifyOptions::default()
            }),
            Err(ReceiptError::ArtifactBindingInvalid { .. })
        ));

        let mut signed = parsed.clone();
        let pk = [0x11u8; 32];
        let sig = [0x22u8; 64];
        signed.attach_ed25519_signature(&pk, &sig).unwrap();
        let ok_verifier = |k: &[u8; 32], m: &[u8], s: &[u8; 64]| {
            k == &pk && s == &sig && m == signed.ed25519_signing_message().as_slice()
        };
        let bad_verifier = |_k: &[u8; 32], _m: &[u8], _s: &[u8; 64]| false;
        assert_eq!(
            signed.verify_with_options(ArtifactBindingVerifyOptions {
                expected_ed25519_public_key: Some(pk),
                ed25519_verifier: Some(&ok_verifier),
                require_ed25519: true,
                ..ArtifactBindingVerifyOptions::default()
            }),
            Ok(())
        );
        assert!(matches!(
            signed.verify_with_options(ArtifactBindingVerifyOptions {
                ed25519_verifier: Some(&bad_verifier),
                require_ed25519: true,
                ..ArtifactBindingVerifyOptions::default()
            }),
            Err(ReceiptError::ArtifactBindingInvalid { .. })
        ));
    }

    #[test]
    fn cross_language_canonical_json_parity_with_python() {
        let key = b"xlaxiom-cross-lang-fixture-key";
        let receipt = deterministic_sample_receipt(20_261_206, 5, Some(key));
        let artifact_sha = sha256(b"compiled-xlaxiom-binary-or-ir-payload");
        let mut params = BTreeMap::new();
        params.insert("target".to_string(), "x86_64-unknown-linux-gnu".to_string());
        params.insert("profile".to_string(), "release".to_string());

        let manifest = ArtifactBindingManifest::build(
            "xlaxiom-compile",
            artifact_sha,
            &receipt,
            "rustc 1.100.1 (20ddd0171 2026-11-25)",
            "99c9ef0123456789abcdef0123456789abcdef01",
            params,
            Some(key),
        )
        .unwrap();

        let expected = concat!(
            r#"{"artifact_name":"xlaxiom-compile","#,
            r#""artifact_sha256":"dfd1945a923634c86305e9e18a3e28cdea90b1181807a2661185f085f3132f60","#,
            r#""binding_sha256":"47f4801cd59831fe3cf473a1f48528a387fad6cde1da1ed9117008526e641426","#,
            r#""ed25519_public_key_hex":null,"ed25519_signature_hex":null,"#,
            r#""git_commit_sha":"99c9ef0123456789abcdef0123456789abcdef01","#,
            r#""hmac_sha256_tag":"31b7cdb889110830498969eae4cd0ca3ffd4e9d8229757e047e841c601315140","#,
            r#""merkle_root":"fd14e91781f8657eaa9559eb7578d8616a8d724cfdede1e85eadc5c3f285c5db","#,
            r#""parameters":{"profile":"release","target":"x86_64-unknown-linux-gnu"},"#,
            r#""receipt_sha256":"c2a96a4abe11c7e1f896831bcf9a383635db6a9273b173f359a9a114f9939afe","#,
            r#""schema_version":"xlaxiom.artifact-binding.v1","#,
            r#""toolchain_version":"rustc 1.100.1 (20ddd0171 2026-11-25)"}"#
        );
        assert_eq!(manifest.to_canonical_json(), expected);
    }
}
