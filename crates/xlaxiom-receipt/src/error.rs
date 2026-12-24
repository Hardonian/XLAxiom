// SPDX-License-Identifier: Apache-2.0

//! Structured error types for proof-carrying compilation receipts and RFC 6962 Merkle verification.

use std::fmt;

use xlaxiom_core::CoreError;

/// Errors produced during receipt construction, canonical JSON parsing, and cryptographic verification.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ReceiptError {
    /// Underlying core error (such as invalid 64-character lowercase hex or unknown MLIR dtype).
    Core(CoreError),
    /// Compilation receipt contained zero compiler pass witnesses.
    EmptyPassLog,
    /// Declared `pass_count` did not match `passes.len()`.
    PassCountMismatch {
        /// Declared pass count field.
        declared: u64,
        /// Actual number of pass witness entries.
        actual: usize,
    },
    /// Receipt `schema_version` did not match `"xlaxiom.receipt.v1"`.
    SchemaVersionMismatch {
        /// Expected schema version string.
        expected: &'static str,
        /// Observed schema version string.
        actual: String,
    },
    /// Precision contract contained an invalid configuration.
    InvalidPrecisionContract {
        /// Human-readable validation failure reason.
        reason: String,
    },
    /// Receipt `source_ir_sha256` did not match expected source commitment or pass 0 input.
    SourceHashMismatch,
    /// Receipt `target_ir_sha256` did not match expected target commitment or final pass output.
    TargetHashMismatch,
    /// Mesh commitment hash did not match expected commitment or drifted across passes.
    MeshCommitmentMismatch,
    /// Pass witness `pass_index` was not strictly sequential from `0`.
    PassIndexMismatch {
        /// Expected zero-based pass index.
        expected: u64,
        /// Observed pass index.
        actual: u64,
    },
    /// Pass witness had an empty `pass_name`.
    EmptyPassName {
        /// Zero-based pass index with empty name.
        pass_index: u64,
    },
    /// Pass `i` input IR digest did not equal pass `i - 1` output IR digest.
    PassChainMismatch {
        /// Zero-based pass index where IR adjacency broke.
        pass_index: u64,
    },
    /// Pass 0 `prev_witness_sha256` did not match the deterministic genesis commitment.
    GenesisCommitmentMismatch,
    /// Pass `i` `prev_witness_sha256` did not equal pass `i - 1` `witness_sha256`.
    HashChainMismatch {
        /// Zero-based pass index where the hash chain broke.
        pass_index: u64,
    },
    /// Recomputed `witness_sha256` did not match the recorded digest.
    WitnessDigestMismatch {
        /// Zero-based pass index with invalid witness digest.
        pass_index: u64,
    },
    /// Pass observed ULP error exceeded the `PrecisionContract::max_ulp` bound.
    UlpContractBreach {
        /// Zero-based pass index that breached the ULP budget.
        pass_index: u64,
        /// Observed ULP error recorded in the pass witness.
        observed: u64,
        /// Maximum allowed ULP budget from the precision contract.
        max_allowed: u64,
    },
    /// Pass violated a boolean IEEE-754 preservation guarantee required by the contract.
    PrecisionPolicyViolation {
        /// Zero-based pass index violating the policy.
        pass_index: u64,
        /// Policy field name that was violated.
        policy: &'static str,
    },
    /// Recomputed RFC 6962 Merkle root did not match `receipt.merkle_root`.
    MerkleRootMismatch,
    /// Attempted to construct or verify an inclusion proof against an empty Merkle tree.
    MerkleEmptyTree,
    /// Merkle leaf index was out of bounds for the tree size.
    MerkleIndexOutOfBounds {
        /// Requested leaf index.
        index: usize,
        /// Total leaves in the tree.
        leaf_count: usize,
    },
    /// RFC 6962 audit path length did not match the deterministic tree topology for `(leaf_index, leaf_count)`.
    MerkleProofLengthMismatch {
        /// Expected audit path hash count.
        expected: usize,
        /// Actual audit path hash count.
        actual: usize,
    },
    /// Supplied leaf data did not hash (`0x00 || leaf`) to the proof's `leaf_hash`.
    MerkleLeafHashMismatch,
    /// Reconstructed Merkle root from the inclusion proof did not match the expected root.
    MerkleProofRootMismatch,
    /// Recomputed `receipt_sha256` did not match the recorded digest.
    ReceiptDigestMismatch,
    /// HMAC verification was requested or keyed, but `hmac_sha256_tag` was `null`.
    MissingHmacTag,
    /// `require_hmac` was set without supplying an HMAC key.
    MissingHmacKey,
    /// Constant-time HMAC-SHA256 verification failed.
    HmacTagMismatch,
    /// Canonical JSON object contained a duplicate key.
    DuplicateJsonKey {
        /// Duplicated key string.
        key: String,
    },
    /// JSON object contained an unknown or injected field rejected by the strict schema.
    UnknownJsonField {
        /// Schema object context.
        context: &'static str,
        /// Unknown key name.
        key: String,
    },
    /// JSON object missed a required schema field.
    MissingJsonField {
        /// Schema object context.
        context: &'static str,
        /// Missing field name.
        key: &'static str,
    },
    /// JSON string used a non-canonical escape (such as `\/`, `\u0041`, `\u000a`, or uppercase hex).
    NonCanonicalJsonEscape {
        /// Byte offset in input JSON.
        offset: usize,
    },
    /// JSON string used an invalid escape sequence.
    InvalidJsonEscape {
        /// Byte offset in input JSON.
        offset: usize,
    },
    /// JSON string contained an unescaped ASCII control character (`< 0x20`).
    UnescapedControlChar {
        /// Byte offset in input JSON.
        offset: usize,
        /// Control byte value.
        byte: u8,
    },
    /// JSON input contained trailing bytes after the root value.
    TrailingJsonBytes {
        /// Byte offset where trailing data began.
        offset: usize,
    },
    /// Canonical JSON object keys were not strictly ordered lexicographically.
    UnsortedJsonKeys {
        /// Previous key.
        prev: String,
        /// Out-of-order subsequent key.
        current: String,
    },
    /// Canonical JSON contained forbidden whitespace outside string literals.
    NonCanonicalWhitespace {
        /// Byte offset of unexpected whitespace.
        offset: usize,
    },
    /// JSON nesting exceeded the recursion depth guard.
    JsonDepthExceeded {
        /// Maximum supported nesting depth.
        max_depth: usize,
    },
    /// Malformed JSON syntax.
    InvalidJsonSyntax {
        /// Byte offset of syntax error.
        offset: usize,
        /// Short diagnostic message.
        detail: &'static str,
    },
    /// JSON field value had an unexpected type.
    JsonTypeMismatch {
        /// Field or path description.
        field: String,
        /// Expected JSON type name.
        expected: &'static str,
    },
    /// JSON integer literal was invalid, non-canonical, negative, or overflowed `u64`.
    InvalidJsonInteger {
        /// Byte offset of integer token.
        offset: usize,
        /// Short diagnostic message.
        detail: &'static str,
    },
    /// Artifact binding manifest failed validation or cryptographic verification.
    ArtifactBindingInvalid {
        /// Structured reason describing the binding mismatch or validation error.
        reason: String,
    },
}

impl From<CoreError> for ReceiptError {
    fn from(err: CoreError) -> Self {
        Self::Core(err)
    }
}

impl fmt::Display for ReceiptError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Core(err) => write!(f, "core validation error: {err}"),
            Self::EmptyPassLog => write!(f, "compilation receipt pass log must not be empty"),
            Self::PassCountMismatch { declared, actual } => {
                write!(f, "pass_count mismatch: declared {declared}, got {actual}")
            }
            Self::SchemaVersionMismatch { expected, actual } => {
                write!(
                    f,
                    "schema_version mismatch: expected {expected:?}, got {actual:?}"
                )
            }
            Self::InvalidPrecisionContract { reason } => {
                write!(f, "invalid precision contract: {reason}")
            }
            Self::SourceHashMismatch => write!(f, "source_ir_sha256 mismatch"),
            Self::TargetHashMismatch => write!(f, "target_ir_sha256 mismatch"),
            Self::MeshCommitmentMismatch => write!(f, "mesh_commitment_sha256 mismatch"),
            Self::PassIndexMismatch { expected, actual } => {
                write!(f, "pass_index mismatch: expected {expected}, got {actual}")
            }
            Self::EmptyPassName { pass_index } => {
                write!(f, "pass {pass_index} has an empty pass_name")
            }
            Self::PassChainMismatch { pass_index } => {
                write!(
                    f,
                    "pass {pass_index} input_ir_sha256 does not match prior pass output"
                )
            }
            Self::GenesisCommitmentMismatch => {
                write!(f, "pass 0 prev_witness_sha256 does not match genesis commitment")
            }
            Self::HashChainMismatch { pass_index } => {
                write!(
                    f,
                    "pass {pass_index} prev_witness_sha256 does not match prior witness_sha256"
                )
            }
            Self::WitnessDigestMismatch { pass_index } => {
                write!(f, "pass {pass_index} witness_sha256 digest mismatch")
            }
            Self::UlpContractBreach {
                pass_index,
                observed,
                max_allowed,
            } => write!(
                f,
                "ULP contract breach at pass {pass_index}: observed {observed} > max_ulp {max_allowed}"
            ),
            Self::PrecisionPolicyViolation { pass_index, policy } => {
                write!(
                    f,
                    "precision policy {policy:?} violated at pass {pass_index}"
                )
            }
            Self::MerkleRootMismatch => write!(f, "RFC 6962 merkle_root mismatch"),
            Self::MerkleEmptyTree => write!(f, "cannot prove or verify inclusion in empty Merkle tree"),
            Self::MerkleIndexOutOfBounds { index, leaf_count } => {
                write!(f, "Merkle leaf index {index} out of bounds for {leaf_count} leaves")
            }
            Self::MerkleProofLengthMismatch { expected, actual } => {
                write!(f, "Merkle audit path length mismatch: expected {expected}, got {actual}")
            }
            Self::MerkleLeafHashMismatch => write!(f, "Merkle leaf hash does not match 0x00 || leaf"),
            Self::MerkleProofRootMismatch => {
                write!(f, "Merkle inclusion proof failed to reconstruct expected root")
            }
            Self::ReceiptDigestMismatch => write!(f, "receipt_sha256 digest mismatch"),
            Self::MissingHmacTag => write!(f, "receipt is missing required hmac_sha256_tag"),
            Self::MissingHmacKey => write!(f, "HMAC verification requested without an HMAC key"),
            Self::HmacTagMismatch => write!(f, "hmac_sha256_tag verification failed"),
            Self::DuplicateJsonKey { key } => write!(f, "duplicate JSON key {key:?}"),
            Self::UnknownJsonField { context, key } => {
                write!(f, "unknown JSON field {key:?} in {context}")
            }
            Self::MissingJsonField { context, key } => {
                write!(f, "missing required JSON field {key:?} in {context}")
            }
            Self::NonCanonicalJsonEscape { offset } => {
                write!(f, "non-canonical JSON escape at byte offset {offset}")
            }
            Self::InvalidJsonEscape { offset } => {
                write!(f, "invalid JSON escape at byte offset {offset}")
            }
            Self::UnescapedControlChar { offset, byte } => {
                write!(f, "unescaped JSON control byte 0x{byte:02x} at offset {offset}")
            }
            Self::TrailingJsonBytes { offset } => {
                write!(f, "trailing bytes in JSON input at offset {offset}")
            }
            Self::UnsortedJsonKeys { prev, current } => {
                write!(f, "unsorted canonical JSON keys: {prev:?} precedes {current:?}")
            }
            Self::NonCanonicalWhitespace { offset } => {
                write!(f, "non-canonical JSON whitespace at offset {offset}")
            }
            Self::JsonDepthExceeded { max_depth } => {
                write!(f, "JSON nesting exceeded maximum depth {max_depth}")
            }
            Self::InvalidJsonSyntax { offset, detail } => {
                write!(f, "invalid JSON syntax at offset {offset}: {detail}")
            }
            Self::JsonTypeMismatch { field, expected } => {
                write!(f, "JSON type mismatch for {field}: expected {expected}")
            }
            Self::InvalidJsonInteger { offset, detail } => {
                write!(f, "invalid JSON integer at offset {offset}: {detail}")
            }
            Self::ArtifactBindingInvalid { reason } => {
                write!(f, "artifact binding verification failed: {reason}")
            }
        }
    }
}

impl std::error::Error for ReceiptError {}
