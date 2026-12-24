// SPDX-License-Identifier: Apache-2.0

//! Deterministic proof-carrying compilation receipts and RFC 6962 Merkle proofs for XLAxiom.
//!
//! # Examples
//!
//! ```rust
//! use xlaxiom_receipt::{compute_rfc6962_path, MerkleVerifyError};
//!
//! let path = compute_rfc6962_path(1, 3).expect("valid index");
//! assert_eq!(path.depth, 2);
//! assert_eq!(compute_rfc6962_path(0, 0), Err(MerkleVerifyError::EmptyTree));
//! ```

#![cfg_attr(not(feature = "std"), no_std)]
#![forbid(unsafe_code)]

#[cfg(feature = "std")]
pub mod binding;
#[cfg(feature = "std")]
pub mod error;
#[cfg(feature = "std")]
pub mod merkle;
pub mod merkle_verify;
#[cfg(feature = "std")]
pub mod receipt;
#[cfg(feature = "std")]
pub mod tamper;

pub use merkle_verify::{
    checked_largest_power_of_two_lt, compute_merkle_root_from_hashes, compute_rfc6962_path,
    fold_rfc6962_audit_path, verify_merkle_inclusion_root, MerkleVerifyError, Rfc6962Path,
    MAX_MERKLE_DEPTH,
};

#[cfg(feature = "std")]
pub use binding::{
    ArtifactBindingManifest, ArtifactBindingVerifyOptions, Ed25519VerifyFn,
    ARTIFACT_BINDING_DOMAIN, ARTIFACT_BINDING_ED25519_DOMAIN, ARTIFACT_BINDING_SCHEMA_VERSION,
};

#[cfg(feature = "std")]
pub use error::ReceiptError;
#[cfg(feature = "std")]
pub use merkle::{
    compute_merkle_root, hash_empty, hash_internal, hash_leaf, largest_power_of_two_lt,
    merkle_root_from_leaf_hashes, MerkleInclusionProof, MerkleTree, LEAF_DOMAIN_PREFIX,
    NODE_DOMAIN_PREFIX,
};
#[cfg(feature = "std")]
pub use receipt::{
    compute_genesis_commitment, deterministic_sample_receipt, parse_canonical_json,
    parse_json_strict, CompilationReceipt, JsonValue, PassRecord, PassWitness, PrecisionContract,
    VerifyOptions, RECEIPT_SCHEMA_VERSION,
};
#[cfg(feature = "std")]
pub use tamper::{run_10_vector_tamper_suite, TamperVectorResult};
