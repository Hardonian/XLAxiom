// SPDX-License-Identifier: Apache-2.0

//! Deterministic proof-carrying compilation receipts and RFC 6962 Merkle proofs for XLAxiom.

#![forbid(unsafe_code)]

pub mod error;
pub mod merkle;
pub mod receipt;
pub mod tamper;

pub use error::ReceiptError;
pub use merkle::{
    compute_merkle_root, hash_empty, hash_internal, hash_leaf, largest_power_of_two_lt,
    merkle_root_from_leaf_hashes, MerkleInclusionProof, MerkleTree, LEAF_DOMAIN_PREFIX,
    NODE_DOMAIN_PREFIX,
};
pub use receipt::{
    compute_genesis_commitment, deterministic_sample_receipt, parse_canonical_json,
    parse_json_strict, CompilationReceipt, JsonValue, PassRecord, PassWitness, PrecisionContract,
    VerifyOptions, RECEIPT_SCHEMA_VERSION,
};
pub use tamper::{run_10_vector_tamper_suite, TamperVectorResult};
