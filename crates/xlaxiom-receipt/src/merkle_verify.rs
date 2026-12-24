// SPDX-License-Identifier: Apache-2.0

//! Pure, panic-free RFC 6962 Merkle tree geometry and inclusion-proof verification kernel.
//!
//! Designed as a self-contained, zero-allocation, Aeneas-friendly verification target:
//! - `#![forbid(unsafe_code)]` (inherited from crate root), zero I/O, zero `async`.
//! - Zero `String`, `Vec`, `BTreeMap`, closures, trait objects, or labeled nested loops.
//! - Explicit bounds checks and total checked split arithmetic (`Option`/`Result`) so
//!   every function terminates without panicking on arbitrary inputs.

use xlaxiom_core::{ct_eq_32, sha256, Sha256};

/// RFC 6962 leaf domain separation byte (`0x00`).
pub const LEAF_DOMAIN_PREFIX: u8 = 0x00;

/// RFC 6962 interior node domain separation byte (`0x01`).
pub const NODE_DOMAIN_PREFIX: u8 = 0x01;

/// Maximum possible RFC 6962 tree depth plus one guard slot (`usize::BITS + 1`).
pub const MAX_MERKLE_DEPTH: usize = usize::BITS as usize + 1;

/// Pure, `Copy`-only error type for RFC 6962 Merkle path and root verification.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MerkleVerifyError {
    /// Attempted to verify an inclusion proof against an empty tree (`leaf_count == 0`).
    EmptyTree,
    /// `leaf_index >= leaf_count`.
    IndexOutOfBounds {
        /// Requested leaf index.
        index: usize,
        /// Total leaves in the tree.
        leaf_count: usize,
    },
    /// Audit path length did not match the exact RFC 6962 tree depth for `(leaf_index, leaf_count)`.
    ProofLengthMismatch {
        /// Expected audit path hash count.
        expected: usize,
        /// Actual audit path hash count.
        actual: usize,
    },
    /// Reconstructed Merkle root did not match the expected root digest.
    RootMismatch,
}

/// Fixed-capacity stack encoding of top-down RFC 6962 split decisions for a leaf.
///
/// Entries `is_left[0..depth]` record whether the target leaf descends into the left (`true`)
/// or right (`false`) subtree at each level from the root (`0`) down to the leaf (`depth - 1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Rfc6962Path {
    /// Exact number of interior splits along the path (`0 <= depth < MAX_MERKLE_DEPTH`).
    pub depth: usize,
    /// Top-down left/right branch flags; only indices `0..depth` are meaningful.
    pub is_left: [bool; MAX_MERKLE_DEPTH],
}

/// Returns the largest power of two strictly less than `n` (`k < n <= 2 * k`),
/// or `None` if `n < 2`.
#[inline]
#[must_use]
pub const fn checked_largest_power_of_two_lt(n: usize) -> Option<usize> {
    if n < 2 {
        return None;
    }
    let shift = usize::BITS - 1 - (n - 1).leading_zeros();
    Some(1usize << shift)
}

/// Computes the RFC 6962 empty Merkle tree root: `SHA256(b"")`.
#[must_use]
pub fn hash_empty() -> [u8; 32] {
    sha256(b"")
}

/// Computes the RFC 6962 domain-separated interior node hash: `SHA256(0x01 || left || right)`.
#[must_use]
pub fn hash_internal(left: &[u8; 32], right: &[u8; 32]) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(&[NODE_DOMAIN_PREFIX]);
    hasher.update(left);
    hasher.update(right);
    hasher.finalize()
}

/// Computes the RFC 6962 Merkle tree root from pre-hashed `0x00 || leaf` digests.
///
/// For an empty slice, returns `SHA256(b"")`. Never duplicates odd trailing leaves.
#[must_use]
pub fn compute_merkle_root_from_hashes(leaf_hashes: &[[u8; 32]]) -> [u8; 32] {
    let n = leaf_hashes.len();
    if n == 0 {
        return hash_empty();
    }
    if n == 1 {
        return leaf_hashes[0];
    }
    match checked_largest_power_of_two_lt(n) {
        Some(k) => {
            let left = compute_merkle_root_from_hashes(&leaf_hashes[..k]);
            let right = compute_merkle_root_from_hashes(&leaf_hashes[k..]);
            hash_internal(&left, &right)
        }
        None => hash_empty(),
    }
}

/// Computes the exact top-down RFC 6962 split path for `(leaf_index, leaf_count)`.
pub fn compute_rfc6962_path(
    leaf_index: usize,
    leaf_count: usize,
) -> Result<Rfc6962Path, MerkleVerifyError> {
    if leaf_count == 0 {
        return Err(MerkleVerifyError::EmptyTree);
    }
    if leaf_index >= leaf_count {
        return Err(MerkleVerifyError::IndexOutOfBounds {
            index: leaf_index,
            leaf_count,
        });
    }

    let mut is_left = [false; MAX_MERKLE_DEPTH];
    let mut depth = 0usize;
    let mut n = leaf_count;
    let mut m = leaf_index;

    while n > 1 {
        let Some(k) = checked_largest_power_of_two_lt(n) else {
            break;
        };
        if depth >= MAX_MERKLE_DEPTH {
            return Err(MerkleVerifyError::RootMismatch);
        }
        if m < k {
            is_left[depth] = true;
            n = k;
        } else {
            is_left[depth] = false;
            m -= k;
            n -= k;
        }
        depth += 1;
    }

    Ok(Rfc6962Path { depth, is_left })
}

/// Folds `leaf_hash` with `audit_path` bottom-up along a precomputed [`Rfc6962Path`].
pub fn fold_rfc6962_audit_path(
    leaf_hash: &[u8; 32],
    audit_path: &[[u8; 32]],
    path: &Rfc6962Path,
) -> Result<[u8; 32], MerkleVerifyError> {
    if path.depth > MAX_MERKLE_DEPTH || audit_path.len() != path.depth {
        return Err(MerkleVerifyError::ProofLengthMismatch {
            expected: path.depth,
            actual: audit_path.len(),
        });
    }

    let mut acc = *leaf_hash;
    let mut step = 0usize;
    while step < path.depth {
        let sibling = &audit_path[step];
        let level = path.depth - 1 - step;
        acc = if path.is_left[level] {
            hash_internal(&acc, sibling)
        } else {
            hash_internal(sibling, &acc)
        };
        step += 1;
    }
    Ok(acc)
}

/// Verifies that `leaf_hash` and `audit_path` reconstruct `expected_root` under exact
/// RFC 6962 `(leaf_index, leaf_count)` tree geometry using constant-time digest comparison.
pub fn verify_merkle_inclusion_root(
    leaf_index: usize,
    leaf_count: usize,
    leaf_hash: &[u8; 32],
    audit_path: &[[u8; 32]],
    expected_root: &[u8; 32],
) -> Result<(), MerkleVerifyError> {
    let path = compute_rfc6962_path(leaf_index, leaf_count)?;
    let computed_root = fold_rfc6962_audit_path(leaf_hash, audit_path, &path)?;
    if !ct_eq_32(&computed_root, expected_root) {
        return Err(MerkleVerifyError::RootMismatch);
    }
    Ok(())
}
