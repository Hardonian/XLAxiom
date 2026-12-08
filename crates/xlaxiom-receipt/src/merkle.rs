// SPDX-License-Identifier: Apache-2.0

//! RFC 6962 domain-separated binary Merkle trees and non-malleable inclusion proofs.
//!
//! - Empty tree root: `SHA256(b"")`
//! - Leaf hash: `SHA256(0x00 || leaf_bytes)`
//! - Internal node hash: `SHA256(0x01 || left || right)`
//! - Split rule for `n > 1`: largest power of two strictly less than `n` (`k < n <= 2k`),
//!   with **no odd-leaf duplication**, eliminating CVE-2012-2459 second-preimage / tail-duplication malleability.

use xlaxiom_core::{ct_eq_32, hex_encode, sha256, Sha256};

use crate::error::ReceiptError;

/// RFC 6962 leaf domain separation byte (`0x00`).
pub const LEAF_DOMAIN_PREFIX: u8 = 0x00;

/// RFC 6962 interior node domain separation byte (`0x01`).
pub const NODE_DOMAIN_PREFIX: u8 = 0x01;

/// Computes the RFC 6962 empty Merkle tree root: `SHA256(b"")`.
#[must_use]
pub fn hash_empty() -> [u8; 32] {
    sha256(b"")
}

/// Computes the RFC 6962 domain-separated leaf hash: `SHA256(0x00 || leaf)`.
#[must_use]
pub fn hash_leaf(leaf: &[u8]) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(&[LEAF_DOMAIN_PREFIX]);
    hasher.update(leaf);
    hasher.finalize()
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

/// Returns the largest power of two strictly less than `n` (`k < n <= 2*k`) for `n >= 2`.
///
/// # Panics
/// Panics in debug or release if `n < 2` (guarded by all internal callers).
#[inline]
#[must_use]
pub fn largest_power_of_two_lt(n: usize) -> usize {
    assert!(n >= 2, "largest_power_of_two_lt requires n >= 2");
    1usize << (usize::BITS - 1 - (n - 1).leading_zeros())
}

/// Computes the RFC 6962 Merkle tree root directly from raw leaf byte slices.
#[must_use]
pub fn compute_merkle_root<T: AsRef<[u8]>>(leaves: &[T]) -> [u8; 32] {
    if leaves.is_empty() {
        return hash_empty();
    }
    let leaf_hashes: Vec<[u8; 32]> = leaves.iter().map(|leaf| hash_leaf(leaf.as_ref())).collect();
    merkle_root_from_leaf_hashes(&leaf_hashes)
}

/// Computes the RFC 6962 Merkle tree root from pre-hashed `0x00 || leaf` digests.
///
/// For empty slice, returns `SHA256(b"")`. Never duplicates odd trailing leaves.
#[must_use]
pub fn merkle_root_from_leaf_hashes(leaf_hashes: &[[u8; 32]]) -> [u8; 32] {
    match leaf_hashes.len() {
        0 => hash_empty(),
        1 => leaf_hashes[0],
        n => {
            let k = largest_power_of_two_lt(n);
            let left = merkle_root_from_leaf_hashes(&leaf_hashes[..k]);
            let right = merkle_root_from_leaf_hashes(&leaf_hashes[k..]);
            hash_internal(&left, &right)
        }
    }
}

/// Non-malleable RFC 6962 inclusion proof for a single leaf in a Merkle tree of size `leaf_count`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MerkleInclusionProof {
    /// Zero-based index of the proven leaf.
    pub leaf_index: usize,
    /// Total number of leaves in the committed tree (`>= 1`).
    pub leaf_count: usize,
    /// RFC 6962 domain-separated leaf digest (`SHA256(0x00 || leaf_bytes)`).
    pub leaf_hash: [u8; 32],
    /// Audit path sibling hashes ordered from deepest sibling (nearest leaf) to top split sibling.
    pub audit_path: Vec<[u8; 32]>,
}

impl MerkleInclusionProof {
    /// Verifies that raw `leaf_data` hashes (`0x00 || leaf_data`) to `self.leaf_hash`
    /// and that `self.audit_path` reconstructs `expected_root` for `(leaf_index, leaf_count)`.
    pub fn verify_leaf(
        &self,
        leaf_data: &[u8],
        expected_root: &[u8; 32],
    ) -> Result<(), ReceiptError> {
        let computed_leaf = hash_leaf(leaf_data);
        if !ct_eq_32(&computed_leaf, &self.leaf_hash) {
            return Err(ReceiptError::MerkleLeafHashMismatch);
        }
        self.verify_root(expected_root)
    }

    /// Verifies `self.leaf_hash` and `self.audit_path` reconstruct `expected_root`
    /// under exact RFC 6962 `(leaf_index, leaf_count)` tree geometry.
    pub fn verify_root(&self, expected_root: &[u8; 32]) -> Result<(), ReceiptError> {
        if self.leaf_count == 0 {
            return Err(ReceiptError::MerkleEmptyTree);
        }
        if self.leaf_index >= self.leaf_count {
            return Err(ReceiptError::MerkleIndexOutOfBounds {
                index: self.leaf_index,
                leaf_count: self.leaf_count,
            });
        }

        // Record top-down split decisions (whether the target leaf lies in the left subtree).
        // For any `usize` up to 64 bits, depth <= 64.
        let mut is_left_stack = [false; usize::BITS as usize + 1];
        let mut depth = 0usize;
        let mut n = self.leaf_count;
        let mut m = self.leaf_index;
        while n > 1 {
            let k = largest_power_of_two_lt(n);
            if m < k {
                is_left_stack[depth] = true;
                n = k;
            } else {
                is_left_stack[depth] = false;
                m -= k;
                n -= k;
            }
            depth += 1;
        }

        if self.audit_path.len() != depth {
            return Err(ReceiptError::MerkleProofLengthMismatch {
                expected: depth,
                actual: self.audit_path.len(),
            });
        }

        let mut acc = self.leaf_hash;
        for (step, sibling) in self.audit_path.iter().enumerate() {
            let is_left = is_left_stack[depth - 1 - step];
            acc = if is_left {
                hash_internal(&acc, sibling)
            } else {
                hash_internal(sibling, &acc)
            };
        }

        if !ct_eq_32(&acc, expected_root) {
            return Err(ReceiptError::MerkleProofRootMismatch);
        }
        Ok(())
    }

    /// Serializes this inclusion proof as canonical sorted-key JSON.
    #[must_use]
    pub fn to_canonical_json(&self) -> String {
        let mut out = String::new();
        out.push_str("{\"audit_path\":[");
        for (idx, node) in self.audit_path.iter().enumerate() {
            if idx > 0 {
                out.push(',');
            }
            out.push('"');
            out.push_str(&hex_encode(node));
            out.push('"');
        }
        out.push_str("],\"leaf_count\":");
        out.push_str(&self.leaf_count.to_string());
        out.push_str(",\"leaf_hash\":\"");
        out.push_str(&hex_encode(&self.leaf_hash));
        out.push_str("\",\"leaf_index\":");
        out.push_str(&self.leaf_index.to_string());
        out.push('}');
        out
    }
}

/// Complete RFC 6962 binary Merkle tree with O(log N) inclusion proof generation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MerkleTree {
    leaf_hashes: Vec<[u8; 32]>,
    root: [u8; 32],
}

impl MerkleTree {
    /// Builds an RFC 6962 Merkle tree from raw leaf payloads.
    #[must_use]
    pub fn from_leaves<T: AsRef<[u8]>>(leaves: &[T]) -> Self {
        let leaf_hashes: Vec<[u8; 32]> =
            leaves.iter().map(|leaf| hash_leaf(leaf.as_ref())).collect();
        let root = merkle_root_from_leaf_hashes(&leaf_hashes);
        Self { leaf_hashes, root }
    }

    /// Returns the 32-byte RFC 6962 Merkle root.
    #[must_use]
    pub const fn root(&self) -> [u8; 32] {
        self.root
    }

    /// Returns the number of leaves in the tree.
    #[must_use]
    pub fn len(&self) -> usize {
        self.leaf_hashes.len()
    }

    /// Returns `true` if the tree contains zero leaves.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.leaf_hashes.is_empty()
    }

    /// Returns the domain-separated leaf hashes (`0x00 || leaf`).
    #[must_use]
    pub fn leaf_hashes(&self) -> &[[u8; 32]] {
        &self.leaf_hashes
    }

    /// Generates an RFC 6962 `MerkleInclusionProof` for `leaf_index`.
    pub fn inclusion_proof(&self, leaf_index: usize) -> Result<MerkleInclusionProof, ReceiptError> {
        let leaf_count = self.leaf_hashes.len();
        if leaf_count == 0 {
            return Err(ReceiptError::MerkleEmptyTree);
        }
        if leaf_index >= leaf_count {
            return Err(ReceiptError::MerkleIndexOutOfBounds {
                index: leaf_index,
                leaf_count,
            });
        }
        let mut audit_path = Vec::new();
        collect_audit_path(&self.leaf_hashes, leaf_index, &mut audit_path);
        Ok(MerkleInclusionProof {
            leaf_index,
            leaf_count,
            leaf_hash: self.leaf_hashes[leaf_index],
            audit_path,
        })
    }
}

fn collect_audit_path(leaf_hashes: &[[u8; 32]], leaf_index: usize, out: &mut Vec<[u8; 32]>) {
    let n = leaf_hashes.len();
    if n <= 1 {
        return;
    }
    let k = largest_power_of_two_lt(n);
    if leaf_index < k {
        collect_audit_path(&leaf_hashes[..k], leaf_index, out);
        out.push(merkle_root_from_leaf_hashes(&leaf_hashes[k..]));
    } else {
        collect_audit_path(&leaf_hashes[k..], leaf_index - k, out);
        out.push(merkle_root_from_leaf_hashes(&leaf_hashes[..k]));
    }
}

#[cfg(test)]
mod tests {
    use xlaxiom_core::{hex_encode, sha256};

    use super::{
        compute_merkle_root, hash_empty, hash_internal, hash_leaf, largest_power_of_two_lt,
        MerkleInclusionProof, MerkleTree,
    };
    use crate::error::ReceiptError;

    #[test]
    fn empty_tree_matches_sha256_empty() {
        let empty: &[&[u8]] = &[];
        let root = compute_merkle_root(empty);
        assert_eq!(root, hash_empty());
        assert_eq!(
            hex_encode(&root),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );

        let tree = MerkleTree::from_leaves(empty);
        assert!(tree.is_empty());
        assert_eq!(tree.len(), 0);
        assert_eq!(tree.root(), root);
        assert_eq!(tree.inclusion_proof(0), Err(ReceiptError::MerkleEmptyTree));
    }

    #[test]
    fn single_leaf_uses_0x00_domain_separation_and_empty_audit_path() {
        let leaf = b"pass-0";
        let expected_leaf_hash = sha256(b"\x00pass-0");
        assert_eq!(hash_leaf(leaf), expected_leaf_hash);
        assert_ne!(expected_leaf_hash, sha256(leaf));

        let tree = MerkleTree::from_leaves(&[leaf.as_slice()]);
        assert_eq!(tree.root(), expected_leaf_hash);
        let proof = tree.inclusion_proof(0).unwrap();
        assert!(proof.audit_path.is_empty());
        assert_eq!(proof.verify_leaf(leaf, &tree.root()), Ok(()));
    }

    #[test]
    fn largest_power_of_two_lt_matches_rfc6962_splits() {
        assert_eq!(largest_power_of_two_lt(2), 1);
        assert_eq!(largest_power_of_two_lt(3), 2);
        assert_eq!(largest_power_of_two_lt(4), 2);
        assert_eq!(largest_power_of_two_lt(5), 4);
        assert_eq!(largest_power_of_two_lt(6), 4);
        assert_eq!(largest_power_of_two_lt(7), 4);
        assert_eq!(largest_power_of_two_lt(8), 4);
        assert_eq!(largest_power_of_two_lt(9), 8);
    }

    #[test]
    fn inclusion_proofs_verify_across_odd_and_even_tree_sizes() {
        for count in 1usize..=17 {
            let leaves: Vec<Vec<u8>> = (0..count)
                .map(|idx| format!("leaf-{idx:02}").into_bytes())
                .collect();
            let tree = MerkleTree::from_leaves(&leaves);
            assert_eq!(tree.len(), count);
            assert_eq!(tree.root(), compute_merkle_root(&leaves));

            for (idx, leaf) in leaves.iter().enumerate() {
                let proof = tree.inclusion_proof(idx).unwrap();
                assert_eq!(
                    proof.verify_leaf(leaf, &tree.root()),
                    Ok(()),
                    "count={count}, idx={idx}"
                );
                // Wrong leaf payload must fail leaf hash check.
                assert_eq!(
                    proof.verify_leaf(b"wrong-leaf", &tree.root()),
                    Err(ReceiptError::MerkleLeafHashMismatch)
                );
                // Wrong index must fail root or length check.
                if count > 1 {
                    let mut wrong_idx = proof.clone();
                    wrong_idx.leaf_index = (idx + 1) % count;
                    assert!(wrong_idx.verify_leaf(leaf, &tree.root()).is_err());
                }
            }
            assert_eq!(
                tree.inclusion_proof(count),
                Err(ReceiptError::MerkleIndexOutOfBounds {
                    index: count,
                    leaf_count: count,
                })
            );
        }
    }

    #[test]
    fn defeats_cve_2012_2459_odd_leaf_duplication_malleability() {
        let leaves_3 = [b"a".as_slice(), b"b".as_slice(), b"c".as_slice()];
        let leaves_4_dup = [
            b"a".as_slice(),
            b"b".as_slice(),
            b"c".as_slice(),
            b"c".as_slice(),
        ];
        let tree_3 = MerkleTree::from_leaves(&leaves_3);
        let tree_4_dup = MerkleTree::from_leaves(&leaves_4_dup);
        assert_ne!(tree_3.root(), tree_4_dup.root());

        // Bitcoin-style duplicate proof for leaf 2 in [a, b, c, c] has audit path [H(c), H(ab)] (len 2),
        // whereas RFC 6962 proof for leaf 2 in [a, b, c] has audit path [H(ab)] (len 1).
        let dup_proof = tree_4_dup.inclusion_proof(2).unwrap();
        assert_eq!(dup_proof.audit_path.len(), 2);
        assert_eq!(
            dup_proof.verify_leaf(b"c", &tree_3.root()),
            Err(ReceiptError::MerkleProofRootMismatch)
        );

        let mut coerced = dup_proof;
        coerced.leaf_count = 3;
        assert_eq!(
            coerced.verify_leaf(b"c", &tree_3.root()),
            Err(ReceiptError::MerkleProofLengthMismatch {
                expected: 1,
                actual: 2,
            })
        );
    }

    #[test]
    fn defeats_leaf_internal_domain_confusion_second_preimage() {
        let l0 = b"left-leaf";
        let l1 = b"right-leaf";
        let tree_2 = MerkleTree::from_leaves(&[l0.as_slice(), l1.as_slice()]);
        let h0 = hash_leaf(l0);
        let h1 = hash_leaf(l1);

        // Attacker supplies 64-byte leaf = h0 || h1 trying to collide with internal node H(0x01 || h0 || h1).
        let mut forged_leaf = Vec::with_capacity(64);
        forged_leaf.extend_from_slice(&h0);
        forged_leaf.extend_from_slice(&h1);
        let tree_1_forged = MerkleTree::from_leaves(&[forged_leaf.as_slice()]);
        assert_ne!(tree_1_forged.root(), tree_2.root());
        assert_ne!(hash_leaf(&forged_leaf), hash_internal(&h0, &h1));

        let forged_proof = MerkleInclusionProof {
            leaf_index: 0,
            leaf_count: 1,
            leaf_hash: hash_internal(&h0, &h1),
            audit_path: Vec::new(),
        };
        assert_eq!(
            forged_proof.verify_leaf(&forged_leaf, &tree_2.root()),
            Err(ReceiptError::MerkleLeafHashMismatch)
        );
    }
}
