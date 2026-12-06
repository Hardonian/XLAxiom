// SPDX-License-Identifier: Apache-2.0

//! 10-vector adversarial tamper-detection suite for `xlaxiom.receipt.v1` receipts and RFC 6962 proofs.

use xlaxiom_core::{hmac_sha256, sha256, Sha256};

use crate::error::ReceiptError;
use crate::merkle::{
    hash_internal, hash_leaf, MerkleInclusionProof, MerkleTree, LEAF_DOMAIN_PREFIX,
    NODE_DOMAIN_PREFIX,
};
use crate::receipt::{deterministic_sample_receipt, CompilationReceipt, VerifyOptions};

/// Result summary for a single tamper-detection negative test vector.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TamperVectorResult {
    /// Stable 1-based vector number (`1..=10`).
    pub id: usize,
    /// Stable snake_case identifier for reporting.
    pub name: &'static str,
    /// Error returned by the verifier confirming detection.
    pub detected_error: String,
}

/// Runs the mandatory 10-vector tamper-detection negative suite.
///
/// Every vector mutates an otherwise valid sealed receipt (or RFC 6962 proof) and asserts
/// that strict parsing and cryptographic/contract verification rejects the tampered artifact.
pub fn run_10_vector_tamper_suite() -> Result<Vec<TamperVectorResult>, String> {
    let hmac_key = b"xlaxiom-phase3-receipt-hmac-key";
    let base = deterministic_sample_receipt(20_261_206, 5, Some(hmac_key));
    base.verify_with_hmac(hmac_key)
        .map_err(|e| format!("baseline receipt failed verification: {e}"))?;

    let mut results = Vec::with_capacity(10);

    // 1. Source hash bit-flip
    {
        let mut tampered = base.clone();
        tampered.source_ir_sha256[0] ^= 0x01;
        let err = tampered
            .verify_with_hmac(hmac_key)
            .expect_err("vector 1 (source hash bit-flip) must fail");
        if err != ReceiptError::SourceHashMismatch {
            return Err(format!("vector 1 unexpected error: {err}"));
        }
        results.push(TamperVectorResult {
            id: 1,
            name: "source_hash_bit_flip",
            detected_error: err.to_string(),
        });
    }

    // 2. Pass swap
    {
        let mut tampered = base.clone();
        tampered.passes.swap(1, 2);
        let err = tampered
            .verify_with_hmac(hmac_key)
            .expect_err("vector 2 (pass swap) must fail");
        if !matches!(err, ReceiptError::PassIndexMismatch { .. }) {
            return Err(format!("vector 2 unexpected error: {err}"));
        }
        results.push(TamperVectorResult {
            id: 2,
            name: "pass_swap",
            detected_error: err.to_string(),
        });
    }

    // 3. Hash-chain splice (valid PassWitness from another compilation spliced at index 2)
    {
        let donor = deterministic_sample_receipt(999_999, 5, Some(hmac_key));
        let mut tampered = base.clone();
        tampered.passes[2] = donor.passes[2].clone();
        let err = tampered
            .verify_with_hmac(hmac_key)
            .expect_err("vector 3 (hash-chain splice) must fail");
        if !matches!(
            err,
            ReceiptError::MeshCommitmentMismatch
                | ReceiptError::PassChainMismatch { .. }
                | ReceiptError::HashChainMismatch { .. }
        ) {
            return Err(format!("vector 3 unexpected error: {err}"));
        }
        results.push(TamperVectorResult {
            id: 3,
            name: "hash_chain_splice",
            detected_error: err.to_string(),
        });
    }

    // 4. RFC 6962 leaf/internal domain confusion
    {
        // (a) Compute receipt merkle_root with swapped domain tags (0x01 for leaves, 0x00 for internal)
        let confused_leaves: Vec<[u8; 32]> = base
            .passes
            .iter()
            .map(|p| {
                let mut h = Sha256::new();
                h.update(&[NODE_DOMAIN_PREFIX]);
                h.update(p.to_canonical_json().as_bytes());
                h.finalize()
            })
            .collect();
        let confused_root = confused_merkle_root_0x00_internal(&confused_leaves);
        let mut tampered = base.clone();
        tampered.merkle_root = confused_root;
        let err = tampered
            .verify_with_hmac(hmac_key)
            .expect_err("vector 4a (domain-confused merkle_root) must fail");
        if err != ReceiptError::MerkleRootMismatch {
            return Err(format!("vector 4a unexpected error: {err}"));
        }

        // (b) Second-preimage check: 64-byte leaf (h0 || h1) claiming to match internal node H(0x01 || h0 || h1)
        let l0 = base.passes[0].to_canonical_json().into_bytes();
        let l1 = base.passes[1].to_canonical_json().into_bytes();
        let h0 = hash_leaf(&l0);
        let h1 = hash_leaf(&l1);
        let two_tree = MerkleTree::from_leaves(&[l0.as_slice(), l1.as_slice()]);
        let mut forged_leaf = Vec::with_capacity(64);
        forged_leaf.extend_from_slice(&h0);
        forged_leaf.extend_from_slice(&h1);
        let forged_proof = MerkleInclusionProof {
            leaf_index: 0,
            leaf_count: 1,
            leaf_hash: hash_internal(&h0, &h1),
            audit_path: Vec::new(),
        };
        if forged_proof.verify_leaf(&forged_leaf, &two_tree.root())
            != Err(ReceiptError::MerkleLeafHashMismatch)
        {
            return Err("vector 4b second-preimage domain confusion was not rejected".to_string());
        }

        results.push(TamperVectorResult {
            id: 4,
            name: "rfc6962_leaf_internal_domain_confusion",
            detected_error: err.to_string(),
        });
    }

    // 5. Odd-leaf duplication malleability (CVE-2012-2459)
    {
        let mut dup_leaves: Vec<Vec<u8>> = base
            .passes
            .iter()
            .map(|p| p.to_canonical_json().into_bytes())
            .collect();
        let last = dup_leaves
            .last()
            .cloned()
            .ok_or_else(|| "base receipt unexpectedly empty".to_string())?;
        dup_leaves.push(last.clone()); // 5 leaves -> 6 leaves by tail duplication

        let dup_tree = MerkleTree::from_leaves(&dup_leaves);
        let mut tampered = base.clone();
        tampered.merkle_root = dup_tree.root();
        let err = tampered
            .verify_with_hmac(hmac_key)
            .expect_err("vector 5a (odd-leaf duplicated merkle_root) must fail");
        if err != ReceiptError::MerkleRootMismatch {
            return Err(format!("vector 5a unexpected error: {err}"));
        }

        let dup_proof = dup_tree
            .inclusion_proof(4)
            .map_err(|e| format!("vector 5b proof build failed: {e}"))?;
        if dup_proof.verify_leaf(&last, &base.merkle_root).is_ok() {
            return Err(
                "vector 5b duplicated inclusion proof verified against 5-leaf root".to_string(),
            );
        }

        results.push(TamperVectorResult {
            id: 5,
            name: "odd_leaf_duplication_malleability",
            detected_error: err.to_string(),
        });
    }

    // 6. ULP contract breach (even with fully re-sealed witness chain, merkle_root, receipt_sha256, and HMAC!)
    {
        let mut tampered = base.clone();
        tampered.passes[1].observed_max_ulp = tampered.precision_contract.max_ulp + 1;
        tampered.reseal_for_negative_test(Some(hmac_key));
        let err = tampered
            .verify_with_hmac(hmac_key)
            .expect_err("vector 6 (ULP contract breach) must fail");
        if !matches!(err, ReceiptError::UlpContractBreach { pass_index: 1, .. }) {
            return Err(format!("vector 6 unexpected error: {err}"));
        }
        results.push(TamperVectorResult {
            id: 6,
            name: "ulp_contract_breach",
            detected_error: err.to_string(),
        });
    }

    // 7. Mesh commitment tamper
    {
        let mut tampered = base.clone();
        tampered.mesh_commitment_sha256[0] ^= 0x80;
        let err = tampered
            .verify_with_hmac(hmac_key)
            .expect_err("vector 7a (mesh commitment tamper) must fail");
        if err != ReceiptError::MeshCommitmentMismatch {
            return Err(format!("vector 7a unexpected error: {err}"));
        }

        // Even if the attacker re-seals all passes and HMAC with a rogue mesh commitment,
        // verification against the expected mesh commitment catches it.
        let mut rogue = base.clone();
        rogue.mesh_commitment_sha256 = sha256(b"rogue-mesh");
        for pass in &mut rogue.passes {
            pass.mesh_commitment_sha256 = rogue.mesh_commitment_sha256;
        }
        rogue.reseal_for_negative_test(Some(hmac_key));
        let ext_err = rogue
            .verify_with_options(VerifyOptions {
                expected_mesh_commitment_sha256: Some(base.mesh_commitment_sha256),
                hmac_key: Some(hmac_key),
                require_hmac: true,
                ..VerifyOptions::default()
            })
            .expect_err("vector 7b (external mesh commitment mismatch) must fail");
        if ext_err != ReceiptError::MeshCommitmentMismatch {
            return Err(format!("vector 7b unexpected error: {ext_err}"));
        }

        results.push(TamperVectorResult {
            id: 7,
            name: "mesh_commitment_tamper",
            detected_error: err.to_string(),
        });
    }

    // 8. Witness truncation
    {
        let mut tampered = base.clone();
        tampered.passes.pop();
        let err = tampered
            .verify_with_hmac(hmac_key)
            .expect_err("vector 8a (witness truncation) must fail");
        if !matches!(err, ReceiptError::PassCountMismatch { .. }) {
            return Err(format!("vector 8a unexpected error: {err}"));
        }

        // Also test truncation when pass_count is updated to match truncated length.
        tampered.pass_count = tampered.passes.len() as u64;
        let err2 = tampered
            .verify_with_hmac(hmac_key)
            .expect_err("vector 8b (witness truncation with pass_count adjusted) must fail");
        if err2 != ReceiptError::TargetHashMismatch {
            return Err(format!("vector 8b unexpected error: {err2}"));
        }

        results.push(TamperVectorResult {
            id: 8,
            name: "witness_truncation",
            detected_error: err.to_string(),
        });
    }

    // 9. Forged HMAC tag
    {
        let mut tampered = base.clone();
        let mut forged = tampered
            .hmac_sha256_tag
            .ok_or_else(|| "base receipt missing HMAC tag".to_string())?;
        forged[31] ^= 0x01;
        tampered.hmac_sha256_tag = Some(forged);
        let err = tampered
            .verify_with_hmac(hmac_key)
            .expect_err("vector 9a (bit-flipped HMAC tag) must fail");
        if err != ReceiptError::HmacTagMismatch {
            return Err(format!("vector 9a unexpected error: {err}"));
        }

        let mut wrong_key_signed = base.clone();
        wrong_key_signed.hmac_sha256_tag = Some(hmac_sha256(
            b"attacker-forged-key",
            &wrong_key_signed.receipt_sha256,
        ));
        let err2 = wrong_key_signed
            .verify_with_hmac(hmac_key)
            .expect_err("vector 9b (wrong-key forged HMAC tag) must fail");
        if err2 != ReceiptError::HmacTagMismatch {
            return Err(format!("vector 9b unexpected error: {err2}"));
        }

        results.push(TamperVectorResult {
            id: 9,
            name: "forged_hmac_tag",
            detected_error: err.to_string(),
        });
    }

    // 10. Unknown/injected JSON field (both sorted canonical key and nested object injection)
    {
        let canonical = base.to_canonical_json();
        let injected = canonical.replacen('{', "{\"a_injected_field\":\"evil\",", 1);
        let err = CompilationReceipt::from_canonical_json(&injected)
            .expect_err("vector 10a (unknown/injected JSON field) must fail");
        if !matches!(err, ReceiptError::UnknownJsonField { .. }) {
            return Err(format!("vector 10a unexpected error: {err}"));
        }

        let nested_injected = canonical.replacen(
            "\"allow_fast_math\":false",
            "\"a_bypass\":true,\"allow_fast_math\":false",
            1,
        );
        let err2 = CompilationReceipt::from_canonical_json(&nested_injected)
            .expect_err("vector 10b (nested unknown/injected JSON field) must fail");
        if !matches!(
            err2,
            ReceiptError::UnknownJsonField {
                context: "PrecisionContract",
                ..
            }
        ) {
            return Err(format!("vector 10b unexpected error: {err2}"));
        }

        results.push(TamperVectorResult {
            id: 10,
            name: "unknown_injected_json_field",
            detected_error: err.to_string(),
        });
    }

    Ok(results)
}

fn confused_merkle_root_0x00_internal(nodes: &[[u8; 32]]) -> [u8; 32] {
    match nodes.len() {
        0 => sha256(b""),
        1 => nodes[0],
        n => {
            let k = crate::merkle::largest_power_of_two_lt(n);
            let left = confused_merkle_root_0x00_internal(&nodes[..k]);
            let right = confused_merkle_root_0x00_internal(&nodes[k..]);
            let mut hasher = Sha256::new();
            hasher.update(&[LEAF_DOMAIN_PREFIX]);
            hasher.update(&left);
            hasher.update(&right);
            hasher.finalize()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::run_10_vector_tamper_suite;

    #[test]
    fn all_ten_tamper_vectors_are_detected() {
        let report = run_10_vector_tamper_suite().expect("10-vector tamper suite must pass");
        assert_eq!(report.len(), 10);
        for (idx, item) in report.iter().enumerate() {
            assert_eq!(item.id, idx + 1);
            assert!(!item.detected_error.is_empty());
        }
    }
}
