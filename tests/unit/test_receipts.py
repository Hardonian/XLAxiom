# SPDX-License-Identifier: Apache-2.0
"""Cross-language verification and 10-vector tamper tests for `xlaxiom.receipt.v1` receipts."""

from __future__ import annotations

import hashlib
import hmac
import subprocess
from dataclasses import replace
from pathlib import Path

import pytest

from xlaxiom.receipts import (
    LEAF_DOMAIN_PREFIX,
    NODE_DOMAIN_PREFIX,
    ArtifactBindingManifest,
    CompilationReceipt,
    MerkleInclusionProof,
    PassRecord,
    PrecisionContract,
    ReceiptVerificationError,
    _find_openssl_executable,
    build_merkle_inclusion_proof,
    compute_genesis_commitment,
    compute_merkle_root,
    hash_empty,
    hash_internal,
    hash_leaf,
    parse_canonical_json,
    parse_json_strict,
    verify_artifact_binding_json,
    verify_receipt_json,
)

CROSS_LANG_HMAC_KEY = b"xlaxiom-cross-lang-fixture-key"

# Exact canonical JSON fixture emitted by `xlaxiom-receipt-verify --dump-canonical-fixture`.
RUST_GENERATED_RECEIPT_JSON = (
    '{"hmac_sha256_tag":"9aaea8b29736e6a6fcc88c0759d25d6a1c1bbb8a18ef5440e5d0ac342b40d7a9",'
    '"merkle_root":"fd14e91781f8657eaa9559eb7578d8616a8d724cfdede1e85eadc5c3f285c5db",'
    '"mesh_commitment_sha256":"15dc2fd49c81d9038d0abf8b39307e178b4c9a771633a2726bc6d4de0f80b465",'
    '"pass_count":5,'
    '"passes":['
    '{"input_ir_sha256":"c90243cfc774d263cb2ffcf606c85c860b1e9720f603a2194e883ddf9a271e74",'
    '"mesh_commitment_sha256":"15dc2fd49c81d9038d0abf8b39307e178b4c9a771633a2726bc6d4de0f80b465",'
    '"nan_preserved":true,"observed_max_ulp":1,'
    '"output_ir_sha256":"2fb3c252d99d813b67e8352740cda605bf62c973e2da6605514c5bafa038dc0d",'
    '"pass_index":0,"pass_name":"shardy-propagation",'
    '"prev_witness_sha256":"8fa0604a0db46d4adc2e674ed6f5ed663ea94f8317a062eb35fd5b0c7f9ccbe1",'
    '"signed_zero_preserved":true,"subnormals_preserved":true,'
    '"witness_sha256":"20081caeb7a4ec91029c13c421513d455f6c313216636a24e954e2fc8ed03ad6"},'
    '{"input_ir_sha256":"2fb3c252d99d813b67e8352740cda605bf62c973e2da6605514c5bafa038dc0d",'
    '"mesh_commitment_sha256":"15dc2fd49c81d9038d0abf8b39307e178b4c9a771633a2726bc6d4de0f80b465",'
    '"nan_preserved":true,"observed_max_ulp":2,'
    '"output_ir_sha256":"53853b7e585f57ec6566d2c06d9be1de22bb27839b7a5be7a25dbcd73edc97fe",'
    '"pass_index":1,"pass_name":"ieee754-safe-algebraic-simplify",'
    '"prev_witness_sha256":"20081caeb7a4ec91029c13c421513d455f6c313216636a24e954e2fc8ed03ad6",'
    '"signed_zero_preserved":true,"subnormals_preserved":true,'
    '"witness_sha256":"2db29f9fa4ea74fb6208c94ebc630e8bd7d369838b5a5b26554eb9416994eac1"},'
    '{"input_ir_sha256":"53853b7e585f57ec6566d2c06d9be1de22bb27839b7a5be7a25dbcd73edc97fe",'
    '"mesh_commitment_sha256":"15dc2fd49c81d9038d0abf8b39307e178b4c9a771633a2726bc6d4de0f80b465",'
    '"nan_preserved":true,"observed_max_ulp":0,'
    '"output_ir_sha256":"1a2eeac563345b4813068b9a3c983690ca2fbadf4f58588f7b09b8efbdc0c5de",'
    '"pass_index":2,"pass_name":"common-subexpression-elimination",'
    '"prev_witness_sha256":"2db29f9fa4ea74fb6208c94ebc630e8bd7d369838b5a5b26554eb9416994eac1",'
    '"signed_zero_preserved":true,"subnormals_preserved":true,'
    '"witness_sha256":"e2dae27d1ed99b2542a1a1fa20707ae38a7aa0e31eeeead19e80ae8d01acfb85"},'
    '{"input_ir_sha256":"1a2eeac563345b4813068b9a3c983690ca2fbadf4f58588f7b09b8efbdc0c5de",'
    '"mesh_commitment_sha256":"15dc2fd49c81d9038d0abf8b39307e178b4c9a771633a2726bc6d4de0f80b465",'
    '"nan_preserved":true,"observed_max_ulp":1,'
    '"output_ir_sha256":"ac3b1c781d55b42ce8829230dde342022358737254f6a8f95ac9221270ceebba",'
    '"pass_index":3,"pass_name":"dead-code-elimination",'
    '"prev_witness_sha256":"e2dae27d1ed99b2542a1a1fa20707ae38a7aa0e31eeeead19e80ae8d01acfb85",'
    '"signed_zero_preserved":true,"subnormals_preserved":true,'
    '"witness_sha256":"ef742a375ae5b03e4e547e6a5b7d930cd317ce82278ec64c3823eee77693525b"},'
    '{"input_ir_sha256":"ac3b1c781d55b42ce8829230dde342022358737254f6a8f95ac9221270ceebba",'
    '"mesh_commitment_sha256":"15dc2fd49c81d9038d0abf8b39307e178b4c9a771633a2726bc6d4de0f80b465",'
    '"nan_preserved":true,"observed_max_ulp":2,'
    '"output_ir_sha256":"1a187a7f741f359490578084723c1d04c68aae08533abaef547e7dbffb35ddff",'
    '"pass_index":4,"pass_name":"layout-assignment",'
    '"prev_witness_sha256":"ef742a375ae5b03e4e547e6a5b7d930cd317ce82278ec64c3823eee77693525b",'
    '"signed_zero_preserved":true,"subnormals_preserved":true,'
    '"witness_sha256":"f8f809656e2638c03eb89a01c55f9fdf8202cddbcb6a77032bfb3074d45bf687"}],'
    '"precision_contract":{"allow_fast_math":false,"dtype":"f32","max_ulp":2,'
    '"preserve_nan":true,"preserve_signed_zero":true,"preserve_subnormals":true},'
    '"receipt_sha256":"c2a96a4abe11c7e1f896831bcf9a383635db6a9273b173f359a9a114f9939afe",'
    '"schema_version":"xlaxiom.receipt.v1",'
    '"source_ir_sha256":"c90243cfc774d263cb2ffcf606c85c860b1e9720f603a2194e883ddf9a271e74",'
    '"target_ir_sha256":"1a187a7f741f359490578084723c1d04c68aae08533abaef547e7dbffb35ddff"}'
)

RUST_GENERATED_PROOF_2_JSON = (
    '{"audit_path":['
    '"29a8d5bc975af52a84c7450e959ba3334887751e9a50859c5faa814c874a0064",'
    '"66f2a0eaa7f0bd764ed631cc91c5bfb8e19ab2ecd1de0434bb204ff7bed45840",'
    '"4ca9d91cc02997f0d812c2547c990a05eff3a8de74647148e20721fd9e0591dd"],'
    '"leaf_count":5,'
    '"leaf_hash":"a548cb2a8d73a8f7db95b96973420231ebc5b6f3d25e426496bf7bb43214928a",'
    '"leaf_index":2}'
)


def _reseal_receipt(receipt: CompilationReceipt, hmac_key: bytes | None) -> CompilationReceipt:
    """Recompute pass chain, Merkle root, receipt digest, and HMAC without contract checks."""
    prev_hex = compute_genesis_commitment(
        receipt.source_ir_sha256,
        receipt.mesh_commitment_sha256,
        receipt.precision_contract,
    ).hex()
    sealed_passes = []
    for pass_w in receipt.passes:
        draft = replace(pass_w, prev_witness_sha256=prev_hex)
        witness_hex = draft.compute_witness_sha256_bytes().hex()
        sealed = replace(draft, witness_sha256=witness_hex)
        sealed_passes.append(sealed)
        prev_hex = witness_hex

    passes_tuple = tuple(sealed_passes)
    merkle_root = compute_merkle_root(
        [p.to_canonical_json().encode("utf-8") for p in passes_tuple]
    ).hex()
    target_ir = passes_tuple[-1].output_ir_sha256 if passes_tuple else receipt.target_ir_sha256
    unsealed = replace(
        receipt,
        pass_count=len(passes_tuple),
        passes=passes_tuple,
        target_ir_sha256=target_ir,
        merkle_root=merkle_root,
    )
    receipt_digest = unsealed.compute_receipt_sha256_bytes()
    tag_hex = (
        hmac.new(hmac_key, receipt_digest, hashlib.sha256).hexdigest()
        if hmac_key is not None
        else None
    )
    return replace(unsealed, receipt_sha256=receipt_digest.hex(), hmac_sha256_tag=tag_hex)


def _flip_hex_byte(digest_hex: str, byte_index: int = 0, mask: int = 0x01) -> str:
    raw = bytearray.fromhex(digest_hex)
    raw[byte_index] ^= mask
    return bytes(raw).hex()


def _confused_merkle_root(nodes: list[bytes]) -> bytes:
    if not nodes:
        return hash_empty()
    if len(nodes) == 1:
        return nodes[0]
    k = 1 << ((len(nodes) - 1).bit_length() - 1)
    left = _confused_merkle_root(nodes[:k])
    right = _confused_merkle_root(nodes[k:])
    return hashlib.sha256(LEAF_DOMAIN_PREFIX + left + right).digest()


def test_cross_language_rust_canonical_receipt_and_proof_roundtrip() -> None:
    receipt = verify_receipt_json(
        RUST_GENERATED_RECEIPT_JSON,
        hmac_key=CROSS_LANG_HMAC_KEY,
        require_hmac=True,
    )
    assert receipt.to_canonical_json() == RUST_GENERATED_RECEIPT_JSON

    rust_proof = MerkleInclusionProof.from_canonical_json(RUST_GENERATED_PROOF_2_JSON)
    receipt.verify_pass_inclusion(2, rust_proof)
    for idx in range(receipt.pass_count):
        py_proof = receipt.build_inclusion_proof(idx)
        receipt.verify_pass_inclusion(idx, py_proof)
        if idx == 2:
            assert py_proof.to_canonical_json() == RUST_GENERATED_PROOF_2_JSON

    # Reconstruct the exact same seed receipt purely in Python and assert byte-identical JSON.
    seed = 20_261_206
    source_ir = hashlib.sha256(b"src:" + seed.to_bytes(8, "little")).hexdigest()
    mesh_commit = hashlib.sha256(b"mesh:" + seed.to_bytes(8, "little")).hexdigest()
    records = [
        PassRecord(
            pass_name=p.pass_name,
            output_ir_sha256=p.output_ir_sha256,
            observed_max_ulp=p.observed_max_ulp,
            signed_zero_preserved=p.signed_zero_preserved,
            nan_preserved=p.nan_preserved,
            subnormals_preserved=p.subnormals_preserved,
        )
        for p in receipt.passes
    ]
    rebuilt = CompilationReceipt.build(
        source_ir_sha256=source_ir,
        mesh_commitment_sha256=mesh_commit,
        precision_contract=receipt.precision_contract,
        pass_records=records,
        hmac_key=CROSS_LANG_HMAC_KEY,
    )
    assert rebuilt.to_canonical_json() == RUST_GENERATED_RECEIPT_JSON


def test_rfc6962_merkle_tree_and_inclusion_proofs() -> None:
    assert hash_empty().hex() == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    assert compute_merkle_root([]) == hash_empty()

    for count in range(1, 18):
        leaves = [f"leaf-{idx:02d}".encode() for idx in range(count)]
        root = compute_merkle_root(leaves)
        for idx, leaf in enumerate(leaves):
            proof = build_merkle_inclusion_proof(leaves, idx)
            proof.verify_leaf(leaf, root)
            with pytest.raises(ReceiptVerificationError) as exc:
                proof.verify_leaf(b"tampered-leaf", root)
            assert exc.value.code == "merkle_leaf_hash_mismatch"


def test_strict_canonical_json_parser_rejects_malformed_inputs() -> None:
    with pytest.raises(ReceiptVerificationError) as dup:
        parse_canonical_json('{"a":1,"a":2}')
    assert dup.value.code == "duplicate_json_key"

    with pytest.raises(ReceiptVerificationError) as unsorted:
        parse_canonical_json('{"b":1,"a":2}')
    assert unsorted.value.code == "unsorted_json_keys"

    for bad_escape in ('{"a":"x\\/y"}', '{"a":"\\u0041"}', '{"a":"\\u000a"}', '{"a":"\\u000B"}'):
        with pytest.raises(ReceiptVerificationError) as esc:
            parse_canonical_json(bad_escape)
        assert esc.value.code == "non_canonical_escape"

    assert parse_canonical_json('{"a":"\\u000b"}') == {"a": "\x0b"}

    with pytest.raises(ReceiptVerificationError) as trailing:
        parse_canonical_json('{"a":1} ')
    assert trailing.value.code == "trailing_json_bytes"

    with pytest.raises(ReceiptVerificationError) as ws:
        parse_canonical_json('{"a": 1}')
    assert ws.value.code == "non_canonical_whitespace"

    assert parse_json_strict('{"b": 1, "a": 2}') == {"b": 1, "a": 2}

    for bad_num in ('{"a":1.5}', '{"a":-1}', '{"a":01}'):
        with pytest.raises(ReceiptVerificationError) as num_err:
            parse_canonical_json(bad_num)
        assert num_err.value.code == "invalid_json_integer"

    # Python bool is a subclass of int; verify boolean values are rejected for u64 fields.
    bad_bool_json = RUST_GENERATED_RECEIPT_JSON.replace('"pass_count":5', '"pass_count":true', 1)
    with pytest.raises(ReceiptVerificationError) as bool_err:
        verify_receipt_json(bad_bool_json)
    assert bool_err.value.code == "json_type_mismatch"

    deep = "[" * 70 + "]" * 70
    with pytest.raises(ReceiptVerificationError) as depth_err:
        parse_canonical_json(deep)
    assert depth_err.value.code == "json_depth_exceeded"


def test_ten_vector_tamper_suite_in_python() -> None:
    base = verify_receipt_json(
        RUST_GENERATED_RECEIPT_JSON,
        hmac_key=CROSS_LANG_HMAC_KEY,
        require_hmac=True,
    )

    # 1. Source hash bit-flip
    t1 = replace(base, source_ir_sha256=_flip_hex_byte(base.source_ir_sha256))
    with pytest.raises(ReceiptVerificationError) as e1:
        t1.verify(hmac_key=CROSS_LANG_HMAC_KEY, require_hmac=True)
    assert e1.value.code == "source_hash_mismatch"

    # 2. Pass swap
    swapped_passes = list(base.passes)
    swapped_passes[1], swapped_passes[2] = swapped_passes[2], swapped_passes[1]
    t2 = replace(base, passes=tuple(swapped_passes))
    with pytest.raises(ReceiptVerificationError) as e2:
        t2.verify(hmac_key=CROSS_LANG_HMAC_KEY, require_hmac=True)
    assert e2.value.code == "pass_index_mismatch"

    # 3. Hash-chain splice (valid PassWitness from an independent compilation spliced at index 2)
    donor_src = hashlib.sha256(b"donor-src").hexdigest()
    donor_mesh = hashlib.sha256(b"donor-mesh").hexdigest()
    donor = CompilationReceipt.build(
        source_ir_sha256=donor_src,
        mesh_commitment_sha256=donor_mesh,
        precision_contract=base.precision_contract,
        pass_records=[
            PassRecord(
                pass_name=f"donor-pass-{i}",
                output_ir_sha256=hashlib.sha256(f"donor-{i}".encode()).hexdigest(),
                observed_max_ulp=0,
                signed_zero_preserved=True,
                nan_preserved=True,
                subnormals_preserved=True,
            )
            for i in range(5)
        ],
        hmac_key=CROSS_LANG_HMAC_KEY,
    )
    spliced = list(base.passes)
    spliced[2] = donor.passes[2]
    t3 = replace(base, passes=tuple(spliced))
    with pytest.raises(ReceiptVerificationError) as e3:
        t3.verify(hmac_key=CROSS_LANG_HMAC_KEY, require_hmac=True)
    assert e3.value.code in {
        "mesh_commitment_mismatch",
        "pass_chain_mismatch",
        "hash_chain_mismatch",
    }

    # 4. RFC 6962 leaf/internal domain confusion
    confused_leaves = [
        hashlib.sha256(NODE_DOMAIN_PREFIX + p.to_canonical_json().encode("utf-8")).digest()
        for p in base.passes
    ]
    t4 = replace(base, merkle_root=_confused_merkle_root(confused_leaves).hex())
    with pytest.raises(ReceiptVerificationError) as e4:
        t4.verify(hmac_key=CROSS_LANG_HMAC_KEY, require_hmac=True)
    assert e4.value.code == "merkle_root_mismatch"

    l0 = base.passes[0].to_canonical_json().encode("utf-8")
    l1 = base.passes[1].to_canonical_json().encode("utf-8")
    h0 = hash_leaf(l0)
    h1 = hash_leaf(l1)
    forged_64_proof = MerkleInclusionProof(
        leaf_index=0,
        leaf_count=1,
        leaf_hash=hash_internal(h0, h1).hex(),
        audit_path=(),
    )
    with pytest.raises(ReceiptVerificationError) as e4b:
        forged_64_proof.verify_leaf(h0 + h1, compute_merkle_root([l0, l1]))
    assert e4b.value.code == "merkle_leaf_hash_mismatch"

    # 5. Odd-leaf duplication malleability (CVE-2012-2459)
    leaf_bytes = [p.to_canonical_json().encode("utf-8") for p in base.passes]
    dup_leaves = leaf_bytes + [leaf_bytes[-1]]
    t5 = replace(base, merkle_root=compute_merkle_root(dup_leaves).hex())
    with pytest.raises(ReceiptVerificationError) as e5:
        t5.verify(hmac_key=CROSS_LANG_HMAC_KEY, require_hmac=True)
    assert e5.value.code == "merkle_root_mismatch"

    dup_proof = build_merkle_inclusion_proof(dup_leaves, 4)
    with pytest.raises(ReceiptVerificationError):
        dup_proof.verify_leaf(leaf_bytes[-1], base.merkle_root)

    # 6. ULP contract breach (even when chain, Merkle root, receipt SHA-256, and HMAC re-sealed)
    ulp_passes = list(base.passes)
    ulp_passes[1] = replace(ulp_passes[1], observed_max_ulp=base.precision_contract.max_ulp + 1)
    t6 = _reseal_receipt(replace(base, passes=tuple(ulp_passes)), CROSS_LANG_HMAC_KEY)
    with pytest.raises(ReceiptVerificationError) as e6:
        t6.verify(hmac_key=CROSS_LANG_HMAC_KEY, require_hmac=True)
    assert e6.value.code == "ulp_contract_breach"

    # 7. Mesh commitment tamper
    t7 = replace(base, mesh_commitment_sha256=_flip_hex_byte(base.mesh_commitment_sha256))
    with pytest.raises(ReceiptVerificationError) as e7:
        t7.verify(hmac_key=CROSS_LANG_HMAC_KEY, require_hmac=True)
    assert e7.value.code == "mesh_commitment_mismatch"

    rogue_mesh = hashlib.sha256(b"rogue-mesh").hexdigest()
    rogue_passes = tuple(replace(p, mesh_commitment_sha256=rogue_mesh) for p in base.passes)
    t7_ext = _reseal_receipt(
        replace(base, mesh_commitment_sha256=rogue_mesh, passes=rogue_passes),
        CROSS_LANG_HMAC_KEY,
    )
    with pytest.raises(ReceiptVerificationError) as e7b:
        t7_ext.verify(
            expected_mesh_commitment_sha256=base.mesh_commitment_sha256,
            hmac_key=CROSS_LANG_HMAC_KEY,
            require_hmac=True,
        )
    assert e7b.value.code == "mesh_commitment_mismatch"

    # 8. Witness truncation
    t8 = replace(base, passes=base.passes[:-1])
    with pytest.raises(ReceiptVerificationError) as e8:
        t8.verify(hmac_key=CROSS_LANG_HMAC_KEY, require_hmac=True)
    assert e8.value.code == "pass_count_mismatch"

    t8_adj = replace(t8, pass_count=len(t8.passes))
    with pytest.raises(ReceiptVerificationError) as e8b:
        t8_adj.verify(hmac_key=CROSS_LANG_HMAC_KEY, require_hmac=True)
    assert e8b.value.code == "target_hash_mismatch"

    # 9. Forged HMAC tag
    assert base.hmac_sha256_tag is not None
    t9 = replace(base, hmac_sha256_tag=_flip_hex_byte(base.hmac_sha256_tag, byte_index=31))
    with pytest.raises(ReceiptVerificationError) as e9:
        t9.verify(hmac_key=CROSS_LANG_HMAC_KEY, require_hmac=True)
    assert e9.value.code == "hmac_tag_mismatch"

    wrong_key_tag = hmac.new(
        b"wrong-hmac-key",
        bytes.fromhex(base.receipt_sha256),
        hashlib.sha256,
    ).hexdigest()
    t9b = replace(base, hmac_sha256_tag=wrong_key_tag)
    with pytest.raises(ReceiptVerificationError) as e9b:
        t9b.verify(hmac_key=CROSS_LANG_HMAC_KEY, require_hmac=True)
    assert e9b.value.code == "hmac_tag_mismatch"

    # 10. Unknown/injected JSON field
    injected_top = RUST_GENERATED_RECEIPT_JSON.replace("{", '{"a_injected_field":"evil",', 1)
    with pytest.raises(ReceiptVerificationError) as e10:
        verify_receipt_json(injected_top, hmac_key=CROSS_LANG_HMAC_KEY, require_hmac=True)
    assert e10.value.code == "unknown_json_field"

    injected_nested = RUST_GENERATED_RECEIPT_JSON.replace(
        '"allow_fast_math":false',
        '"a_bypass":true,"allow_fast_math":false',
        1,
    )
    with pytest.raises(ReceiptVerificationError) as e10b:
        verify_receipt_json(injected_nested, hmac_key=CROSS_LANG_HMAC_KEY, require_hmac=True)
    assert e10b.value.code == "unknown_json_field"


def test_precision_contract_boolean_policy_flags_enforced() -> None:
    base = verify_receipt_json(RUST_GENERATED_RECEIPT_JSON)
    for field_name in ("signed_zero_preserved", "nan_preserved", "subnormals_preserved"):
        mutated_passes = list(base.passes)
        mutated_passes[0] = replace(mutated_passes[0], **{field_name: False})
        sealed = _reseal_receipt(replace(base, passes=tuple(mutated_passes)), None)
        with pytest.raises(ReceiptVerificationError) as exc:
            sealed.verify()
        assert exc.value.code == "precision_policy_violation"

    bad_contract = PrecisionContract(
        dtype="f32",
        max_ulp=1,
        preserve_signed_zero=True,
        preserve_nan=True,
        preserve_subnormals=True,
        allow_fast_math=True,
    )
    with pytest.raises(ReceiptVerificationError) as exc2:
        bad_contract.validate()
    assert exc2.value.code == "invalid_precision_contract"


def test_artifact_binding_manifest_cross_language_parity_and_tamper_detection(
    tmp_path: Path,
) -> None:
    receipt = verify_receipt_json(
        RUST_GENERATED_RECEIPT_JSON,
        hmac_key=CROSS_LANG_HMAC_KEY,
        require_hmac=True,
    )
    artifact_file = tmp_path / "xlaxiom-compile"
    artifact_file.write_bytes(b"compiled-xlaxiom-binary-or-ir-payload")
    artifact_sha = hashlib.sha256(artifact_file.read_bytes()).hexdigest()
    toolchain = "rustc 1.100.1 (20ddd0171 2026-11-25)"
    commit = "99c9ef0123456789abcdef0123456789abcdef01"
    params = {"target": "x86_64-unknown-linux-gnu", "profile": "release"}

    manifest = ArtifactBindingManifest.build(
        artifact_name="xlaxiom-compile",
        artifact_sha256=artifact_sha,
        receipt=receipt,
        toolchain_version=toolchain,
        git_commit_sha=commit,
        parameters=params,
        hmac_key=CROSS_LANG_HMAC_KEY,
    )
    expected_canonical = (
        '{"artifact_name":"xlaxiom-compile",'
        '"artifact_sha256":"dfd1945a923634c86305e9e18a3e28cdea90b1181807a2661185f085f3132f60",'
        '"binding_sha256":"47f4801cd59831fe3cf473a1f48528a387fad6cde1da1ed9117008526e641426",'
        '"ed25519_public_key_hex":null,"ed25519_signature_hex":null,'
        '"git_commit_sha":"99c9ef0123456789abcdef0123456789abcdef01",'
        '"hmac_sha256_tag":"31b7cdb889110830498969eae4cd0ca3ffd4e9d8229757e047e841c601315140",'
        '"merkle_root":"fd14e91781f8657eaa9559eb7578d8616a8d724cfdede1e85eadc5c3f285c5db",'
        '"parameters":{"profile":"release","target":"x86_64-unknown-linux-gnu"},'
        '"receipt_sha256":"c2a96a4abe11c7e1f896831bcf9a383635db6a9273b173f359a9a114f9939afe",'
        '"schema_version":"xlaxiom.artifact-binding.v1",'
        '"toolchain_version":"rustc 1.100.1 (20ddd0171 2026-11-25)"}'
    )
    assert manifest.to_canonical_json() == expected_canonical

    verified = verify_artifact_binding_json(
        expected_canonical,
        expected_artifact_path=artifact_file,
        expected_receipt=receipt,
        expected_toolchain_version=toolchain,
        expected_git_commit_sha=commit,
        expected_parameters=params,
        hmac_key=CROSS_LANG_HMAC_KEY,
        require_hmac=True,
    )
    assert verified == manifest

    # Fail closed on mutated built artifact bytes.
    artifact_file.write_bytes(b"tampered-binary-bytes")
    with pytest.raises(ReceiptVerificationError) as err_art:
        verified.verify(expected_artifact_path=artifact_file)
    assert err_art.value.code == "artifact_hash_mismatch"

    # Fail closed on toolchain, git SHA, parameter, HMAC, and unknown-field tampering.
    with pytest.raises(ReceiptVerificationError) as err_tc:
        replace(verified, toolchain_version="rustc 1.80.0").verify()
    assert err_tc.value.code == "binding_digest_mismatch"

    with pytest.raises(ReceiptVerificationError) as err_git:
        verified.verify(expected_git_commit_sha="0" * 40)
    assert err_git.value.code == "git_commit_sha_mismatch"

    with pytest.raises(ReceiptVerificationError) as err_param:
        verified.verify(
            expected_parameters={"profile": "debug", "target": "x86_64-unknown-linux-gnu"}
        )
    assert err_param.value.code == "binding_parameters_mismatch"

    with pytest.raises(ReceiptVerificationError) as err_hmac:
        verified.verify(hmac_key=b"wrong-key", require_hmac=True)
    assert err_hmac.value.code == "hmac_tag_mismatch"

    injected = expected_canonical.replace("{", '{"a_injected":"evil",', 1)
    with pytest.raises(ReceiptVerificationError) as err_inj:
        verify_artifact_binding_json(injected)
    assert err_inj.value.code == "unknown_json_field"


def test_artifact_binding_manifest_ed25519_sign_verify_and_reject_tamper(tmp_path: Path) -> None:
    openssl = _find_openssl_executable()
    if openssl is None:
        pytest.skip("OpenSSL not available for Ed25519 roundtrip test")

    key_pem = tmp_path / "ed25519_priv.pem"
    gen = subprocess.run(
        [openssl, "genpkey", "-algorithm", "ED25519", "-out", str(key_pem)],
        capture_output=True,
        check=False,
    )
    if gen.returncode != 0:
        pytest.skip("OpenSSL build does not support ED25519 key generation")

    receipt = verify_receipt_json(RUST_GENERATED_RECEIPT_JSON)
    manifest = ArtifactBindingManifest.build(
        artifact_name="xlaxiom-compile",
        artifact_sha256=hashlib.sha256(b"artifact-bytes").hexdigest(),
        receipt=receipt,
        toolchain_version="rustc 1.100.1 (20ddd0171 2026-11-25)",
        git_commit_sha="99c9ef0123456789abcdef0123456789abcdef01",
        parameters={"profile": "release"},
    )
    signed = manifest.sign_ed25519(key_pem)
    assert signed.ed25519_public_key_hex is not None
    assert signed.ed25519_signature_hex is not None
    assert len(signed.ed25519_public_key_hex) == 64
    assert len(signed.ed25519_signature_hex) == 128

    canonical = signed.to_canonical_json()
    verify_artifact_binding_json(
        canonical,
        expected_receipt=receipt,
        expected_ed25519_public_key_hex=signed.ed25519_public_key_hex,
        require_ed25519=True,
    )

    # Bit-flip in Ed25519 signature must fail closed.
    bad_sig = _flip_hex_byte(signed.ed25519_signature_hex, byte_index=0)
    tampered = replace(signed, ed25519_signature_hex=bad_sig)
    with pytest.raises(ReceiptVerificationError) as err_sig:
        tampered.verify(require_ed25519=True)
    assert err_sig.value.code == "ed25519_signature_mismatch"
