# SPDX-License-Identifier: Apache-2.0
"""Cross-language strict verifier for deterministic `xlaxiom.receipt.v1` receipts."""

from __future__ import annotations

import hashlib
import hmac
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TypeAlias

RECEIPT_SCHEMA_VERSION = "xlaxiom.receipt.v1"
LEAF_DOMAIN_PREFIX = b"\x00"
NODE_DOMAIN_PREFIX = b"\x01"
GENESIS_DOMAIN = b"xlaxiom.receipt.v1.genesis\x00"
PASS_WITNESS_DOMAIN = b"xlaxiom.pass_witness.v1\x00"
RECEIPT_DOMAIN = b"xlaxiom.receipt.v1\x00"
VALID_DTYPES: frozenset[str] = frozenset({"f16", "bf16", "f32", "f64", "i32", "i64", "i1"})
MAX_JSON_DEPTH = 64
_STRING_BOUNDARY = re.compile(r'["\\\x00-\x1f]')
U64_MAX = (1 << 64) - 1

JsonScalar: TypeAlias = None | bool | int | str
JsonValue: TypeAlias = JsonScalar | list["JsonValue"] | dict[str, "JsonValue"]


class ReceiptVerificationError(ValueError):
    """Raised when canonical JSON parsing, RFC 6962 Merkle proofs, or receipt checks fail."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


def _ct_eq_bytes(a: bytes, b: bytes) -> bool:
    return len(a) == len(b) and hmac.compare_digest(a, b)


def _decode_lower_hex32(raw: str, field: str) -> bytes:
    if len(raw) != 64:
        raise ReceiptVerificationError(
            "invalid_hex_length",
            f"{field}: expected 64 lowercase hex characters, got {len(raw)}",
        )
    for idx, ch in enumerate(raw):
        if not ("0" <= ch <= "9" or "a" <= ch <= "f"):
            raise ReceiptVerificationError(
                "invalid_hex_digit",
                f"{field}: invalid lowercase hex character {ch!r} at index {idx}",
            )
    return bytes.fromhex(raw)


def _ensure_u64(value: object, field: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0 or value > U64_MAX:
        raise ReceiptVerificationError(
            "json_type_mismatch",
            f"{field}: expected unsigned 64-bit integer",
        )
    return value


def _ensure_bool(value: object, field: str) -> bool:
    if not isinstance(value, bool):
        raise ReceiptVerificationError("json_type_mismatch", f"{field}: expected boolean")
    return value


def _ensure_str(value: object, field: str) -> str:
    if not isinstance(value, str):
        raise ReceiptVerificationError("json_type_mismatch", f"{field}: expected string")
    return value


def _ensure_hash32_hex(value: object, field: str) -> str:
    text = _ensure_str(value, field)
    _decode_lower_hex32(text, field)
    return text


def _ensure_dict(value: object, context: str) -> dict[str, JsonValue]:
    if not isinstance(value, dict):
        raise ReceiptVerificationError("json_type_mismatch", f"{context}: expected JSON object")
    return value


def _pop_required(mapping: dict[str, JsonValue], context: str, key: str) -> JsonValue:
    if key not in mapping:
        raise ReceiptVerificationError(
            "missing_json_field",
            f"missing required JSON field {key!r} in {context}",
        )
    return mapping.pop(key)


def _finish_object(mapping: dict[str, JsonValue], context: str) -> None:
    if mapping:
        unknown_key = next(iter(mapping))
        raise ReceiptVerificationError(
            "unknown_json_field",
            f"unknown JSON field {unknown_key!r} in {context}",
        )


class _StrictJsonParser:
    def __init__(self, text: str, *, strict_canonical: bool) -> None:
        self.text = text
        self.length = len(text)
        self.pos = 0
        self.strict_canonical = strict_canonical

    def parse(self) -> JsonValue:
        value = self._parse_value(0)
        if not self.strict_canonical:
            self._skip_whitespace()
        if self.pos != self.length:
            raise ReceiptVerificationError(
                "trailing_json_bytes",
                f"trailing bytes in JSON input at offset {self.pos}",
            )
        return value

    def _skip_whitespace(self) -> None:
        while self.pos < self.length and self.text[self.pos] in (" ", "\n", "\r", "\t"):
            self.pos += 1

    def _consume_ws_or_reject(self) -> None:
        if self.strict_canonical:
            if self.pos < self.length and self.text[self.pos] in (" ", "\n", "\r", "\t"):
                raise ReceiptVerificationError(
                    "non_canonical_whitespace",
                    f"non-canonical JSON whitespace at offset {self.pos}",
                )
        else:
            self._skip_whitespace()

    def _parse_value(self, depth: int) -> JsonValue:
        if depth >= MAX_JSON_DEPTH:
            raise ReceiptVerificationError(
                "json_depth_exceeded",
                f"JSON nesting exceeded maximum depth {MAX_JSON_DEPTH}",
            )
        self._consume_ws_or_reject()
        if self.pos >= self.length:
            raise ReceiptVerificationError(
                "invalid_json_syntax",
                f"unexpected end of JSON at offset {self.pos}",
            )
        ch = self.text[self.pos]
        if ch == "n":
            self._expect_literal("null")
            return None
        if ch == "t":
            self._expect_literal("true")
            return True
        if ch == "f":
            self._expect_literal("false")
            return False
        if ch == '"':
            return self._parse_string()
        if ch == "[":
            return self._parse_array(depth + 1)
        if ch == "{":
            return self._parse_object(depth + 1)
        if ch == "-" or ("0" <= ch <= "9"):
            return self._parse_u64()
        raise ReceiptVerificationError(
            "invalid_json_syntax",
            f"unexpected token {ch!r} at offset {self.pos}",
        )

    def _expect_literal(self, literal: str) -> None:
        if self.text.startswith(literal, self.pos):
            self.pos += len(literal)
            return
        raise ReceiptVerificationError(
            "invalid_json_syntax",
            f"invalid JSON literal at offset {self.pos}",
        )

    def _parse_u64(self) -> int:
        start = self.pos
        if self.text[start] == "-":
            raise ReceiptVerificationError(
                "invalid_json_integer",
                f"negative integers are forbidden at offset {start}",
            )
        if self.text[start] == "0":
            self.pos += 1
            if self.pos < self.length:
                nxt = self.text[self.pos]
                if "0" <= nxt <= "9":
                    raise ReceiptVerificationError(
                        "invalid_json_integer",
                        f"leading zeros are forbidden at offset {start}",
                    )
                if nxt in (".", "e", "E"):
                    raise ReceiptVerificationError(
                        "invalid_json_integer",
                        f"floating-point literals are forbidden at offset {self.pos}",
                    )
            return 0

        acc = 0
        while self.pos < self.length:
            ch = self.text[self.pos]
            if "0" <= ch <= "9":
                acc = acc * 10 + (ord(ch) - ord("0"))
                if acc > U64_MAX:
                    raise ReceiptVerificationError(
                        "invalid_json_integer",
                        f"integer overflows u64 at offset {start}",
                    )
                self.pos += 1
            elif ch in (".", "e", "E"):
                raise ReceiptVerificationError(
                    "invalid_json_integer",
                    f"floating-point literals are forbidden at offset {self.pos}",
                )
            else:
                break
        if self.pos == start:
            raise ReceiptVerificationError(
                "invalid_json_integer",
                f"expected unsigned integer at offset {start}",
            )
        return acc

    def _parse_string(self) -> str:
        start = self.pos
        if self.pos >= self.length or self.text[self.pos] != '"':
            raise ReceiptVerificationError(
                "invalid_json_syntax",
                f"expected '\"' at offset {start}",
            )
        self.pos += 1
        chars: list[str] = []
        while self.pos < self.length:
            # Scan ordinary text in bulk. Escapes and controls still use the strict checks below.
            boundary = _STRING_BOUNDARY.search(self.text, self.pos)
            if boundary is None:
                break
            chars.append(self.text[self.pos : boundary.start()])
            self.pos = boundary.start()
            ch = self.text[self.pos]
            if ch == '"':
                self.pos += 1
                return "".join(chars)
            if ch == "\\":
                esc_offset = self.pos
                self.pos += 1
                if self.pos >= self.length:
                    raise ReceiptVerificationError(
                        "invalid_json_escape",
                        f"unterminated JSON escape at offset {esc_offset}",
                    )
                esc = self.text[self.pos]
                short_map = {
                    '"': '"',
                    "\\": "\\",
                    "b": "\x08",
                    "f": "\x0c",
                    "n": "\n",
                    "r": "\r",
                    "t": "\t",
                }
                if esc in short_map:
                    chars.append(short_map[esc])
                    self.pos += 1
                    continue
                if esc == "/":
                    raise ReceiptVerificationError(
                        "non_canonical_escape",
                        f"non-canonical escape '\\/' at offset {esc_offset}",
                    )
                if esc == "u":
                    self.pos += 1
                    if self.pos + 4 > self.length:
                        raise ReceiptVerificationError(
                            "invalid_json_escape",
                            f"truncated \\uXXXX escape at offset {esc_offset}",
                        )
                    hex_quad = self.text[self.pos : self.pos + 4]
                    for h in hex_quad:
                        if "A" <= h <= "F":
                            raise ReceiptVerificationError(
                                "non_canonical_escape",
                                f"uppercase hex in \\uXXXX escape at offset {esc_offset}",
                            )
                        if not ("0" <= h <= "9" or "a" <= h <= "f"):
                            raise ReceiptVerificationError(
                                "invalid_json_escape",
                                f"invalid hex digit in \\uXXXX escape at offset {esc_offset}",
                            )
                    code = int(hex_quad, 16)
                    if code >= 0x20 or code in (0x08, 0x09, 0x0A, 0x0C, 0x0D):
                        raise ReceiptVerificationError(
                            "non_canonical_escape",
                            f"non-canonical \\u{hex_quad} escape at offset {esc_offset}",
                        )
                    chars.append(chr(code))
                    self.pos += 4
                    continue
                raise ReceiptVerificationError(
                    "invalid_json_escape",
                    f"invalid JSON escape '\\{esc}' at offset {esc_offset}",
                )

            raise ReceiptVerificationError(
                "unescaped_control_char",
                f"unescaped control character 0x{ord(ch):02x} at offset {self.pos}",
            )

        raise ReceiptVerificationError(
            "invalid_json_syntax",
            f"unterminated string starting at offset {start}",
        )

    def _parse_array(self, depth: int) -> list[JsonValue]:
        self.pos += 1  # '['
        self._consume_ws_or_reject()
        items: list[JsonValue] = []
        if self.pos < self.length and self.text[self.pos] == "]":
            self.pos += 1
            return items

        while True:
            items.append(self._parse_value(depth))
            self._consume_ws_or_reject()
            if self.pos >= self.length:
                raise ReceiptVerificationError("invalid_json_syntax", "unterminated JSON array")
            sep = self.text[self.pos]
            if sep == ",":
                self.pos += 1
                self._consume_ws_or_reject()
            elif sep == "]":
                self.pos += 1
                return items
            else:
                raise ReceiptVerificationError(
                    "invalid_json_syntax",
                    f"expected ',' or ']' at offset {self.pos}",
                )

    def _parse_object(self, depth: int) -> dict[str, JsonValue]:
        self.pos += 1  # '{'
        self._consume_ws_or_reject()
        obj: dict[str, JsonValue] = {}
        if self.pos < self.length and self.text[self.pos] == "}":
            self.pos += 1
            return obj

        prev_key: str | None = None
        while True:
            self._consume_ws_or_reject()
            if self.pos >= self.length or self.text[self.pos] != '"':
                raise ReceiptVerificationError(
                    "invalid_json_syntax",
                    f"expected object key at offset {self.pos}",
                )
            key = self._parse_string()
            if key in obj:
                raise ReceiptVerificationError(
                    "duplicate_json_key",
                    f"duplicate JSON key {key!r}",
                )
            if self.strict_canonical and prev_key is not None and key < prev_key:
                raise ReceiptVerificationError(
                    "unsorted_json_keys",
                    f"unsorted canonical JSON keys: {prev_key!r} precedes {key!r}",
                )
            prev_key = key

            self._consume_ws_or_reject()
            if self.pos >= self.length or self.text[self.pos] != ":":
                raise ReceiptVerificationError(
                    "invalid_json_syntax",
                    f"expected ':' after key at offset {self.pos}",
                )
            self.pos += 1
            obj[key] = self._parse_value(depth)
            self._consume_ws_or_reject()
            if self.pos >= self.length:
                raise ReceiptVerificationError("invalid_json_syntax", "unterminated JSON object")
            sep = self.text[self.pos]
            if sep == ",":
                self.pos += 1
            elif sep == "}":
                self.pos += 1
                return obj
            else:
                raise ReceiptVerificationError(
                    "invalid_json_syntax",
                    f"expected ',' or '}}' at offset {self.pos}",
                )


def _decode_utf8_text(raw: str | bytes) -> str:
    if isinstance(raw, bytes):
        try:
            return raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ReceiptVerificationError("invalid_utf8", f"invalid UTF-8 JSON: {exc}") from exc
    return raw


def parse_canonical_json(raw: str | bytes) -> JsonValue:
    """Parse strict compact sorted-key canonical JSON, rejecting duplicates and bad escapes."""
    return _StrictJsonParser(_decode_utf8_text(raw), strict_canonical=True).parse()


def parse_json_strict(raw: str | bytes) -> JsonValue:
    """Parse strict JSON allowing whitespace/key reordering but rejecting bad escapes."""
    return _StrictJsonParser(_decode_utf8_text(raw), strict_canonical=False).parse()


def _write_canonical_string(text: str) -> str:
    out: list[str] = ['"']
    escape_map = {
        '"': '\\"',
        "\\": "\\\\",
        "\x08": "\\b",
        "\x0c": "\\f",
        "\n": "\\n",
        "\r": "\\r",
        "\t": "\\t",
    }
    for ch in text:
        if ch in escape_map:
            out.append(escape_map[ch])
        elif ord(ch) < 0x20:
            out.append(f"\\u00{ord(ch):02x}")
        else:
            out.append(ch)
    out.append('"')
    return "".join(out)


def to_canonical_json(value: JsonValue) -> str:
    """Serialize a validated `JsonValue` into compact sorted-key canonical JSON."""
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        if value < 0 or value > U64_MAX:
            raise ReceiptVerificationError(
                "invalid_json_integer",
                "canonical JSON integers must fit in unsigned 64-bit range",
            )
        return str(value)
    if isinstance(value, str):
        return _write_canonical_string(value)
    if isinstance(value, list):
        return "[" + ",".join(to_canonical_json(item) for item in value) + "]"
    if isinstance(value, dict):
        items = sorted(value.items(), key=lambda kv: kv[0])
        parts = [f"{_write_canonical_string(k)}:{to_canonical_json(v)}" for k, v in items]
        return "{" + ",".join(parts) + "}"
    raise ReceiptVerificationError("json_type_mismatch", "unsupported JSON value type")


def hash_empty() -> bytes:
    """Return RFC 6962 empty Merkle root `SHA256(b"")`."""
    return hashlib.sha256(b"").digest()


def hash_leaf(leaf: bytes) -> bytes:
    """Return RFC 6962 domain-separated leaf hash `SHA256(0x00 || leaf)`."""
    return hashlib.sha256(LEAF_DOMAIN_PREFIX + leaf).digest()


def hash_internal(left: bytes, right: bytes) -> bytes:
    """Return RFC 6962 domain-separated interior node hash `SHA256(0x01 || left || right)`."""
    return hashlib.sha256(NODE_DOMAIN_PREFIX + left + right).digest()


def largest_power_of_two_lt(n: int) -> int:
    """Return the largest power of two strictly less than `n` (`k < n <= 2*k`) for `n >= 2`."""
    if n < 2:
        raise ValueError("largest_power_of_two_lt requires n >= 2")
    return 1 << ((n - 1).bit_length() - 1)


def merkle_root_from_leaf_hashes(leaf_hashes: Sequence[bytes]) -> bytes:
    """Compute RFC 6962 Merkle root from `0x00 || leaf` digests without odd duplication."""
    count = len(leaf_hashes)
    if count == 0:
        return hash_empty()
    if count == 1:
        return leaf_hashes[0]
    k = largest_power_of_two_lt(count)
    left = merkle_root_from_leaf_hashes(leaf_hashes[:k])
    right = merkle_root_from_leaf_hashes(leaf_hashes[k:])
    return hash_internal(left, right)


def compute_merkle_root(leaves: Sequence[bytes]) -> bytes:
    """Compute RFC 6962 Merkle root directly from raw leaf byte payloads."""
    if not leaves:
        return hash_empty()
    return merkle_root_from_leaf_hashes([hash_leaf(leaf) for leaf in leaves])


@dataclass(frozen=True)
class MerkleInclusionProof:
    """Non-malleable RFC 6962 inclusion proof for one leaf in a tree of `leaf_count` leaves."""

    leaf_index: int
    leaf_count: int
    leaf_hash: str
    audit_path: tuple[str, ...]

    def to_json_value(self) -> dict[str, JsonValue]:
        return {
            "audit_path": list(self.audit_path),
            "leaf_count": self.leaf_count,
            "leaf_hash": self.leaf_hash,
            "leaf_index": self.leaf_index,
        }

    def to_canonical_json(self) -> str:
        return to_canonical_json(self.to_json_value())

    @classmethod
    def from_json_value(cls, value: JsonValue) -> MerkleInclusionProof:
        ctx = "MerkleInclusionProof"
        mapping = dict(_ensure_dict(value, ctx))
        raw_path = _pop_required(mapping, ctx, "audit_path")
        if not isinstance(raw_path, list):
            raise ReceiptVerificationError(
                "json_type_mismatch",
                "proof.audit_path: expected array",
            )
        audit_path = tuple(
            _ensure_hash32_hex(item, f"proof.audit_path[{idx}]")
            for idx, item in enumerate(raw_path)
        )
        leaf_count = _ensure_u64(_pop_required(mapping, ctx, "leaf_count"), "proof.leaf_count")
        leaf_hash = _ensure_hash32_hex(_pop_required(mapping, ctx, "leaf_hash"), "proof.leaf_hash")
        leaf_index = _ensure_u64(_pop_required(mapping, ctx, "leaf_index"), "proof.leaf_index")
        _finish_object(mapping, ctx)
        return cls(
            leaf_index=leaf_index,
            leaf_count=leaf_count,
            leaf_hash=leaf_hash,
            audit_path=audit_path,
        )

    @classmethod
    def from_canonical_json(cls, raw: str | bytes) -> MerkleInclusionProof:
        return cls.from_json_value(parse_canonical_json(raw))

    def verify_leaf(self, leaf_data: bytes, expected_root: str | bytes) -> None:
        """Verify `0x00 || leaf_data` matches `leaf_hash` and reconstructs `expected_root`."""
        expected_leaf = _decode_lower_hex32(self.leaf_hash, "proof.leaf_hash")
        computed_leaf = hash_leaf(leaf_data)
        if not _ct_eq_bytes(computed_leaf, expected_leaf):
            raise ReceiptVerificationError(
                "merkle_leaf_hash_mismatch",
                "Merkle leaf hash does not match 0x00 || leaf",
            )
        self.verify_root(expected_root)

    def verify_root(self, expected_root: str | bytes) -> None:
        """Verify `leaf_hash` and `audit_path` reconstruct `expected_root` under RFC 6962 split."""
        if self.leaf_count == 0:
            raise ReceiptVerificationError(
                "merkle_empty_tree",
                "cannot verify inclusion proof against empty tree",
            )
        if self.leaf_index >= self.leaf_count:
            raise ReceiptVerificationError(
                "merkle_index_out_of_bounds",
                f"Merkle leaf index {self.leaf_index} out of bounds for {self.leaf_count} leaves",
            )

        is_left_stack: list[bool] = []
        n = self.leaf_count
        m = self.leaf_index
        while n > 1:
            k = largest_power_of_two_lt(n)
            if m < k:
                is_left_stack.append(True)
                n = k
            else:
                is_left_stack.append(False)
                m -= k
                n -= k

        if len(self.audit_path) != len(is_left_stack):
            raise ReceiptVerificationError(
                "merkle_proof_length_mismatch",
                f"Merkle audit path length mismatch: expected {len(is_left_stack)}, "
                f"got {len(self.audit_path)}",
            )

        acc = _decode_lower_hex32(self.leaf_hash, "proof.leaf_hash")
        for step, sibling_hex in enumerate(self.audit_path):
            sibling = _decode_lower_hex32(sibling_hex, f"proof.audit_path[{step}]")
            is_left = is_left_stack[len(is_left_stack) - 1 - step]
            acc = hash_internal(acc, sibling) if is_left else hash_internal(sibling, acc)

        root_bytes = (
            _decode_lower_hex32(expected_root, "expected_root")
            if isinstance(expected_root, str)
            else expected_root
        )
        if not _ct_eq_bytes(acc, root_bytes):
            raise ReceiptVerificationError(
                "merkle_proof_root_mismatch",
                "Merkle inclusion proof failed to reconstruct expected root",
            )


def _collect_audit_path(leaf_hashes: Sequence[bytes], leaf_index: int, out: list[bytes]) -> None:
    n = len(leaf_hashes)
    if n <= 1:
        return
    k = largest_power_of_two_lt(n)
    if leaf_index < k:
        _collect_audit_path(leaf_hashes[:k], leaf_index, out)
        out.append(merkle_root_from_leaf_hashes(leaf_hashes[k:]))
    else:
        _collect_audit_path(leaf_hashes[k:], leaf_index - k, out)
        out.append(merkle_root_from_leaf_hashes(leaf_hashes[:k]))


def build_merkle_inclusion_proof(
    leaves: Sequence[bytes],
    leaf_index: int,
) -> MerkleInclusionProof:
    """Build an RFC 6962 `MerkleInclusionProof` for `leaves[leaf_index]`."""
    leaf_count = len(leaves)
    if leaf_count == 0:
        raise ReceiptVerificationError("merkle_empty_tree", "cannot build proof for empty tree")
    if leaf_index < 0 or leaf_index >= leaf_count:
        raise ReceiptVerificationError(
            "merkle_index_out_of_bounds",
            f"Merkle leaf index {leaf_index} out of bounds for {leaf_count} leaves",
        )
    leaf_hashes = [hash_leaf(leaf) for leaf in leaves]
    path_bytes: list[bytes] = []
    _collect_audit_path(leaf_hashes, leaf_index, path_bytes)
    return MerkleInclusionProof(
        leaf_index=leaf_index,
        leaf_count=leaf_count,
        leaf_hash=leaf_hashes[leaf_index].hex(),
        audit_path=tuple(node.hex() for node in path_bytes),
    )


@dataclass(frozen=True)
class PrecisionContract:
    """Numerical precision and IEEE-754 safety contract bound into a compilation receipt."""

    dtype: str
    max_ulp: int
    preserve_signed_zero: bool
    preserve_nan: bool
    preserve_subnormals: bool
    allow_fast_math: bool

    def validate(self) -> None:
        if self.dtype not in VALID_DTYPES:
            raise ReceiptVerificationError(
                "unknown_dtype",
                f"unsupported MLIR dtype {self.dtype!r}",
            )
        if self.max_ulp < 0 or self.max_ulp > U64_MAX:
            raise ReceiptVerificationError(
                "invalid_precision_contract",
                "max_ulp must be an unsigned 64-bit integer",
            )
        if self.allow_fast_math and (self.preserve_signed_zero or self.preserve_nan):
            raise ReceiptVerificationError(
                "invalid_precision_contract",
                "allow_fast_math=true conflicts with signed-zero/NaN preservation",
            )

    def to_json_value(self) -> dict[str, JsonValue]:
        return {
            "allow_fast_math": self.allow_fast_math,
            "dtype": self.dtype,
            "max_ulp": self.max_ulp,
            "preserve_nan": self.preserve_nan,
            "preserve_signed_zero": self.preserve_signed_zero,
            "preserve_subnormals": self.preserve_subnormals,
        }

    def to_canonical_json(self) -> str:
        return to_canonical_json(self.to_json_value())

    @classmethod
    def from_json_value(cls, value: JsonValue) -> PrecisionContract:
        ctx = "PrecisionContract"
        mapping = dict(_ensure_dict(value, ctx))
        allow_fast_math = _ensure_bool(
            _pop_required(mapping, ctx, "allow_fast_math"),
            "precision_contract.allow_fast_math",
        )
        dtype = _ensure_str(_pop_required(mapping, ctx, "dtype"), "precision_contract.dtype")
        max_ulp = _ensure_u64(_pop_required(mapping, ctx, "max_ulp"), "precision_contract.max_ulp")
        preserve_nan = _ensure_bool(
            _pop_required(mapping, ctx, "preserve_nan"),
            "precision_contract.preserve_nan",
        )
        preserve_signed_zero = _ensure_bool(
            _pop_required(mapping, ctx, "preserve_signed_zero"),
            "precision_contract.preserve_signed_zero",
        )
        preserve_subnormals = _ensure_bool(
            _pop_required(mapping, ctx, "preserve_subnormals"),
            "precision_contract.preserve_subnormals",
        )
        _finish_object(mapping, ctx)
        contract = cls(
            dtype=dtype,
            max_ulp=max_ulp,
            preserve_signed_zero=preserve_signed_zero,
            preserve_nan=preserve_nan,
            preserve_subnormals=preserve_subnormals,
            allow_fast_math=allow_fast_math,
        )
        contract.validate()
        return contract


@dataclass(frozen=True)
class PassRecord:
    """Input description for one compiler pass when constructing a receipt."""

    pass_name: str
    output_ir_sha256: str
    observed_max_ulp: int
    signed_zero_preserved: bool
    nan_preserved: bool
    subnormals_preserved: bool


@dataclass(frozen=True)
class PassWitness:
    """Hash-chained cryptographic witness for one compiler pass."""

    pass_index: int
    pass_name: str
    input_ir_sha256: str
    output_ir_sha256: str
    mesh_commitment_sha256: str
    observed_max_ulp: int
    signed_zero_preserved: bool
    nan_preserved: bool
    subnormals_preserved: bool
    prev_witness_sha256: str
    witness_sha256: str

    def _body_json_value(self) -> dict[str, JsonValue]:
        return {
            "input_ir_sha256": self.input_ir_sha256,
            "mesh_commitment_sha256": self.mesh_commitment_sha256,
            "nan_preserved": self.nan_preserved,
            "observed_max_ulp": self.observed_max_ulp,
            "output_ir_sha256": self.output_ir_sha256,
            "pass_index": self.pass_index,
            "pass_name": self.pass_name,
            "prev_witness_sha256": self.prev_witness_sha256,
            "signed_zero_preserved": self.signed_zero_preserved,
            "subnormals_preserved": self.subnormals_preserved,
        }

    def compute_witness_sha256_bytes(self) -> bytes:
        body = to_canonical_json(self._body_json_value()).encode("utf-8")
        return hashlib.sha256(PASS_WITNESS_DOMAIN + body).digest()

    def to_json_value(self) -> dict[str, JsonValue]:
        body = self._body_json_value()
        body["witness_sha256"] = self.witness_sha256
        return body

    def to_canonical_json(self) -> str:
        return to_canonical_json(self.to_json_value())

    @classmethod
    def from_json_value(cls, value: JsonValue) -> PassWitness:
        ctx = "PassWitness"
        mapping = dict(_ensure_dict(value, ctx))
        input_ir_sha256 = _ensure_hash32_hex(
            _pop_required(mapping, ctx, "input_ir_sha256"),
            "pass.input_ir_sha256",
        )
        mesh_commitment_sha256 = _ensure_hash32_hex(
            _pop_required(mapping, ctx, "mesh_commitment_sha256"),
            "pass.mesh_commitment_sha256",
        )
        nan_preserved = _ensure_bool(
            _pop_required(mapping, ctx, "nan_preserved"),
            "pass.nan_preserved",
        )
        observed_max_ulp = _ensure_u64(
            _pop_required(mapping, ctx, "observed_max_ulp"),
            "pass.observed_max_ulp",
        )
        output_ir_sha256 = _ensure_hash32_hex(
            _pop_required(mapping, ctx, "output_ir_sha256"),
            "pass.output_ir_sha256",
        )
        pass_index = _ensure_u64(
            _pop_required(mapping, ctx, "pass_index"),
            "pass.pass_index",
        )
        pass_name = _ensure_str(_pop_required(mapping, ctx, "pass_name"), "pass.pass_name")
        prev_witness_sha256 = _ensure_hash32_hex(
            _pop_required(mapping, ctx, "prev_witness_sha256"),
            "pass.prev_witness_sha256",
        )
        signed_zero_preserved = _ensure_bool(
            _pop_required(mapping, ctx, "signed_zero_preserved"),
            "pass.signed_zero_preserved",
        )
        subnormals_preserved = _ensure_bool(
            _pop_required(mapping, ctx, "subnormals_preserved"),
            "pass.subnormals_preserved",
        )
        witness_sha256 = _ensure_hash32_hex(
            _pop_required(mapping, ctx, "witness_sha256"),
            "pass.witness_sha256",
        )
        _finish_object(mapping, ctx)
        return cls(
            pass_index=pass_index,
            pass_name=pass_name,
            input_ir_sha256=input_ir_sha256,
            output_ir_sha256=output_ir_sha256,
            mesh_commitment_sha256=mesh_commitment_sha256,
            observed_max_ulp=observed_max_ulp,
            signed_zero_preserved=signed_zero_preserved,
            nan_preserved=nan_preserved,
            subnormals_preserved=subnormals_preserved,
            prev_witness_sha256=prev_witness_sha256,
            witness_sha256=witness_sha256,
        )


def compute_genesis_commitment(
    source_ir_sha256: str,
    mesh_commitment_sha256: str,
    precision_contract: PrecisionContract,
) -> bytes:
    """Compute the deterministic genesis commitment anchoring pass 0 of the hash chain."""
    source_bytes = _decode_lower_hex32(source_ir_sha256, "source_ir_sha256")
    mesh_bytes = _decode_lower_hex32(mesh_commitment_sha256, "mesh_commitment_sha256")
    contract_bytes = precision_contract.to_canonical_json().encode("utf-8")
    return hashlib.sha256(GENESIS_DOMAIN + source_bytes + mesh_bytes + contract_bytes).digest()


def _check_contract_against_pass(
    contract: PrecisionContract,
    pass_index: int,
    observed_max_ulp: int,
    signed_zero_preserved: bool,
    nan_preserved: bool,
    subnormals_preserved: bool,
) -> None:
    if observed_max_ulp > contract.max_ulp:
        raise ReceiptVerificationError(
            "ulp_contract_breach",
            f"ULP contract breach at pass {pass_index}: "
            f"observed {observed_max_ulp} > max_ulp {contract.max_ulp}",
        )
    if contract.preserve_signed_zero and not signed_zero_preserved:
        raise ReceiptVerificationError(
            "precision_policy_violation",
            f"precision policy 'preserve_signed_zero' violated at pass {pass_index}",
        )
    if contract.preserve_nan and not nan_preserved:
        raise ReceiptVerificationError(
            "precision_policy_violation",
            f"precision policy 'preserve_nan' violated at pass {pass_index}",
        )
    if contract.preserve_subnormals and not subnormals_preserved:
        raise ReceiptVerificationError(
            "precision_policy_violation",
            f"precision policy 'preserve_subnormals' violated at pass {pass_index}",
        )


@dataclass(frozen=True)
class CompilationReceipt:
    """Deterministic `xlaxiom.receipt.v1` proof-carrying compilation receipt."""

    schema_version: str
    source_ir_sha256: str
    target_ir_sha256: str
    mesh_commitment_sha256: str
    precision_contract: PrecisionContract
    pass_count: int
    passes: tuple[PassWitness, ...]
    merkle_root: str
    receipt_sha256: str
    hmac_sha256_tag: str | None

    @classmethod
    def build(
        cls,
        source_ir_sha256: str,
        mesh_commitment_sha256: str,
        precision_contract: PrecisionContract,
        pass_records: Sequence[PassRecord],
        hmac_key: bytes | None = None,
    ) -> CompilationReceipt:
        """Build and cryptographically seal a `CompilationReceipt`."""
        _decode_lower_hex32(source_ir_sha256, "source_ir_sha256")
        _decode_lower_hex32(mesh_commitment_sha256, "mesh_commitment_sha256")
        precision_contract.validate()
        if not pass_records:
            raise ReceiptVerificationError("empty_pass_log", "pass log must not be empty")

        current_ir = source_ir_sha256
        prev_witness = compute_genesis_commitment(
            source_ir_sha256,
            mesh_commitment_sha256,
            precision_contract,
        ).hex()

        witnesses: list[PassWitness] = []
        for idx, rec in enumerate(pass_records):
            if not rec.pass_name:
                raise ReceiptVerificationError(
                    "empty_pass_name",
                    f"pass {idx} has an empty pass_name",
                )
            _decode_lower_hex32(rec.output_ir_sha256, f"pass[{idx}].output_ir_sha256")
            _check_contract_against_pass(
                precision_contract,
                idx,
                rec.observed_max_ulp,
                rec.signed_zero_preserved,
                rec.nan_preserved,
                rec.subnormals_preserved,
            )
            draft = PassWitness(
                pass_index=idx,
                pass_name=rec.pass_name,
                input_ir_sha256=current_ir,
                output_ir_sha256=rec.output_ir_sha256,
                mesh_commitment_sha256=mesh_commitment_sha256,
                observed_max_ulp=rec.observed_max_ulp,
                signed_zero_preserved=rec.signed_zero_preserved,
                nan_preserved=rec.nan_preserved,
                subnormals_preserved=rec.subnormals_preserved,
                prev_witness_sha256=prev_witness,
                witness_sha256="0" * 64,
            )
            witness_hex = draft.compute_witness_sha256_bytes().hex()
            sealed = PassWitness(
                pass_index=draft.pass_index,
                pass_name=draft.pass_name,
                input_ir_sha256=draft.input_ir_sha256,
                output_ir_sha256=draft.output_ir_sha256,
                mesh_commitment_sha256=draft.mesh_commitment_sha256,
                observed_max_ulp=draft.observed_max_ulp,
                signed_zero_preserved=draft.signed_zero_preserved,
                nan_preserved=draft.nan_preserved,
                subnormals_preserved=draft.subnormals_preserved,
                prev_witness_sha256=draft.prev_witness_sha256,
                witness_sha256=witness_hex,
            )
            witnesses.append(sealed)
            current_ir = sealed.output_ir_sha256
            prev_witness = sealed.witness_sha256

        merkle_root = compute_merkle_root(
            [w.to_canonical_json().encode("utf-8") for w in witnesses]
        ).hex()
        unsealed = cls(
            schema_version=RECEIPT_SCHEMA_VERSION,
            source_ir_sha256=source_ir_sha256,
            target_ir_sha256=current_ir,
            mesh_commitment_sha256=mesh_commitment_sha256,
            precision_contract=precision_contract,
            pass_count=len(witnesses),
            passes=tuple(witnesses),
            merkle_root=merkle_root,
            receipt_sha256="0" * 64,
            hmac_sha256_tag=None,
        )
        receipt_digest = unsealed.compute_receipt_sha256_bytes()
        tag_hex = (
            hmac.new(hmac_key, receipt_digest, hashlib.sha256).hexdigest()
            if hmac_key is not None
            else None
        )
        return cls(
            schema_version=unsealed.schema_version,
            source_ir_sha256=unsealed.source_ir_sha256,
            target_ir_sha256=unsealed.target_ir_sha256,
            mesh_commitment_sha256=unsealed.mesh_commitment_sha256,
            precision_contract=unsealed.precision_contract,
            pass_count=unsealed.pass_count,
            passes=unsealed.passes,
            merkle_root=unsealed.merkle_root,
            receipt_sha256=receipt_digest.hex(),
            hmac_sha256_tag=tag_hex,
        )

    def _body_json_value(self) -> dict[str, JsonValue]:
        return {
            "merkle_root": self.merkle_root,
            "mesh_commitment_sha256": self.mesh_commitment_sha256,
            "pass_count": self.pass_count,
            "passes": [p.to_json_value() for p in self.passes],
            "precision_contract": self.precision_contract.to_json_value(),
            "schema_version": self.schema_version,
            "source_ir_sha256": self.source_ir_sha256,
            "target_ir_sha256": self.target_ir_sha256,
        }

    def compute_receipt_sha256_bytes(self) -> bytes:
        body = to_canonical_json(self._body_json_value()).encode("utf-8")
        return hashlib.sha256(RECEIPT_DOMAIN + body).digest()

    def to_json_value(self) -> dict[str, JsonValue]:
        body = self._body_json_value()
        body["hmac_sha256_tag"] = self.hmac_sha256_tag
        body["receipt_sha256"] = self.receipt_sha256
        return body

    def to_canonical_json(self) -> str:
        return to_canonical_json(self.to_json_value())

    @classmethod
    def from_json_value(cls, value: JsonValue) -> CompilationReceipt:
        ctx = "CompilationReceipt"
        mapping = dict(_ensure_dict(value, ctx))
        raw_hmac = _pop_required(mapping, ctx, "hmac_sha256_tag")
        hmac_tag = (
            None if raw_hmac is None else _ensure_hash32_hex(raw_hmac, "receipt.hmac_sha256_tag")
        )
        merkle_root = _ensure_hash32_hex(
            _pop_required(mapping, ctx, "merkle_root"),
            "receipt.merkle_root",
        )
        mesh_commitment_sha256 = _ensure_hash32_hex(
            _pop_required(mapping, ctx, "mesh_commitment_sha256"),
            "receipt.mesh_commitment_sha256",
        )
        pass_count = _ensure_u64(
            _pop_required(mapping, ctx, "pass_count"),
            "receipt.pass_count",
        )
        raw_passes = _pop_required(mapping, ctx, "passes")
        if not isinstance(raw_passes, list):
            raise ReceiptVerificationError(
                "json_type_mismatch",
                "receipt.passes: expected array",
            )
        passes = tuple(PassWitness.from_json_value(item) for item in raw_passes)
        precision_contract = PrecisionContract.from_json_value(
            _pop_required(mapping, ctx, "precision_contract")
        )
        receipt_sha256 = _ensure_hash32_hex(
            _pop_required(mapping, ctx, "receipt_sha256"),
            "receipt.receipt_sha256",
        )
        schema_version = _ensure_str(
            _pop_required(mapping, ctx, "schema_version"),
            "receipt.schema_version",
        )
        source_ir_sha256 = _ensure_hash32_hex(
            _pop_required(mapping, ctx, "source_ir_sha256"),
            "receipt.source_ir_sha256",
        )
        target_ir_sha256 = _ensure_hash32_hex(
            _pop_required(mapping, ctx, "target_ir_sha256"),
            "receipt.target_ir_sha256",
        )
        _finish_object(mapping, ctx)
        return cls(
            schema_version=schema_version,
            source_ir_sha256=source_ir_sha256,
            target_ir_sha256=target_ir_sha256,
            mesh_commitment_sha256=mesh_commitment_sha256,
            precision_contract=precision_contract,
            pass_count=pass_count,
            passes=passes,
            merkle_root=merkle_root,
            receipt_sha256=receipt_sha256,
            hmac_sha256_tag=hmac_tag,
        )

    @classmethod
    def from_canonical_json(cls, raw: str | bytes) -> CompilationReceipt:
        return cls.from_json_value(parse_canonical_json(raw))

    @classmethod
    def from_json_strict(cls, raw: str | bytes) -> CompilationReceipt:
        return cls.from_json_value(parse_json_strict(raw))

    def build_inclusion_proof(self, pass_index: int) -> MerkleInclusionProof:
        """Build an RFC 6962 `MerkleInclusionProof` for `self.passes[pass_index]`."""
        leaves = [p.to_canonical_json().encode("utf-8") for p in self.passes]
        return build_merkle_inclusion_proof(leaves, pass_index)

    def verify_pass_inclusion(self, pass_index: int, proof: MerkleInclusionProof) -> None:
        """Verify `proof` proves inclusion of `self.passes[pass_index]` under `self.merkle_root`."""
        if pass_index < 0 or pass_index >= len(self.passes):
            raise ReceiptVerificationError(
                "merkle_index_out_of_bounds",
                f"pass_index {pass_index} out of bounds for {len(self.passes)} passes",
            )
        if proof.leaf_count != len(self.passes):
            raise ReceiptVerificationError(
                "merkle_proof_length_mismatch",
                f"proof leaf_count {proof.leaf_count} != pass count {len(self.passes)}",
            )
        if proof.leaf_index != pass_index:
            raise ReceiptVerificationError(
                "merkle_proof_root_mismatch",
                f"proof leaf_index {proof.leaf_index} != pass_index {pass_index}",
            )
        leaf_bytes = self.passes[pass_index].to_canonical_json().encode("utf-8")
        proof.verify_leaf(leaf_bytes, self.merkle_root)

    def verify(
        self,
        *,
        expected_source_ir_sha256: str | None = None,
        expected_target_ir_sha256: str | None = None,
        expected_mesh_commitment_sha256: str | None = None,
        hmac_key: bytes | None = None,
        require_hmac: bool = False,
    ) -> None:
        """Perform strict cryptographic, pass-chain, RFC 6962 Merkle, and contract verification."""
        if self.schema_version != RECEIPT_SCHEMA_VERSION:
            raise ReceiptVerificationError(
                "schema_version_mismatch",
                f"expected schema_version {RECEIPT_SCHEMA_VERSION!r}, got {self.schema_version!r}",
            )
        self.precision_contract.validate()

        source_bytes = _decode_lower_hex32(self.source_ir_sha256, "receipt.source_ir_sha256")
        target_bytes = _decode_lower_hex32(self.target_ir_sha256, "receipt.target_ir_sha256")
        mesh_bytes = _decode_lower_hex32(
            self.mesh_commitment_sha256,
            "receipt.mesh_commitment_sha256",
        )
        merkle_bytes = _decode_lower_hex32(self.merkle_root, "receipt.merkle_root")
        receipt_bytes = _decode_lower_hex32(self.receipt_sha256, "receipt.receipt_sha256")

        if not self.passes:
            raise ReceiptVerificationError("empty_pass_log", "pass log must not be empty")
        if self.pass_count != len(self.passes):
            raise ReceiptVerificationError(
                "pass_count_mismatch",
                f"pass_count mismatch: declared {self.pass_count}, got {len(self.passes)}",
            )

        if expected_source_ir_sha256 is not None:
            exp_src = _decode_lower_hex32(expected_source_ir_sha256, "expected_source_ir_sha256")
            if not _ct_eq_bytes(source_bytes, exp_src):
                raise ReceiptVerificationError(
                    "source_hash_mismatch",
                    "source_ir_sha256 mismatch against expected source",
                )
        if expected_mesh_commitment_sha256 is not None:
            exp_mesh = _decode_lower_hex32(
                expected_mesh_commitment_sha256,
                "expected_mesh_commitment_sha256",
            )
            if not _ct_eq_bytes(mesh_bytes, exp_mesh):
                raise ReceiptVerificationError(
                    "mesh_commitment_mismatch",
                    "mesh_commitment_sha256 mismatch against expected commitment",
                )
        if expected_target_ir_sha256 is not None:
            exp_tgt = _decode_lower_hex32(expected_target_ir_sha256, "expected_target_ir_sha256")
            if not _ct_eq_bytes(target_bytes, exp_tgt):
                raise ReceiptVerificationError(
                    "target_hash_mismatch",
                    "target_ir_sha256 mismatch against expected target",
                )

        genesis_bytes = compute_genesis_commitment(
            self.source_ir_sha256,
            self.mesh_commitment_sha256,
            self.precision_contract,
        )

        leaf_payloads: list[bytes] = []
        for idx, pass_w in enumerate(self.passes):
            if pass_w.pass_index != idx:
                raise ReceiptVerificationError(
                    "pass_index_mismatch",
                    f"pass_index mismatch: expected {idx}, got {pass_w.pass_index}",
                )
            if not pass_w.pass_name:
                raise ReceiptVerificationError(
                    "empty_pass_name",
                    f"pass {idx} has an empty pass_name",
                )
            pass_mesh = _decode_lower_hex32(
                pass_w.mesh_commitment_sha256,
                f"pass[{idx}].mesh_commitment_sha256",
            )
            if not _ct_eq_bytes(pass_mesh, mesh_bytes):
                raise ReceiptVerificationError(
                    "mesh_commitment_mismatch",
                    f"pass {idx} mesh_commitment_sha256 mismatch",
                )

            pass_in = _decode_lower_hex32(pass_w.input_ir_sha256, f"pass[{idx}].input_ir_sha256")
            pass_prev = _decode_lower_hex32(
                pass_w.prev_witness_sha256,
                f"pass[{idx}].prev_witness_sha256",
            )
            if idx == 0:
                if not _ct_eq_bytes(pass_in, source_bytes):
                    raise ReceiptVerificationError(
                        "source_hash_mismatch",
                        "pass 0 input_ir_sha256 does not match source_ir_sha256",
                    )
                if not _ct_eq_bytes(pass_prev, genesis_bytes):
                    raise ReceiptVerificationError(
                        "genesis_commitment_mismatch",
                        "pass 0 prev_witness_sha256 does not match genesis commitment",
                    )
            else:
                prev_pass = self.passes[idx - 1]
                prev_out = _decode_lower_hex32(
                    prev_pass.output_ir_sha256,
                    f"pass[{idx - 1}].output_ir_sha256",
                )
                prev_witness = _decode_lower_hex32(
                    prev_pass.witness_sha256,
                    f"pass[{idx - 1}].witness_sha256",
                )
                if not _ct_eq_bytes(pass_in, prev_out):
                    raise ReceiptVerificationError(
                        "pass_chain_mismatch",
                        f"pass {idx} input_ir_sha256 does not match prior pass output",
                    )
                if not _ct_eq_bytes(pass_prev, prev_witness):
                    raise ReceiptVerificationError(
                        "hash_chain_mismatch",
                        f"pass {idx} prev_witness_sha256 does not match prior witness_sha256",
                    )

            recorded_witness = _decode_lower_hex32(
                pass_w.witness_sha256,
                f"pass[{idx}].witness_sha256",
            )
            expected_witness = pass_w.compute_witness_sha256_bytes()
            if not _ct_eq_bytes(recorded_witness, expected_witness):
                raise ReceiptVerificationError(
                    "witness_digest_mismatch",
                    f"pass {idx} witness_sha256 mismatch",
                )

            _check_contract_against_pass(
                self.precision_contract,
                idx,
                pass_w.observed_max_ulp,
                pass_w.signed_zero_preserved,
                pass_w.nan_preserved,
                pass_w.subnormals_preserved,
            )
            leaf_payloads.append(pass_w.to_canonical_json().encode("utf-8"))

        last_out = _decode_lower_hex32(
            self.passes[-1].output_ir_sha256,
            "passes[-1].output_ir_sha256",
        )
        if not _ct_eq_bytes(last_out, target_bytes):
            raise ReceiptVerificationError(
                "target_hash_mismatch",
                "target_ir_sha256 does not match final pass output",
            )

        expected_merkle = compute_merkle_root(leaf_payloads)
        if not _ct_eq_bytes(merkle_bytes, expected_merkle):
            raise ReceiptVerificationError(
                "merkle_root_mismatch",
                "RFC 6962 merkle_root mismatch",
            )

        expected_receipt = self.compute_receipt_sha256_bytes()
        if not _ct_eq_bytes(receipt_bytes, expected_receipt):
            raise ReceiptVerificationError(
                "receipt_digest_mismatch",
                "receipt_sha256 digest mismatch",
            )

        if require_hmac and hmac_key is None:
            raise ReceiptVerificationError(
                "missing_hmac_key",
                "HMAC verification requested without an HMAC key",
            )
        if hmac_key is not None:
            if self.hmac_sha256_tag is None:
                raise ReceiptVerificationError(
                    "missing_hmac_tag",
                    "receipt is missing required hmac_sha256_tag",
                )
            tag_bytes = _decode_lower_hex32(self.hmac_sha256_tag, "receipt.hmac_sha256_tag")
            expected_tag = hmac.new(hmac_key, receipt_bytes, hashlib.sha256).digest()
            if not _ct_eq_bytes(tag_bytes, expected_tag):
                raise ReceiptVerificationError(
                    "hmac_tag_mismatch",
                    "hmac_sha256_tag verification failed",
                )


def verify_receipt_json(
    raw: str | bytes,
    *,
    strict_canonical: bool = True,
    expected_source_ir_sha256: str | None = None,
    expected_target_ir_sha256: str | None = None,
    expected_mesh_commitment_sha256: str | None = None,
    hmac_key: bytes | None = None,
    require_hmac: bool = False,
) -> CompilationReceipt:
    """Parse and cryptographically verify a serialized `xlaxiom.receipt.v1` JSON receipt."""
    receipt = (
        CompilationReceipt.from_canonical_json(raw)
        if strict_canonical
        else CompilationReceipt.from_json_strict(raw)
    )
    receipt.verify(
        expected_source_ir_sha256=expected_source_ir_sha256,
        expected_target_ir_sha256=expected_target_ir_sha256,
        expected_mesh_commitment_sha256=expected_mesh_commitment_sha256,
        hmac_key=hmac_key,
        require_hmac=require_hmac,
    )
    return receipt
