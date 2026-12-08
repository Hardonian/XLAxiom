# Security policy

## Report privately

Do not open a public issue for a vulnerability that could expose credentials, disclose
private machine details, execute unintended code, bypass artifact validation, or cause
uncontrolled resource consumption. Use the repository's [private vulnerability reporting
flow](https://github.com/Hardonian/XLAxiom/security/advisories/new) and include:

- the affected XLAxiom version or commit;
- a minimal, non-sensitive reproduction and its expected impact;
- the operating system, Python, JAX/jaxlib, and accelerator context when relevant; and
- any safe mitigation you have already identified.

Never include credentials, private paths, proprietary model inputs, raw GPU UUIDs, or
other secrets in a report. If GitHub private reporting is unavailable, contact the
repository maintainer privately through the GitHub profile rather than creating a public
issue.

## Supported security surface

Security fixes are made against the latest tagged release and the current `main` branch.
Older releases may receive guidance, but should be upgraded before relying on a fix.

The most relevant report classes are:

- unsafe parsing, archive traversal, checksum bypass, or arbitrary-code execution;
- unexpected disclosure in generated reports, traces, environment records, or bundles;
- a capability gate that silently falls back to a different backend or device; and
- resource exhaustion or cleanup failures caused by a schema-valid artifact.

## Operational boundary

XLAxiom accepts declarative JSON only: workloads use a closed operation registry and it
does not deserialize pickle files or execute workload-supplied Python. Bundles are
validated before use and generated artifacts are checksummed.

Those controls are not a substitute for sandboxing. Numerical compilation and execution
can consume CPU, memory, disk, or accelerator resources, particularly for unfamiliar
artifacts. Run untrusted cases in an appropriately isolated process and environment;
use bounded/isolated campaign modes where available, and do not expose production
credentials or privileged devices to an untrusted case.

## Cryptographic receipt verification (`xlaxiom.receipt.v1`)

XLAxiom compilation receipts (`xlaxiom.receipt.v1`, implemented in `crates/xlaxiom-receipt`
and cross-verified in `src/xlaxiom/receipts.py`) enforce strict canonical JSON parsing
(depth capped at `MAX_JSON_DEPTH = 64`, unknown fields rejected, 64-character lowercase hex
digests) and domain-separated SHA-256 commitments:

- **RFC 6962 domain-separated Merkle trees** (`crates/xlaxiom-receipt/src/merkle.rs`):
  empty trees hash to `SHA256(b"")`, leaf hashes use `SHA256(0x00 || leaf_bytes)`, and
  interior nodes use `SHA256(0x01 || left || right)`. Trees split at the largest power of
  two strictly less than `n` (`k < n <= 2k`) without odd-leaf duplication, preventing
  second-preimage tail-duplication malleability (CVE-2012-2459).
- **Constant-time digest and HMAC-SHA256 authentication**: digest comparisons use
  `xlaxiom_core::ct_eq_32` in Rust and `hmac.compare_digest` in Python. Optional
  RFC 2104/4231 HMAC-SHA256 tags (`hmac_sha256_tag` over `receipt_sha256`) are verified
  in constant time via `xlaxiom_core::hmac_sha256`; `verify_with_hmac` and `require_hmac`
  fail closed with `MissingHmacKey`, `MissingHmacTag`, or `HmacTagMismatch` on any
  missing or mismatched credential.

## `#![no_std]` PJRT C-ABI safety guarantees

`crates/xlaxiom-pjrt-abi` enforces `#![deny(unsafe_op_in_unsafe_fn)]`, `#![no_std]` +
`alloc` compatibility, and `// SAFETY:` proofs at every `unsafe` boundary:

- **Struct size & pointer validation**: `AbiSizedStruct` (`validate_args_ptr` /
  `validate_args_const_ptr` in `crates/xlaxiom-pjrt-abi/src/validate.rs`) verifies
  non-nullness, alignment, and the leading `struct_size` word before forming Rust
  references, rejecting truncated caller structs.
- **`isize::MAX` & wraparound bounds**: `validate_raw_slice_bounds`,
  `checked_dims_byte_len`, `validate_ptrs_byte_len`, and `validate_single_host_buffer`
  reject element counts or byte lengths exceeding `isize::MAX` and address-space
  wraparounds before constructing any slice.
- **Pre-borrow disjointness**: `ranges_are_disjoint` checks that caller input, output,
  and metadata byte ranges do not overlap before forming `&mut` references across FFI
  entrypoints (`xlaxiom_pjrt_buffer_to_host`, `xlaxiom_pjrt_executable_receipt_digest`,
  `xlaxiom_pjrt_executable_execute`).
- **FFI panic firewall**: `ffi_firewall` wraps `extern "C"` entrypoints in
  `std::panic::catch_unwind` under `feature = "std"` (returning
  `PJRT_Error_Code::Internal` on panic) and runs non-panicking `Result` paths under
  `#![no_std]` so Rust unwinding never crosses the C ABI boundary.

## Fail-closed `IncrementalReceiptCache` reads

`IncrementalReceiptCache` (`src/xlaxiom/interop.py`) stores compiled MLIR artifacts and
receipts content-addressed by validated lowercase 64-hex `cache_key`. Every `get(...)`
read fails closed by:

1. validating `cache_key` and reading the JSON entry via strict canonical JSON parsing;
2. enforcing the exact required-key schema (rejecting missing or unknown fields and
   mismatched `cache_key` values); and
3. running `verify_receipt_json(..., strict_canonical=True, ...)` against any expected
   `expected_source_ir_sha256` and `hmac_key` / `require_hmac` policy before returning
   the cached artifact, raising `ReceiptVerificationError` on any tampering or corruption.

## Pre-push secret and local-path scanning

`scripts/pre_push_secret_scan.py` (enforced via Gate 8 of `scripts/verify_falsifiers.sh`
and the `xlaxiom-secret-scan` hook in `.pre-commit-hooks.yaml`) scans tracked blobs—or
the staged index diff and staged blobs when invoked with `--staged`—for AWS access keys,
GitHub PATs, PyPI tokens, Slack tokens, OpenAI-style keys, PEM private keys, Bearer
credentials, and leaked developer home directory paths. Redacted placeholders containing
`****` are skipped, and any real finding exits non-zero with remediation and non-destructive
Git rollback instructions (`git restore --staged <file>` or `git reset --soft HEAD~1`).

## Disclosure

Maintainers will validate a report privately, coordinate a fix and release when needed,
and then disclose the issue with appropriate credit unless the reporter requests
otherwise. Please allow a coordinated remediation path before public discussion.

