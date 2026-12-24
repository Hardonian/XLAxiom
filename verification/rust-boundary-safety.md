# Host Rust Boundary Safety Specification (Miri, `no_std` / `panic=abort`, and Kani)

## 1. Safe / Unsafe Crate Inventory

| Crate | Unsafe Policy | `no_std` Support | Unsafe Surface |
| --- | --- | --- | --- |
| `xlaxiom-core` | `#![forbid(unsafe_code)]` | Yes (`--no-default-features`) | None (`0` unsafe blocks). |
| `xlaxiom-ir` | `#![forbid(unsafe_code)]` | `std` | None (`0` unsafe blocks). |
| `xlaxiom-receipt` | `#![forbid(unsafe_code)]` | Yes for `merkle_verify` (`--no-default-features`, zero `alloc`) | None (`0` unsafe blocks). |
| `xlaxiom-bench` | `#![forbid(unsafe_code)]` | `std` | None (`0` unsafe blocks). |
| `xlaxiom-pjrt-abi` | `#![deny(unsafe_op_in_unsafe_fn)]` | Yes (`--no-default-features`) | Confined strictly to C ABI pointer validation (`validate.rs`), `extern "C"` entrypoints (`entrypoints.rs`), aligned SRAM bump allocation (`sram.rs`), and RAII wrapper calls (`safe.rs`). Every `unsafe` item carries a `// SAFETY:` invariant enforced by Gate 7 of `scripts/verify_falsifiers.sh`. |

## 2. FFI & Memory-Safety Invariants (`xlaxiom-pjrt-abi`)

All `extern "C"` entrypoints in `crates/xlaxiom-pjrt-abi/src/entrypoints.rs` enforce:

1. **Panic firewall (`ffi_firewall`)**:
   - Under `feature = "std"`, wraps every `extern "C"` body in `std::panic::catch_unwind` and translates any panic to `PJRT_Error_Code::Internal` so unwinding never crosses the C ABI boundary.
   - Under `#![no_std]` (`--no-default-features`), all entrypoints execute total `Result`-returning logic without panics.
2. **Leading `struct_size` ABI validation (`AbiSizedStruct`)**:
   - Compile-time `const` assertions verify `offset_of!(T, struct_size) == 0` and `align_of::<T>() >= align_of::<usize>()`.
   - `validate_args_ptr` / `validate_args_const_ptr` check non-null, alignment, and read only the leading `usize` before forming `&mut T` / `&T`, rejecting truncated caller structs without OOB reads.
3. **Aliasing, overflow, and `isize::MAX` bounds (`validate.rs`)**:
   - `validate_raw_slice_bounds`, `checked_dims_byte_len`, `validate_ptrs_byte_len`, and `ranges_are_disjoint` reject overflow, wraparound, misaligned element pointers, lengths `> isize::MAX`, and overlapping ranges **before** materializing any `&[T]` / `&mut [T]` or invoking `copy_nonoverlapping`.
4. **Zero-heap SRAM bump arena (`sram.rs`)**:
   - `RawSramBump` tracks raw `NonNull<u8>` provenance (`SharedReadWrite`) across disjoint allocations without aliasing `&mut [u8]` retags under Miri Stacked/Tree Borrows.
   - Invalid alignments (`0` or non-power-of-two), size overflows, and OOM fail closed with `PJRT_Error_Code::ResourceExhausted` without mutating arena cursor/alloc count.

## 3. Aeneas / Kraken Target Core Panic-Freedom (`no_std` + `panic=abort`)

The Aeneas (`verification/aeneas/README.md`) and Kraken (`verification/kraken/README.md`) target core `crates/xlaxiom-receipt/src/merkle_verify.rs` is compiled unconditionally under `#![no_std]` with zero `alloc` and zero `unsafe`:

```bash
# 1. Bare-metal #![no_std] check (zero std, zero alloc):
cargo check --locked -p xlaxiom-receipt --no-default-features --target wasm32-unknown-unknown

# 2. Panic-free compilation under -C panic=abort and assembly audit:
cargo rustc --locked -p xlaxiom-receipt --no-default-features --lib -- \
  -C opt-level=2 -C panic=abort -C debuginfo=0 --emit=asm
```

Verification criteria on emitted assembly for `merkle_verify` (`checked_largest_power_of_two_lt`, `compute_rfc6962_path`, `fold_rfc6962_audit_path`, `verify_merkle_inclusion_root`):
- Zero calls to `core::panicking::*` or `rust_begin_unwind`.
- Zero `ud2` / trap instructions in `compute_rfc6962_path` and `fold_rfc6962_audit_path`.
- Zero heap allocator symbols (`__rust_alloc`, `alloc::*`).

## 4. Miri Verification (Executed in CI & Local Gate 3)

CI job `rust-boundary-safety` (`.github/workflows/ci.yml`) and `scripts/verify_falsifiers.sh` Gate 3 run Miri across all `no_std` / FFI boundaries:

```bash
cargo +nightly miri test --locked -p xlaxiom-core --no-default-features
cargo +nightly miri test --locked -p xlaxiom-receipt --no-default-features
cargo +nightly miri test --locked -p xlaxiom-pjrt-abi
cargo +nightly miri test --locked -p xlaxiom-pjrt-abi --no-default-features
cargo +nightly miri test --locked -p xlaxiom-capi
```

## 5. Kani Bounded Model Checking (CI job `kani-receipt`)

The `kani-receipt` CI job runs `model-checking/kani-github-action@v1` with `cargo kani -p xlaxiom-receipt --no-default-features --default-unwind 12`. Harnesses live under `#[cfg(kani)]` in `crates/xlaxiom-receipt/src/merkle_verify.rs` (checked largest power-of-two bounds, bounded `compute_rfc6962_path` invariants, and oversized-depth rejection in `fold_rfc6962_audit_path`). The remaining harness ideas below are still candidates for follow-up expansion:

### Priority Kani Harnesses (`#[cfg(kani)]`)

1. `xlaxiom_receipt::merkle_verify::compute_rfc6962_path`:
   - Symbolic `leaf_index: usize`, `leaf_count: usize`.
   - Assert panic-freedom and `Ok(p) => p.depth < MAX_MERKLE_DEPTH && leaf_index < leaf_count`.
2. `xlaxiom_receipt::merkle_verify::fold_rfc6962_audit_path`:
   - Bounded `audit_path` slice up to `MAX_MERKLE_DEPTH`, arbitrary `Rfc6962Path` (including malformed `path.depth > MAX_MERKLE_DEPTH`).
   - Assert panic-freedom and `Err(ProofLengthMismatch)` whenever `path.depth > MAX_MERKLE_DEPTH || audit_path.len() != path.depth`.
3. `xlaxiom_pjrt_abi::validate::checked_dims_byte_len`:
   - Symbolic `dims: [usize; 4]`, `len <= PJRT_MAX_RANK`, all `DType` variants.
   - Assert panic-freedom, overflow rejection, zero-dim rejection, and `Ok(n) => n <= isize::MAX as usize`.
4. `xlaxiom_pjrt_abi::sram::RawSramBump::alloc_aligned`:
   - Symbolic `capacity <= 4096`, `size: usize`, `align: usize`.
   - Assert panic-freedom, alignment divisibility on `Ok(ptr)`, monotonic `offset <= peak_bytes <= capacity`, and unmodified state on `Err`.

### Reference CI Job Snippet (when Kani is enabled)

```yaml
  kani-proofs:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: model-checking/kani-github-action@v1
      - run: cargo kani -p xlaxiom-receipt --no-default-features
      - run: cargo kani -p xlaxiom-pjrt-abi --no-default-features
```
