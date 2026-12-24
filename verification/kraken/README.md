# Kraken (x64 & AArch64 Assembly -> Lean 4) Verification Pilot

## Target Symbol

- **Crate / Module**: `crates/xlaxiom-receipt/src/merkle_verify.rs` (lines 99–139)
- **Demangled Symbol**: `xlaxiom_receipt::merkle_verify::compute_rfc6962_path`
- **Observed Rust v0 Mangled Symbol** (`rustc 1.100.1`, `x86_64-pc-windows-gnullvm`):
  `_RNvNtCsbC9FKjVYidJ_15xlaxiom_receipt13merkle_verify20compute_rfc6962_path`
- **Signature**:

  ```rust
  pub fn compute_rfc6962_path(
      leaf_index: usize,
      leaf_count: usize,
  ) -> Result<Rfc6962Path, MerkleVerifyError>
  ```

### Selection Rationale

`compute_rfc6962_path` is the smallest self-contained, pure, deterministic receipt-verification geometry and bounds-check routine in `xlaxiom-receipt` that falls directly within the ~50–200 emitted instruction target window (**60 instructions / 231 bytes** at `-C opt-level=2` baseline x86-64; **54 instructions / 212 bytes** on `-C target-cpu=znver2`).

Why it was chosen over other pure candidates in `xlaxiom-core` / `xlaxiom-receipt`:

| Candidate | Emitted x64 insns (`-O2`) | Fit for Kraken Pilot |
| --- | --- | --- |
| `xlaxiom_receipt::merkle_verify::compute_rfc6962_path` | **60** (231 B) | **Selected.** Core RFC 6962 receipt inclusion bounds/split validator; leaf function, 0 calls, 0 relocations, 0 panic paths; directly pairs with `verification/aeneas/README.md`. |
| `xlaxiom_core::sha256::ct_eq_32` | 18 (62 B) | Too small (<50 insns), though cleanly pure GPR (0 SSE/SIMD) and a good secondary smoke test. |
| `xlaxiom_core::sha256::hex_decode_32` | 52 (185 B) | Viable secondary candidate (0 calls, 0 relocations, 0 panics), but operates on string hex decoding rather than receipt Merkle tree geometry. |
| `xlaxiom_receipt::merkle_verify::fold_rfc6962_audit_path` / `verify_merkle_inclusion_root` | >200 (calls `hash_internal` / `Sha256`) | Too large for a minimal single-function pilot; requires compositional SHA-256 specs. |

## Local Toolchain & Tool Availability Audit

Checked on Windows host (`x86_64-pc-windows-gnullvm`, `2026-12-24`) without installing missing tools:

| Tool / Target | Status | Details |
| --- | --- | --- |
| `rustc` | **Present** | `rustc 1.100.1 (20ddd0171 2026-11-25)` |
| `cargo` / `rustup` | **Present** | `C:\Users\scott\.cargo\bin\` |
| `llvm-objdump` / `objdump` | **Present** | LLVM `22.1.8` (`llvm-mingw-20260616-ucrt-x86_64`); registered targets include `x86-64` and `aarch64`/`arm64` |
| `x86_64-pc-windows-gnullvm` (rustup target) | **Present** | Active host target (COFF x86-64 `.o` emitted and audited) |
| `wasm32-unknown-unknown`, `wasm32-wasip2` | **Present** | Installed, not applicable to Kraken x64/AArch64 |
| `x86_64-unknown-linux-gnu` (rustup target) | **Missing** | Required to emit ELF x64 `.o` for EPYC Zen2 Linux SysV ABI |
| `aarch64-unknown-linux-gnu` / `aarch64-linux-android` | **Missing** | Required to emit ELF AArch64 `.o` for Termux/ARM64 AAPCS64 |
| `kraken` | **Missing** | Not installed on `PATH` or user profile |
| `lean` / `lake` | **Not on `PATH`** | `elan` shims exist under `%USERPROFILE%\.elan\bin` (`v4.35.0`, `v4.36.0`), but are not on `PATH`; Kraken's own pinned `lean-toolchain` should be managed separately |

## Reproducible Assembly Emission

From the repository root:

```powershell
# Baseline x86-64 (COFF on Windows host; add --target x86_64-unknown-linux-gnu on Linux/cross)
cargo rustc -p xlaxiom-receipt --lib -- --emit=asm,obj -C opt-level=2 -C debuginfo=0

# AMD EPYC Zen2 (with AVX disabled to avoid 256-bit YMM / vzeroupper)
cargo rustc -p xlaxiom-receipt --lib -- --emit=asm,obj -C opt-level=2 -C target-cpu=znver2 -C target-feature=-avx,-avx2 -C debuginfo=0

# AArch64 (once target is installed via rustup)
cargo rustc -p xlaxiom-receipt --lib --target aarch64-unknown-linux-gnu -- --emit=asm,obj -C opt-level=2 -C debuginfo=0
```

Disassemble the target symbol with relocations:

```powershell
llvm-objdump -d -r --disassemble-symbols=_RNvNtCsbC9FKjVYidJ_15xlaxiom_receipt13merkle_verify20compute_rfc6962_path <path-to-xlaxiom_receipt.o>
```

## Instruction Audit (Kraken Dec 2026 Scope)

Audited on `rustc 1.100.1` (`x86_64-pc-windows-gnullvm`, `-C opt-level=2 -C debuginfo=0`):

| Profile | Insns | Size | Calls | Relocs | `.bss`/`.data`/`.rodata` | Panic / Unwind | Vector / Bitmanip Notes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline x86-64 (`-O2`) | **60** | 231 B | **0** | **0** | **None** | **None** | Pure GPR loop (`bsrq`, `notl`, `shrq`, `cmovbq`, `setb`); **13 SSE2 `xmm0..xmm3` moves** (`xorps`, `movaps`, `movups`) solely for 65-byte stack zero-init and `sret` copy. |
| EPYC Zen2 (`-O2 -C target-cpu=znver2`) | **54** | 212 B | **0** | **0** | **None** | **None** | Emits `lzcntq` + BMI2 `shrxq` **and** 256-bit **AVX** (`vxorps`, `vmovups %ymm0/%ymm1`, `vzeroupper`). **AVX/YMM exceeds baseline scalar scope.** |
| EPYC Zen2 no-AVX (`-O2 -C target-cpu=znver2 -C target-feature=-avx,-avx2`) | **59** | 228 B | **0** | **0** | **None** | **None** | Eliminates all AVX/YMM/`vzeroupper`; keeps `lzcntq` + `shrxq` and baseline 128-bit SSE2 moves (`xorps`/`movaps`/`movups`). |
| `-O2 -C target-feature=-sse,-sse2` | 56 | 258 B | **1 (`memcpy`)** | **1** | None | None | **Not recommended**: emits deprecated ABI warning (rust-lang/rust#162235) and breaks leaf self-containment by emitting `callq memcpy`. |

### Key Audit Findings

1. **Zero mutable globals, zero `.rodata`, zero heap, zero panics**: Every emitted variant (except `-sse,-sse2`) is a strict leaf function with `0` relocations and `0` calls—no `core::panicking::*`, no `ud2`, no allocator calls, and no global symbol references.
2. **Exact loop body (baseline x86-64, offsets `0xa0..0xdb`, 17 instructions)**:
   - `leaq -1(%r8), %rcx`; `bsrq %rcx, %rcx`; `notl %ecx`; `movq %r10, %rsi`; `shrq %cl, %rsi` computes `k = 1 << (63 - (n - 1).leading_zeros())` (with `%r10 = 0x8000_0000_0000_0000`).
   - `subq %rsi, %r8`; `cmpq %rsi, %rdx`; `cmovbq %rsi, %r8`; `setb -1(%rsp, %r9)` records `is_left[depth] = (m < k)` and updates `n = if m < k { k } else { n - k }`.
   - `cmpq $1, %r8`; `jbe 0x36` exits when `n <= 1`.
   - `cmpq %rsi, %rdx`; `cmovbq %r11, %rsi`; `subq %rsi, %rdx` updates `m = if m < k { m } else { m - k }`.
   - `incq %r9`; `cmpq $0x42, %r9`; `jne 0xa0` enforces the `depth < 65` (`MAX_MERKLE_DEPTH`) guard before falling through to `Err(RootMismatch)`.
3. **SIMD mitigation for Kraken lifting**:
   - On EPYC Zen2, pass `-C target-feature=-avx,-avx2` (or compile the verified object with generic `x86-64` baseline) so LLVM never emits AVX `ymm` / `vzeroupper` or BMI2 `shrxq`.
   - If Kraken's x64 lifter does not yet support the 13 baseline SSE2 `xmm` bulk-move instructions (`xorps`/`movaps`/`movups`) used to zero/copy the 65-byte `[bool; 65]` array, a future pilot step can add a thin, non-public `#[repr(C)]` `extern "C"` bitmask wrapper returning `(depth: u8, is_left_mask: u64, err_code: u8)` in GPRs (zero stack array, zero `sret`, zero SSE2) without altering `merkle_verify.rs`'s public API.

## ABI & Memory Layout Assumptions

### `Result<Rfc6962Path, MerkleVerifyError>` Layout (Observed on `rustc 1.100.1` x64)

Because `Rfc6962Path` contains `[bool; 65]` (niche values `2..=255`), `rustc` uses niche-tagged layout (80 bytes, 8-byte aligned) returned via hidden `sret` pointer:

- **`Ok(Rfc6962Path { depth, is_left })`**:
  - `[sret + 0x00 .. sret + 0x07]`: `depth: usize` (`0..=64`)
  - `[sret + 0x08 .. sret + 0x48]`: `is_left: [bool; 65]` (each byte `0x00` or `0x01`; byte at `sret + 0x08` is `0` or `1`)
- **`Err(MerkleVerifyError)`**:
  - `[sret + 0x08]`: niche tag `0x02`
  - `[sret + 0x10 .. sret + 0x17]`: discriminant (`0` = `EmptyTree`, `1` = `IndexOutOfBounds`, `3` = `RootMismatch`)
  - `[sret + 0x18 .. sret + 0x1f]`: `index: usize` (valid when discriminant = `1`)
  - `[sret + 0x20 .. sret + 0x27]`: `leaf_count: usize` (valid when discriminant = `1`)

*(Note: Rust's default `repr(Rust)` layout is compiler-version-specific; Kraken proofs over the Rust-ABI symbol are pinned to the exact emitted `.o` artifact and `rustc` version. Switching to a `#[repr(C)]` `extern "C"` wrapper stabilizes the ABI across compiler versions.)*

### Target Calling Conventions

| Aspect | x64 Linux — AMD EPYC Zen2 (SysV AMD64) | x64 Windows Host (Win64 COFF, audited) | AArch64 — Termux / ARM64 (AAPCS64) |
| --- | --- | --- | --- |
| Hidden `sret` pointer | `%rdi` (also returned in `%rax`) | `%rcx` (also returned in `%rax`) | `x8` (indirect result location register) |
| Arg 1: `leaf_index: usize` | `%rsi` | `%rdx` | `x0` |
| Arg 2: `leaf_count: usize` | `%rdx` | `%r8` | `x1` |
| Stack alignment on entry | `rsp % 16 == 8` (16-byte before `call`) | `rsp % 16 == 8` (+ 32 B shadow space if non-leaf) | `sp % 16 == 0` (16-byte aligned at all times) |
| Callee-saved GPRs | `rbx`, `rbp`, `r12–r15` | `rbx`, `rbp`, `rdi`, `rsi`, `r12–r15` (`rsi` saved in baseline) | `x19–x28`, `x29` (FP), `x30` (LR) |
| Bit-scan lowering | `bsrq` (generic) or `lzcntq` + `shrxq` (Zen2) | `bsrq` (generic) or `lzcntq` + `shrxq` (Zen2) | `clz` + `lsr` (pure integer AArch64; zero NEON needed for loop, though check `stp q0, q0` for 65-byte zero/copy) |
| Memory separation | `[sret, sret + 80)` disjoint from `[rsp - frame, rsp)` | `[sret, sret + 80)` disjoint from `[rsp - 0x58, rsp)` | `[x8, x8 + 80)` disjoint from `[sp - frame, sp)` |

## Target Lean 4 Correctness Theorems

All theorems are stated over Kraken's lifted machine-state semantics `exec_x64` / `exec_aarch64` for the compiled `compute_rfc6962_path` binary, assuming valid disjoint memory regions for the stack frame and the 80-byte `sret` output buffer.

### 1. Soundness (Functional Refinement to RFC 6962 Spec)

For all 64-bit unsigned words `leaf_index`, `leaf_count : BitVec 64` and initial machine state `s₀` satisfying the ABI precondition (valid stack, valid disjoint `sret` buffer of 80 bytes):

- **Termination & Return**: Execution terminates in at most `O(64)` loop iterations, returns to the caller's return address, restores `rsp`/`sp` and all callee-saved registers, and (on x64) returns `rax = sret`.
- **Error Exactness**:
  - `leaf_count = 0` ↔ `sret` encodes `Err(EmptyTree)`.
  - `leaf_count > 0 ∧ leaf_index ≥ leaf_count` ↔ `sret` encodes `Err(IndexOutOfBounds { index := leaf_index, leaf_count })`.
  - `Err(RootMismatch)` (the defensive `depth >= 65` guard at offset `0xdd`) is **unreachable** for all `leaf_count : BitVec 64`, because `n` halves or drops to a strict power of two on every iteration, bounding `depth ≤ 64 < 65`.
- **Path Exactness**: Whenever `0 < leaf_count ∧ leaf_index < leaf_count`, `sret` encodes `Ok(p)` where:
  - `p.depth = rfc6962Depth leaf_index.toNat leaf_count.toNat` and `p.depth ≤ 64`.
  - For every `i < p.depth`, `p.is_left[i] = (rfc6962SpecPath leaf_index.toNat leaf_count.toNat)[i]` (each byte is strictly `0x00` or `0x01`, matching the largest-power-of-two split `k < n ≤ 2k`).
  - For every `p.depth ≤ i < 65`, `p.is_left[i] = 0x00` (canonical zero-padding of unused tail slots).

### 2. Determinism

Because `compute_rfc6962_path` reads zero global memory (no `.bss`/`.data`/`.rodata`), performs zero syscalls/I/O, and overwrites all 80 output bytes deterministically from `(leaf_index, leaf_count)`:

- For any two valid initial states `s₁, s₂` with equal `(leaf_index, leaf_count)` (even with arbitrary unrelated heap/stack contents), the resulting 80-byte `sret` slice after execution is bit-for-bit identical:

  ```lean
  theorem compute_rfc6962_path_deterministic
      (s₁ s₂ : MachineState) (i n : BitVec 64)
      (h₁ : ABIPrereq s₁ i n) (h₂ : ABIPrereq s₂ i n) :
      readBytes (exec s₁) (sretPtr s₁) 80 = readBytes (exec s₂) (sretPtr s₂) 80
  ```

### 3. No-Fault Memory Bounds

- **Zero traps / faults**: Execution never dereferences memory outside `[rsp_entry - frame_size, rsp_entry)` ∪ `[sret, sret + 80)`, never divides by zero, never executes `ud2`/`brk`, and never invokes an external symbol or unwind handler.
- **Loop store safety**: At every iteration of the split loop, the induction counter satisfies `1 ≤ r9 ≤ 65` (x64 baseline), so the single indexed store `setb -1(%rsp, %r9)` writes strictly within `[rsp, rsp + 64] ⊂ [rsp, rsp + 0x50)`.
- **Frame & caller preservation**: Every memory address outside `[rsp_entry - frame_size, rsp_entry)` and `[sret, sret + 80)` is unchanged upon return.

## Isolated Kraken Lean 4 Workspace Plan

Keep Kraken's Lean 4 toolchain and Lake dependencies **strictly isolated** under `verification/kraken/lean/` so they never collide with `verification/aeneas/lean/` (which pins Aeneas's upstream `lean-toolchain`) or any other repository:

```text
verification/
├── aeneas/                        # Rust MIR/LLBC -> Lean 4 (Aeneas toolchain)
│   └── README.md
└── kraken/                        # Compiled x64 & AArch64 -> Lean 4 (Kraken toolchain)
    ├── README.md                  # This pilot specification
    ├── artifacts/                 # Emitted .o / .S snapshots (gitignored)
    │   ├── x86_64/
    │   └── aarch64/
    └── lean/                      # Isolated Lake workspace (created once Kraken is installed)
        ├── lean-toolchain         # Pinned verbatim to Kraken's required Lean 4 release
        ├── lakefile.toml          # Depends only on Kraken's Lean library (no Aeneas dep)
        ├── XlaxiomKraken/
        │   ├── LiftedX64.lean     # Generated by Kraken from x86-64 .o
        │   ├── LiftedArm64.lean   # Generated by Kraken from AArch64 .o
        │   ├── Spec.lean          # Shared RFC 6962 mathematical spec
        │   └── Proofs.lean        # Soundness, determinism, and no-fault theorems
        └── XlaxiomKraken.lean
```

Together, `verification/aeneas/` (source-level Rust MIR -> Lean 4) and `verification/kraken/` (machine-code x64/AArch64 -> Lean 4) close the end-to-end verification loop for `xlaxiom-receipt::merkle_verify::compute_rfc6962_path` without trusting LLVM's codegen.
