// SPDX-License-Identifier: Apache-2.0

//! Clean-context Challenger adversarial falsification suite for `xlaxiom-pjrt-abi`.
//!
//! Exercises three failure surfaces across the PJRT C-ABI, `SramArena`, and StableHLO/Shardy
//! compilation boundaries:
//! 1. Malformed / non-UTF8 / cyclic / non-dominating / overflowing-shape / bad-Shardy IR.
//! 2. Off-by-1, alignment-padding, and cumulative SRAM OOM exhaustion.
//! 3. Invalid ABI pointers (null, `wrapping_byte_add(1)`, truncated `struct_size`), dimension
//!    overflow, overlapping buffers/pointer lists, fail-closed accelerators, and FFI panic unwind.

#![deny(unsafe_op_in_unsafe_fn)]

use core::mem::{align_of, size_of};

#[cfg(all(feature = "std", not(miri)))]
use xlaxiom_pjrt_abi::entrypoints::xlaxiom_pjrt_panic_firewall_probe;
use xlaxiom_pjrt_abi::entrypoints::{
    xlaxiom_pjrt_buffer_destroy, xlaxiom_pjrt_buffer_from_host, xlaxiom_pjrt_buffer_to_host,
    xlaxiom_pjrt_client_create, xlaxiom_pjrt_client_destroy, xlaxiom_pjrt_executable_destroy,
    xlaxiom_pjrt_executable_execute, xlaxiom_pjrt_executable_receipt_digest,
    xlaxiom_pjrt_program_compile,
};
#[cfg(all(feature = "std", not(miri)))]
use xlaxiom_pjrt_abi::ffi_firewall;
use xlaxiom_pjrt_abi::{
    PJRT_Buffer, PJRT_Buffer_FromHostBuffer_Args, PJRT_Buffer_ToHostBuffer_Args, PJRT_Buffer_Type,
    PJRT_Client, PJRT_Client_Create_Args, PJRT_Error_Code, PJRT_Executable_Receipt_Args,
    PJRT_LoadedExecutable, PJRT_LoadedExecutable_Execute_Args, PJRT_Platform_Kind,
    PJRT_Program_Compile_Args, SafePjrtClient, SramArena,
};

#[repr(C, align(64))]
struct Aligned64<const N: usize>([u8; N]);

#[cfg(feature = "std")]
const VALID_F32_ADD_MLIR: &str = "\
module @challenger_valid {
  func.func @main(%arg0: tensor<2x2xf32>) -> tensor<2x2xf32> {
    %v0 = stablehlo.constant dense<1.000000e+00> : tensor<2x2xf32>
    %v1 = stablehlo.add %arg0, %v0 : tensor<2x2xf32>
    return %v1 : tensor<2x2xf32>
  }
}
";

#[cfg(feature = "std")]
struct RawClientGuard(*mut PJRT_Client);

#[cfg(feature = "std")]
impl Drop for RawClientGuard {
    fn drop(&mut self) {
        if !self.0.is_null() {
            // SAFETY: `self.0` was created by `xlaxiom_pjrt_client_create` and is destroyed once.
            let _ = unsafe { xlaxiom_pjrt_client_destroy(self.0) };
            self.0 = core::ptr::null_mut();
        }
    }
}

#[cfg(feature = "std")]
#[test]
fn surface1_malformed_and_adversarial_ir_rejected_cleanly() {
    let mut cli_args = PJRT_Client_Create_Args::new(PJRT_Platform_Kind::Cpu);
    // SAFETY: `cli_args` is an initialized stack struct.
    assert_eq!(
        unsafe { xlaxiom_pjrt_client_create(&mut cli_args) },
        PJRT_Error_Code::Ok
    );
    let client_guard = RawClientGuard(cli_args.client);

    let compile_bytes = |bytes: &[u8]| -> PJRT_Error_Code {
        let mut comp_args = PJRT_Program_Compile_Args::new(client_guard.0, bytes);
        // SAFETY: `comp_args` points to a live client and readable `bytes` slice.
        let code = unsafe { xlaxiom_pjrt_program_compile(&mut comp_args) };
        if code == PJRT_Error_Code::Ok {
            // SAFETY: Destroy unexpectedly succeeded executable so no memory leaks.
            unsafe {
                let _ = xlaxiom_pjrt_executable_destroy(comp_args.executable);
            }
        } else {
            assert!(comp_args.executable.is_null());
        }
        code
    };

    // 1a. Non-UTF8 byte sequences.
    assert_eq!(
        compile_bytes(&[0xff, 0xfe, 0xfd]),
        PJRT_Error_Code::InvalidArgument
    );
    assert_eq!(
        compile_bytes(&[0xc3, 0x28]),
        PJRT_Error_Code::InvalidArgument
    );
    assert_eq!(
        compile_bytes(&[0xe2, 0x82]),
        PJRT_Error_Code::InvalidArgument
    );
    assert_eq!(
        compile_bytes(
            b"module @m { func.func @main() -> tensor<f32> { return \xff : tensor<f32> } }"
        ),
        PJRT_Error_Code::InvalidArgument
    );

    // 1b. Empty, whitespace-only, and comment-only program payloads.
    assert_eq!(compile_bytes(b""), PJRT_Error_Code::InvalidArgument);
    assert_eq!(
        compile_bytes(b"   \n\t  "),
        PJRT_Error_Code::InvalidArgument
    );
    assert_eq!(
        compile_bytes(b"// comment only\n"),
        PJRT_Error_Code::InvalidArgument
    );

    // 1c. Cyclic, self-referential, duplicate, and forward SSA references.
    let self_cycle = b"\
module @self_cycle {
  func.func @main(%arg0: tensor<2xf32>) -> tensor<2xf32> {
    %v0 = stablehlo.negate %v0 : tensor<2xf32>
    return %v0 : tensor<2xf32>
  }
}";
    assert_eq!(compile_bytes(self_cycle), PJRT_Error_Code::InvalidArgument);

    let mutual_cycle = b"\
module @mutual_cycle {
  func.func @main(%arg0: tensor<2xf32>) -> tensor<2xf32> {
    %v0 = stablehlo.add %v1, %arg0 : tensor<2xf32>
    %v1 = stablehlo.negate %v0 : tensor<2xf32>
    return %v1 : tensor<2xf32>
  }
}";
    assert_eq!(
        compile_bytes(mutual_cycle),
        PJRT_Error_Code::InvalidArgument
    );

    let forward_ref = b"\
module @forward_ref {
  func.func @main(%arg0: tensor<2xf32>) -> tensor<2xf32> {
    %v0 = stablehlo.negate %v1 : tensor<2xf32>
    %v1 = stablehlo.constant dense<1.0> : tensor<2xf32>
    return %v0 : tensor<2xf32>
  }
}";
    assert_eq!(compile_bytes(forward_ref), PJRT_Error_Code::InvalidArgument);

    let duplicate_ssa = b"\
module @dup_ssa {
  func.func @main(%arg0: tensor<2xf32>) -> tensor<2xf32> {
    %v0 = stablehlo.negate %arg0 : tensor<2xf32>
    %v0 = stablehlo.abs %arg0 : tensor<2xf32>
    return %v0 : tensor<2xf32>
  }
}";
    assert_eq!(
        compile_bytes(duplicate_ssa),
        PJRT_Error_Code::InvalidArgument
    );

    // 1d. Non-dominating / undeclared operands and return SSAs.
    let undeclared_operand = b"\
module @undecl_op {
  func.func @main(%arg0: tensor<2xf32>) -> tensor<2xf32> {
    %v0 = stablehlo.negate %ghost : tensor<2xf32>
    return %v0 : tensor<2xf32>
  }
}";
    assert_eq!(
        compile_bytes(undeclared_operand),
        PJRT_Error_Code::InvalidArgument
    );

    let undeclared_return = b"\
module @undecl_ret {
  func.func @main(%arg0: tensor<2xf32>) -> tensor<2xf32> {
    %v0 = stablehlo.negate %arg0 : tensor<2xf32>
    return %missing : tensor<2xf32>
  }
}";
    assert_eq!(
        compile_bytes(undeclared_return),
        PJRT_Error_Code::InvalidArgument
    );

    // 1e. Overflowing shape dimensions, byte-len overflow, zero dims, rank > 8, rank mismatch.
    let elem_overflow = b"\
module @elem_overflow {
  func.func @main(%arg0: tensor<18446744073709551615x2xf32>) -> tensor<18446744073709551615x2xf32> {
    return %arg0 : tensor<18446744073709551615x2xf32>
  }
}";
    assert_eq!(
        compile_bytes(elem_overflow),
        PJRT_Error_Code::InvalidArgument
    );

    let byte_overflow = b"\
module @byte_overflow {
  func.func @main(%arg0: tensor<4611686018427387904xf32>) -> tensor<4611686018427387904xf32> {
    return %arg0 : tensor<4611686018427387904xf32>
  }
}";
    assert_eq!(
        compile_bytes(byte_overflow),
        PJRT_Error_Code::InvalidArgument
    );

    let huge_splat_constant = b"\
module @huge_splat {
  func.func @main() -> tensor<1073741824x1073741824xf32> {
    %v0 = stablehlo.constant dense<1.0> : tensor<1073741824x1073741824xf32>
    return %v0 : tensor<1073741824x1073741824xf32>
  }
}";
    assert_eq!(
        compile_bytes(huge_splat_constant),
        PJRT_Error_Code::InvalidArgument
    );

    let zero_dim = b"\
module @zero_dim {
  func.func @main(%arg0: tensor<2x0xf32>) -> tensor<2x0xf32> {
    return %arg0 : tensor<2x0xf32>
  }
}";
    assert_eq!(compile_bytes(zero_dim), PJRT_Error_Code::InvalidArgument);

    let rank_9 = b"\
module @rank9 {
  func.func @main(%arg0: tensor<1x1x1x1x1x1x1x1x1xf32>) -> tensor<1x1x1x1x1x1x1x1x1xf32> {
    %v0 = stablehlo.negate %arg0 : tensor<1x1x1x1x1x1x1x1x1xf32>
    return %v0 : tensor<1x1x1x1x1x1x1x1x1xf32>
  }
}";
    assert_eq!(compile_bytes(rank_9), PJRT_Error_Code::InvalidArgument);

    let rank_mismatch = b"\
module @rank_mismatch {
  func.func @main(%arg0: tensor<4xf32>) -> tensor<2x2xf32> {
    %v0 = stablehlo.negate %arg0 : tensor<2x2xf32>
    return %v0 : tensor<2x2xf32>
  }
}";
    assert_eq!(
        compile_bytes(rank_mismatch),
        PJRT_Error_Code::InvalidArgument
    );

    let bad_transpose = b"\
module @bad_transpose {
  func.func @main(%arg0: tensor<2x3xf32>) -> tensor<3x2xf32> {
    %v0 = stablehlo.transpose %arg0, dims = [0, 0] : (tensor<2x3xf32>) -> tensor<3x2xf32>
    return %v0 : tensor<3x2xf32>
  }
}";
    assert_eq!(
        compile_bytes(bad_transpose),
        PJRT_Error_Code::InvalidArgument
    );

    // 1f. Shardy mesh divisibility, rank, axis exclusivity, and zero-size axis violations.
    let bad_divisibility = b"\
module @bad_sdy_div {
  sdy.mesh @mesh = <[\"x\"=4]>
  func.func @main(%arg0: tensor<6xf32> {sdy.sharding = #sdy.sharding<@mesh, [{\"x\"}]>}) -> tensor<6xf32> {
    return %arg0 : tensor<6xf32>
  }
}";
    assert_eq!(
        compile_bytes(bad_divisibility),
        PJRT_Error_Code::InvalidArgument
    );

    let bad_multi_axis_div = b"\
module @bad_sdy_multi {
  sdy.mesh @mesh = <[\"x\"=2, \"y\"=3]>
  func.func @main(%arg0: tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{\"x\", \"y\"}]>}) -> tensor<4xf32> {
    return %arg0 : tensor<4xf32>
  }
}";
    assert_eq!(
        compile_bytes(bad_multi_axis_div),
        PJRT_Error_Code::InvalidArgument
    );

    let bad_sdy_rank = b"\
module @bad_sdy_rank {
  sdy.mesh @mesh = <[\"x\"=2]>
  func.func @main(%arg0: tensor<2x2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{\"x\"}]>}) -> tensor<2x2xf32> {
    return %arg0 : tensor<2x2xf32>
  }
}";
    assert_eq!(
        compile_bytes(bad_sdy_rank),
        PJRT_Error_Code::InvalidArgument
    );

    let bad_zero_axis = b"\
module @bad_zero_axis {
  sdy.mesh @mesh = <[\"x\"=0]>
  func.func @main(%arg0: tensor<4xf32>) -> tensor<4xf32> {
    return %arg0 : tensor<4xf32>
  }
}";
    assert_eq!(
        compile_bytes(bad_zero_axis),
        PJRT_Error_Code::InvalidArgument
    );

    let duplicate_sharding_axis = b"\
module @dup_sdy_axis {
  sdy.mesh @mesh = <[\"x\"=2]>
  func.func @main(%arg0: tensor<2x2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{\"x\"}, {\"x\"}]>}) -> tensor<2x2xf32> {
    return %arg0 : tensor<2x2xf32>
  }
}";
    assert_eq!(
        compile_bytes(duplicate_sharding_axis),
        PJRT_Error_Code::InvalidArgument
    );

    drop(client_guard);
}

#[test]
fn surface2_sram_arena_off_by_one_alignment_and_cumulative_oom() {
    // 2a. Off-by-1 byte capacity exhaustion on SramArena.
    let mut backing64 = Aligned64([0x55u8; 64]);
    let mut arena = SramArena::new(&mut backing64.0);
    assert_eq!(
        arena.alloc_aligned(65, 1),
        Err(PJRT_Error_Code::ResourceExhausted)
    );
    assert_eq!(arena.used_bytes(), 0);
    assert_eq!(arena.peak_bytes(), 0);
    assert_eq!(arena.alloc_count(), 0);

    assert!(arena.alloc_aligned(64, 1).is_ok());
    assert_eq!(arena.remaining_bytes(), 0);
    assert_eq!(
        arena.alloc_aligned(1, 1),
        Err(PJRT_Error_Code::ResourceExhausted)
    );
    assert_eq!(arena.alloc_count(), 1);
    assert_eq!(arena.peak_bytes(), 64);

    // 2b. Alignment-padding exhaustion: small odd alloc + 16-byte aligned alloc exceeding budget.
    let mut backing32 = Aligned64([0u8; 32]);
    let mut pad_arena = SramArena::new(&mut backing32.0);
    assert!(pad_arena.alloc_aligned(1, 1).is_ok());
    // Consumes 15 bytes padding + 16 bytes payload = exact 32 bytes.
    assert!(pad_arena.alloc_aligned(16, 16).is_ok());
    assert_eq!(pad_arena.remaining_bytes(), 0);
    pad_arena.reset();
    assert_eq!(pad_arena.peak_bytes(), 32);

    // 17 bytes used -> 15 bytes remaining, but 16-byte aligned 1-byte alloc needs pad=15 + 1 = 33 > 32.
    assert!(pad_arena.alloc_aligned(17, 1).is_ok());
    assert_eq!(pad_arena.remaining_bytes(), 15);
    assert_eq!(
        pad_arena.alloc_aligned(1, 16),
        Err(PJRT_Error_Code::ResourceExhausted)
    );
    assert_eq!(pad_arena.used_bytes(), 17);
    assert_eq!(pad_arena.alloc_count(), 1);
    assert_eq!(pad_arena.peak_bytes(), 32);

    // 2c. Odd-aligned backing slice (`&mut aligned[1..33]`, len 32 at base + 1).
    let mut unaligned_storage = Aligned64([0u8; 64]);
    let mut odd_arena = SramArena::new(&mut unaligned_storage.0[1..33]);
    // 15 bytes initial alignment pad + 32 bytes payload = 47 > 32 -> ResourceExhausted.
    assert_eq!(
        odd_arena.alloc_aligned(32, 16),
        Err(PJRT_Error_Code::ResourceExhausted)
    );
    assert!(odd_arena.alloc_aligned(1, 1).is_ok());
    // Now at base+2; pad to 16-byte boundary is 14 -> start=15, end=31 <= 32.
    assert!(odd_arena.alloc_aligned(16, 16).is_ok());
    assert_eq!(odd_arena.remaining_bytes(), 1);
    assert_eq!(
        odd_arena.alloc_aligned(2, 16),
        Err(PJRT_Error_Code::ResourceExhausted)
    );

    // 2d. Multi-allocation cumulative exhaustion via alloc_slice_zeroed.
    let mut cum_storage = Aligned64([0u8; 64]);
    let mut cum_arena = SramArena::new(&mut cum_storage.0);
    for _ in 0..4 {
        assert!(cum_arena.alloc_slice_zeroed::<f32>(4).is_ok());
    }
    assert_eq!(cum_arena.remaining_bytes(), 0);
    assert_eq!(cum_arena.alloc_count(), 4);
    assert_eq!(
        cum_arena.alloc_slice_zeroed::<u8>(1),
        Err(PJRT_Error_Code::ResourceExhausted)
    );
    assert_eq!(cum_arena.alloc_count(), 4);
}

#[test]
fn surface2_pjrt_sram_client_and_buffer_cumulative_oom() {
    let client_sz = size_of::<PJRT_Client>();
    let client_align = align_of::<PJRT_Client>();
    let buf_sz = size_of::<PJRT_Buffer>();

    // Off-by-1 byte below PJRT_Client size fails closed.
    let mut short_backing = Aligned64([0u8; 256]);
    let mut short_args = PJRT_Client_Create_Args::with_sram(
        PJRT_Platform_Kind::Cpu,
        &mut short_backing.0[..client_sz - 1],
    );
    // SAFETY: Stack args and backing slice are valid.
    assert_eq!(
        unsafe { xlaxiom_pjrt_client_create(&mut short_args) },
        PJRT_Error_Code::ResourceExhausted
    );

    // Odd-aligned slice of exact PJRT_Client size fails due to alignment padding.
    if client_align > 1 {
        let mut odd_args = PJRT_Client_Create_Args::with_sram(
            PJRT_Platform_Kind::Cpu,
            &mut short_backing.0[1..1 + client_sz],
        );
        // SAFETY: Stack args and backing slice are valid.
        assert_eq!(
            unsafe { xlaxiom_pjrt_client_create(&mut odd_args) },
            PJRT_Error_Code::ResourceExhausted
        );
    }

    // Exact PJRT_Client size leaves 0 bytes for buffers -> buffer_from_host returns ResourceExhausted.
    let mut exact_args = PJRT_Client_Create_Args::with_sram(
        PJRT_Platform_Kind::Cpu,
        &mut short_backing.0[..client_sz],
    );
    // SAFETY: Stack args and backing slice are valid.
    assert_eq!(
        unsafe { xlaxiom_pjrt_client_create(&mut exact_args) },
        PJRT_Error_Code::Ok
    );
    let scalar_val = [1.0_f32];
    let mut zero_cap_buf_args = PJRT_Buffer_FromHostBuffer_Args {
        struct_size: size_of::<PJRT_Buffer_FromHostBuffer_Args>(),
        client: exact_args.client,
        data: scalar_val.as_ptr().cast::<u8>(),
        buffer_type: PJRT_Buffer_Type::F32 as u32,
        dims: core::ptr::null(),
        num_dims: 0,
        buffer: core::ptr::null_mut(),
    };
    // SAFETY: `exact_args.client` is live and `scalar_val` is valid aligned host memory.
    assert_eq!(
        unsafe { xlaxiom_pjrt_buffer_from_host(&mut zero_cap_buf_args) },
        PJRT_Error_Code::ResourceExhausted
    );
    // SAFETY: Destroy zero-capacity SRAM client in place.
    assert_eq!(
        unsafe { xlaxiom_pjrt_client_destroy(exact_args.client) },
        PJRT_Error_Code::Ok
    );

    // Cumulative multi-buffer exhaustion where 3rd buffer fits header (`PJRT_Buffer`) but runs out
    // by 1 byte on its payload (`16` bytes), verifying atomic rollback of client arena counters.
    let mut pool = Aligned64([0u8; 4096]);
    let probe_len = client_sz + 2 * (buf_sz + 64);
    let mut probe_args =
        PJRT_Client_Create_Args::with_sram(PJRT_Platform_Kind::Cpu, &mut pool.0[..probe_len]);
    // SAFETY: Stack args and SRAM slice are valid.
    assert_eq!(
        unsafe { xlaxiom_pjrt_client_create(&mut probe_args) },
        PJRT_Error_Code::Ok
    );
    let dims = [4usize];
    let host_vals = [1.0_f32, 2.0, 3.0, 4.0];
    let mut b1_args = PJRT_Buffer_FromHostBuffer_Args {
        struct_size: size_of::<PJRT_Buffer_FromHostBuffer_Args>(),
        client: probe_args.client,
        data: host_vals.as_ptr().cast::<u8>(),
        buffer_type: PJRT_Buffer_Type::F32 as u32,
        dims: dims.as_ptr(),
        num_dims: dims.len(),
        buffer: core::ptr::null_mut(),
    };
    // SAFETY: Valid host buffer and SRAM client.
    assert_eq!(
        unsafe { xlaxiom_pjrt_buffer_from_host(&mut b1_args) },
        PJRT_Error_Code::Ok
    );
    let mut b2_args = PJRT_Buffer_FromHostBuffer_Args {
        struct_size: size_of::<PJRT_Buffer_FromHostBuffer_Args>(),
        client: probe_args.client,
        data: host_vals.as_ptr().cast::<u8>(),
        buffer_type: PJRT_Buffer_Type::F32 as u32,
        dims: dims.as_ptr(),
        num_dims: dims.len(),
        buffer: core::ptr::null_mut(),
    };
    // SAFETY: Valid host buffer and SRAM client.
    assert_eq!(
        unsafe { xlaxiom_pjrt_buffer_from_host(&mut b2_args) },
        PJRT_Error_Code::Ok
    );
    // Exact bytes used for client + 2 buffers; add enough for 3rd header + 15 payload bytes (1 short of 16).
    // SAFETY: `probe_args.client` is a valid live `PJRT_Client`.
    let used_for_two = unsafe { (*probe_args.client).sram_used_bytes() };
    // SAFETY: Destroy probe buffers and client before creating tight-budget test.
    unsafe {
        assert_eq!(
            xlaxiom_pjrt_buffer_destroy(b1_args.buffer),
            PJRT_Error_Code::Ok
        );
        assert_eq!(
            xlaxiom_pjrt_buffer_destroy(b2_args.buffer),
            PJRT_Error_Code::Ok
        );
        assert_eq!(
            xlaxiom_pjrt_client_destroy(probe_args.client),
            PJRT_Error_Code::Ok
        );
    }

    let tight_budget = used_for_two + buf_sz + 15;
    let mut tight_args =
        PJRT_Client_Create_Args::with_sram(PJRT_Platform_Kind::Cpu, &mut pool.0[..tight_budget]);
    // SAFETY: Stack args and tight SRAM slice are valid.
    assert_eq!(
        unsafe { xlaxiom_pjrt_client_create(&mut tight_args) },
        PJRT_Error_Code::Ok
    );
    let mut t1 = PJRT_Buffer_FromHostBuffer_Args {
        struct_size: size_of::<PJRT_Buffer_FromHostBuffer_Args>(),
        client: tight_args.client,
        data: host_vals.as_ptr().cast::<u8>(),
        buffer_type: PJRT_Buffer_Type::F32 as u32,
        dims: dims.as_ptr(),
        num_dims: dims.len(),
        buffer: core::ptr::null_mut(),
    };
    let mut t2 = PJRT_Buffer_FromHostBuffer_Args {
        struct_size: size_of::<PJRT_Buffer_FromHostBuffer_Args>(),
        client: tight_args.client,
        data: host_vals.as_ptr().cast::<u8>(),
        buffer_type: PJRT_Buffer_Type::F32 as u32,
        dims: dims.as_ptr(),
        num_dims: dims.len(),
        buffer: core::ptr::null_mut(),
    };
    let mut t3 = PJRT_Buffer_FromHostBuffer_Args {
        struct_size: size_of::<PJRT_Buffer_FromHostBuffer_Args>(),
        client: tight_args.client,
        data: host_vals.as_ptr().cast::<u8>(),
        buffer_type: PJRT_Buffer_Type::F32 as u32,
        dims: dims.as_ptr(),
        num_dims: dims.len(),
        buffer: core::ptr::null_mut(),
    };
    // SAFETY: Valid client and host buffer arguments.
    unsafe {
        assert_eq!(xlaxiom_pjrt_buffer_from_host(&mut t1), PJRT_Error_Code::Ok);
        assert_eq!(xlaxiom_pjrt_buffer_from_host(&mut t2), PJRT_Error_Code::Ok);
        let used_before = (*tight_args.client).sram_used_bytes();
        let allocs_before = (*tight_args.client).sram_alloc_count();
        assert_eq!(
            xlaxiom_pjrt_buffer_from_host(&mut t3),
            PJRT_Error_Code::ResourceExhausted
        );
        assert!(t3.buffer.is_null());
        assert_eq!((*tight_args.client).sram_used_bytes(), used_before);
        assert_eq!((*tight_args.client).sram_alloc_count(), allocs_before);

        assert_eq!(xlaxiom_pjrt_buffer_destroy(t1.buffer), PJRT_Error_Code::Ok);
        assert_eq!(xlaxiom_pjrt_buffer_destroy(t2.buffer), PJRT_Error_Code::Ok);
        assert_eq!(
            xlaxiom_pjrt_client_destroy(tight_args.client),
            PJRT_Error_Code::Ok
        );
    }
}

#[cfg(feature = "std")]
#[test]
fn surface2_pjrt_execute_off_by_one_sram_budget_exhaustion() {
    let mut client = SafePjrtClient::new_cpu_heap().expect("heap CPU client");
    let exec = client
        .compile(VALID_F32_ADD_MLIR.as_bytes())
        .expect("compile succeeds");
    let input = [1.0_f32, 2.0, 3.0, 4.0];
    let mut out = [0.0_f32; 4];

    let mut generous_sram = Aligned64([0u8; 4096]);
    let metrics = client
        .execute_single_f32_in_sram(&exec, &input, &[2, 2], &mut out, &mut generous_sram.0)
        .expect("generous SRAM execution succeeds");
    let exact_needed = metrics.peak_sram_bytes;
    assert!(exact_needed > 0);
    assert_eq!(out, [2.0_f32, 3.0, 4.0, 5.0]);

    // Explicit scratch SRAM 1 byte short of exact peak returns ResourceExhausted.
    let mut short_sram = Aligned64([0u8; 4096]);
    let err = client
        .execute_single_f32_in_sram(
            &exec,
            &input,
            &[2, 2],
            &mut out,
            &mut short_sram.0[..exact_needed - 1],
        )
        .unwrap_err();
    assert_eq!(err, PJRT_Error_Code::ResourceExhausted);

    // Exact byte budget succeeds cleanly.
    let mut exact_sram = Aligned64([0u8; 4096]);
    let ok_metrics = client
        .execute_single_f32_in_sram(
            &exec,
            &input,
            &[2, 2],
            &mut out,
            &mut exact_sram.0[..exact_needed],
        )
        .expect("exact SRAM budget succeeds");
    assert_eq!(ok_metrics.peak_sram_bytes, exact_needed);

    // Client-arena SRAM exhaustion rolls back client arena cursor/alloc count cleanly.
    let client_budget = size_of::<PJRT_Client>() + size_of::<PJRT_Buffer>() + 16 + exact_needed - 1;
    let mut client_sram = Aligned64([0u8; 4096]);
    let mut sram_cli_args = PJRT_Client_Create_Args::with_sram(
        PJRT_Platform_Kind::Cpu,
        &mut client_sram.0[..client_budget],
    );
    // SAFETY: Stack args and backing slice are valid.
    assert_eq!(
        unsafe { xlaxiom_pjrt_client_create(&mut sram_cli_args) },
        PJRT_Error_Code::Ok
    );
    let mut comp_cli_args = PJRT_Client_Create_Args::new(PJRT_Platform_Kind::Cpu);
    // SAFETY: Stack args valid.
    assert_eq!(
        unsafe { xlaxiom_pjrt_client_create(&mut comp_cli_args) },
        PJRT_Error_Code::Ok
    );
    let mut comp_args =
        PJRT_Program_Compile_Args::new(comp_cli_args.client, VALID_F32_ADD_MLIR.as_bytes());
    // SAFETY: Stack args and live compile client valid.
    assert_eq!(
        unsafe { xlaxiom_pjrt_program_compile(&mut comp_args) },
        PJRT_Error_Code::Ok
    );
    let dims = [2usize, 2];
    let mut in_buf_args = PJRT_Buffer_FromHostBuffer_Args {
        struct_size: size_of::<PJRT_Buffer_FromHostBuffer_Args>(),
        client: sram_cli_args.client,
        data: input.as_ptr().cast::<u8>(),
        buffer_type: PJRT_Buffer_Type::F32 as u32,
        dims: dims.as_ptr(),
        num_dims: dims.len(),
        buffer: core::ptr::null_mut(),
    };
    // SAFETY: Valid host buffer and SRAM client.
    assert_eq!(
        unsafe { xlaxiom_pjrt_buffer_from_host(&mut in_buf_args) },
        PJRT_Error_Code::Ok
    );

    // SAFETY: `sram_cli_args.client` is a valid live `PJRT_Client`.
    let used_before = unsafe { (*sram_cli_args.client).sram_used_bytes() };
    // SAFETY: `sram_cli_args.client` is a valid live `PJRT_Client`.
    let allocs_before = unsafe { (*sram_cli_args.client).sram_alloc_count() };
    let arg_list: [*const PJRT_Buffer; 1] = [in_buf_args.buffer];
    let mut out_list: [*mut PJRT_Buffer; 1] = [core::ptr::null_mut()];
    let mut exec_args = PJRT_LoadedExecutable_Execute_Args {
        struct_size: size_of::<PJRT_LoadedExecutable_Execute_Args>(),
        client: sram_cli_args.client,
        executable: comp_args.executable,
        argument_lists: arg_list.as_ptr(),
        num_args: 1,
        output_lists: out_list.as_mut_ptr(),
        num_outputs: 1,
        sram_buffer: core::ptr::null_mut(),
        sram_size: 0,
        peak_sram_bytes: 0,
        sram_alloc_count: 0,
    };
    // SAFETY: All pointers reference valid stack/SRAM state.
    assert_eq!(
        unsafe { xlaxiom_pjrt_executable_execute(&mut exec_args) },
        PJRT_Error_Code::ResourceExhausted
    );
    // SAFETY: `sram_cli_args.client` remains valid after failed execute.
    unsafe {
        assert_eq!((*sram_cli_args.client).sram_used_bytes(), used_before);
        assert_eq!((*sram_cli_args.client).sram_alloc_count(), allocs_before);
        assert_eq!(
            xlaxiom_pjrt_buffer_destroy(in_buf_args.buffer),
            PJRT_Error_Code::Ok
        );
        assert_eq!(
            xlaxiom_pjrt_client_destroy(sram_cli_args.client),
            PJRT_Error_Code::Ok
        );
        assert_eq!(
            xlaxiom_pjrt_executable_destroy(comp_args.executable),
            PJRT_Error_Code::Ok
        );
        assert_eq!(
            xlaxiom_pjrt_client_destroy(comp_cli_args.client),
            PJRT_Error_Code::Ok
        );
    }
}

#[test]
fn surface3_invalid_abi_pointers_misalignment_truncation_overlap_and_fail_closed() {
    // 3a. Fail-closed hardware placement on raw C ABI (both heap and SRAM) + SafePjrtClient.
    let mut dummy_sram = Aligned64([0u8; 512]);
    for platform in [
        PJRT_Platform_Kind::Cuda,
        PJRT_Platform_Kind::Tpu,
        PJRT_Platform_Kind::Rocm,
    ] {
        assert_eq!(
            SafePjrtClient::try_platform(platform).unwrap_err(),
            PJRT_Error_Code::Unavailable
        );
        let mut raw_heap = PJRT_Client_Create_Args::new(platform);
        let mut raw_sram = PJRT_Client_Create_Args::with_sram(platform, &mut dummy_sram.0);
        // SAFETY: Valid stack arg structs.
        unsafe {
            assert_eq!(
                xlaxiom_pjrt_client_create(&mut raw_heap),
                PJRT_Error_Code::Unavailable
            );
            assert!(raw_heap.client.is_null());
            assert_eq!(
                xlaxiom_pjrt_client_create(&mut raw_sram),
                PJRT_Error_Code::Unavailable
            );
            assert!(raw_sram.client.is_null());
        }
    }

    // 3b. Null pointers across every entrypoint.
    // SAFETY: Null pointers are rejected before dereference across every entrypoint.
    unsafe {
        assert_eq!(
            xlaxiom_pjrt_client_create(core::ptr::null_mut()),
            PJRT_Error_Code::InvalidArgument
        );
        assert_eq!(
            xlaxiom_pjrt_client_destroy(core::ptr::null_mut()),
            PJRT_Error_Code::InvalidArgument
        );
        assert_eq!(
            xlaxiom_pjrt_buffer_from_host(core::ptr::null_mut()),
            PJRT_Error_Code::InvalidArgument
        );
        assert_eq!(
            xlaxiom_pjrt_buffer_to_host(core::ptr::null_mut()),
            PJRT_Error_Code::InvalidArgument
        );
        assert_eq!(
            xlaxiom_pjrt_buffer_destroy(core::ptr::null_mut()),
            PJRT_Error_Code::InvalidArgument
        );
        assert_eq!(
            xlaxiom_pjrt_program_compile(core::ptr::null_mut()),
            PJRT_Error_Code::InvalidArgument
        );
        assert_eq!(
            xlaxiom_pjrt_executable_receipt_digest(core::ptr::null_mut()),
            PJRT_Error_Code::InvalidArgument
        );
        assert_eq!(
            xlaxiom_pjrt_executable_execute(core::ptr::null_mut()),
            PJRT_Error_Code::InvalidArgument
        );
        assert_eq!(
            xlaxiom_pjrt_executable_destroy(core::ptr::null_mut()),
            PJRT_Error_Code::InvalidArgument
        );
    }

    // 3c. `wrapping_byte_add(1)` misaligned args structs across every entrypoint.
    let mut raw_words = [0usize; 32];
    let misaligned_base = raw_words.as_mut_ptr().cast::<u8>().wrapping_byte_add(1);
    // SAFETY: `misaligned_base` lies within `raw_words` and every entrypoint rejects
    // misaligned pointers prior to any read or write.
    unsafe {
        assert_eq!(
            xlaxiom_pjrt_client_create(misaligned_base.cast::<PJRT_Client_Create_Args>()),
            PJRT_Error_Code::InvalidArgument
        );
        assert_eq!(
            xlaxiom_pjrt_client_destroy(misaligned_base.cast::<PJRT_Client>()),
            PJRT_Error_Code::InvalidArgument
        );
        assert_eq!(
            xlaxiom_pjrt_buffer_from_host(
                misaligned_base.cast::<PJRT_Buffer_FromHostBuffer_Args>()
            ),
            PJRT_Error_Code::InvalidArgument
        );
        assert_eq!(
            xlaxiom_pjrt_buffer_to_host(misaligned_base.cast::<PJRT_Buffer_ToHostBuffer_Args>()),
            PJRT_Error_Code::InvalidArgument
        );
        assert_eq!(
            xlaxiom_pjrt_buffer_destroy(misaligned_base.cast::<PJRT_Buffer>()),
            PJRT_Error_Code::InvalidArgument
        );
        assert_eq!(
            xlaxiom_pjrt_program_compile(misaligned_base.cast::<PJRT_Program_Compile_Args>()),
            PJRT_Error_Code::InvalidArgument
        );
        assert_eq!(
            xlaxiom_pjrt_executable_receipt_digest(
                misaligned_base.cast::<PJRT_Executable_Receipt_Args>()
            ),
            PJRT_Error_Code::InvalidArgument
        );
        assert_eq!(
            xlaxiom_pjrt_executable_execute(
                misaligned_base.cast::<PJRT_LoadedExecutable_Execute_Args>()
            ),
            PJRT_Error_Code::InvalidArgument
        );
        assert_eq!(
            xlaxiom_pjrt_executable_destroy(misaligned_base.cast::<PJRT_LoadedExecutable>()),
            PJRT_Error_Code::InvalidArgument
        );
    }

    // 3d. Literal truncated 1-word `struct_size = size_of::<T>() - 1` across every entrypoint.
    macro_rules! check_truncated_1word {
        ($ty:ty, $fn_call:expr) => {{
            let mut word = [size_of::<$ty>() - 1];
            let ptr = word.as_mut_ptr().cast::<$ty>();
            // SAFETY: `ptr` points to a readable 1-word `struct_size` header; validator rejects
            // `actual < size_of::<$ty>()` before forming `&mut $ty`.
            assert_eq!(unsafe { $fn_call(ptr) }, PJRT_Error_Code::InvalidArgument);
        }};
    }
    check_truncated_1word!(PJRT_Client_Create_Args, xlaxiom_pjrt_client_create);
    check_truncated_1word!(PJRT_Client, xlaxiom_pjrt_client_destroy);
    check_truncated_1word!(
        PJRT_Buffer_FromHostBuffer_Args,
        xlaxiom_pjrt_buffer_from_host
    );
    check_truncated_1word!(PJRT_Buffer_ToHostBuffer_Args, xlaxiom_pjrt_buffer_to_host);
    check_truncated_1word!(PJRT_Buffer, xlaxiom_pjrt_buffer_destroy);
    check_truncated_1word!(PJRT_Program_Compile_Args, xlaxiom_pjrt_program_compile);
    check_truncated_1word!(
        PJRT_Executable_Receipt_Args,
        xlaxiom_pjrt_executable_receipt_digest
    );
    check_truncated_1word!(
        PJRT_LoadedExecutable_Execute_Args,
        xlaxiom_pjrt_executable_execute
    );
    check_truncated_1word!(PJRT_LoadedExecutable, xlaxiom_pjrt_executable_destroy);

    // 3e. Live CPU client for misaligned host `f32` buffers, overflowing dims, and overlaps.
    let mut cli_args = PJRT_Client_Create_Args::new(PJRT_Platform_Kind::Cpu);
    // SAFETY: Valid stack struct.
    assert_eq!(
        unsafe { xlaxiom_pjrt_client_create(&mut cli_args) },
        PJRT_Error_Code::Ok
    );

    let vals = [1.0_f32, 2.0, 3.0, 4.0];
    let dims = [4usize];
    let mut f32_raw = [0u32; 8];
    let unaligned_f32 = f32_raw.as_mut_ptr().cast::<u8>().wrapping_byte_add(1);

    let mut bad_align_from = PJRT_Buffer_FromHostBuffer_Args {
        struct_size: size_of::<PJRT_Buffer_FromHostBuffer_Args>(),
        client: cli_args.client,
        data: unaligned_f32,
        buffer_type: PJRT_Buffer_Type::F32 as u32,
        dims: dims.as_ptr(),
        num_dims: dims.len(),
        buffer: core::ptr::null_mut(),
    };
    // SAFETY: `bad_align_from` references valid buffers; misaligned `data` rejected cleanly.
    assert_eq!(
        unsafe { xlaxiom_pjrt_buffer_from_host(&mut bad_align_from) },
        PJRT_Error_Code::InvalidArgument
    );

    // Misaligned `dims` pointer rejected even when `num_dims == 0`.
    let mut bad_dims_zero = PJRT_Buffer_FromHostBuffer_Args {
        struct_size: size_of::<PJRT_Buffer_FromHostBuffer_Args>(),
        client: cli_args.client,
        data: vals.as_ptr().cast::<u8>(),
        buffer_type: PJRT_Buffer_Type::F32 as u32,
        dims: misaligned_base.cast::<usize>(),
        num_dims: 0,
        buffer: core::ptr::null_mut(),
    };
    // SAFETY: `bad_dims_zero` references valid stack buffers.
    assert_eq!(
        unsafe { xlaxiom_pjrt_buffer_from_host(&mut bad_dims_zero) },
        PJRT_Error_Code::InvalidArgument
    );

    // Overflowing host tensor dimensions (`[usize::MAX, 2]` and `[usize::MAX / 4 + 1]`).
    let overflow_mul = [usize::MAX, 2];
    let mut ov1 = PJRT_Buffer_FromHostBuffer_Args {
        struct_size: size_of::<PJRT_Buffer_FromHostBuffer_Args>(),
        client: cli_args.client,
        data: vals.as_ptr().cast::<u8>(),
        buffer_type: PJRT_Buffer_Type::F32 as u32,
        dims: overflow_mul.as_ptr(),
        num_dims: overflow_mul.len(),
        buffer: core::ptr::null_mut(),
    };
    // SAFETY: Valid stack buffers.
    assert_eq!(
        unsafe { xlaxiom_pjrt_buffer_from_host(&mut ov1) },
        PJRT_Error_Code::InvalidArgument
    );

    let overflow_bytes = [usize::MAX / 4 + 1];
    ov1.dims = overflow_bytes.as_ptr();
    ov1.num_dims = overflow_bytes.len();
    // SAFETY: Valid stack buffers.
    assert_eq!(
        unsafe { xlaxiom_pjrt_buffer_from_host(&mut ov1) },
        PJRT_Error_Code::InvalidArgument
    );

    // Upload valid buffer for readback misalignment & overlap checks.
    let mut ok_from = PJRT_Buffer_FromHostBuffer_Args {
        struct_size: size_of::<PJRT_Buffer_FromHostBuffer_Args>(),
        client: cli_args.client,
        data: vals.as_ptr().cast::<u8>(),
        buffer_type: PJRT_Buffer_Type::F32 as u32,
        dims: dims.as_ptr(),
        num_dims: dims.len(),
        buffer: core::ptr::null_mut(),
    };
    // SAFETY: Valid stack buffers and live client.
    assert_eq!(
        unsafe { xlaxiom_pjrt_buffer_from_host(&mut ok_from) },
        PJRT_Error_Code::Ok
    );

    // Misaligned host readback `dst` pointer (`wrapping_byte_add(1)`).
    let mut bad_align_to = PJRT_Buffer_ToHostBuffer_Args {
        struct_size: size_of::<PJRT_Buffer_ToHostBuffer_Args>(),
        src: ok_from.buffer,
        dst: unaligned_f32,
        dst_size: 16,
    };
    // SAFETY: Valid buffer and stack dst; misaligned `dst` rejected before copy.
    assert_eq!(
        unsafe { xlaxiom_pjrt_buffer_to_host(&mut bad_align_to) },
        PJRT_Error_Code::InvalidArgument
    );

    // Overlapping `src`/`dst` host readback buffer ranges via SRAM buffer whose payload sits
    // immediately after the `PJRT_Buffer` descriptor in `sram_pool`.
    let mut readback_pool = Aligned64([0u8; 2048]);
    let mut rb_cli_args =
        PJRT_Client_Create_Args::with_sram(PJRT_Platform_Kind::Cpu, &mut readback_pool.0);
    // SAFETY: Stack args and backing SRAM slice valid.
    assert_eq!(
        unsafe { xlaxiom_pjrt_client_create(&mut rb_cli_args) },
        PJRT_Error_Code::Ok
    );
    let mut rb_from_args = PJRT_Buffer_FromHostBuffer_Args {
        struct_size: size_of::<PJRT_Buffer_FromHostBuffer_Args>(),
        client: rb_cli_args.client,
        data: vals.as_ptr().cast::<u8>(),
        buffer_type: PJRT_Buffer_Type::F32 as u32,
        dims: dims.as_ptr(),
        num_dims: dims.len(),
        buffer: core::ptr::null_mut(),
    };
    // SAFETY: Valid host buffer and SRAM client.
    assert_eq!(
        unsafe { xlaxiom_pjrt_buffer_from_host(&mut rb_from_args) },
        PJRT_Error_Code::Ok
    );
    // Data payload (`[f32; 4]`) immediately follows `PJRT_Buffer` header in the SRAM bump arena
    // since `align_of::<PJRT_Buffer>() >= align_of::<f32>()`.
    let sram_payload_ptr = rb_from_args
        .buffer
        .cast::<u8>()
        .wrapping_byte_add(size_of::<PJRT_Buffer>());

    let mut overlap_exact = PJRT_Buffer_ToHostBuffer_Args {
        struct_size: size_of::<PJRT_Buffer_ToHostBuffer_Args>(),
        src: rb_from_args.buffer,
        dst: sram_payload_ptr,
        dst_size: 16,
    };
    // SAFETY: Exact `src == dst` overlap rejected before copy.
    assert_eq!(
        unsafe { xlaxiom_pjrt_buffer_to_host(&mut overlap_exact) },
        PJRT_Error_Code::InvalidArgument
    );

    let mut overlap_forward = PJRT_Buffer_ToHostBuffer_Args {
        struct_size: size_of::<PJRT_Buffer_ToHostBuffer_Args>(),
        src: rb_from_args.buffer,
        dst: sram_payload_ptr.wrapping_byte_add(8),
        dst_size: 16,
    };
    // SAFETY: Forward partial overlap `[0..16)` vs `[8..24)` rejected before copy.
    assert_eq!(
        unsafe { xlaxiom_pjrt_buffer_to_host(&mut overlap_forward) },
        PJRT_Error_Code::InvalidArgument
    );

    let mut overlap_backward = PJRT_Buffer_ToHostBuffer_Args {
        struct_size: size_of::<PJRT_Buffer_ToHostBuffer_Args>(),
        src: rb_from_args.buffer,
        dst: sram_payload_ptr.wrapping_sub(8),
        dst_size: 16,
    };
    // SAFETY: Backward partial overlap `[-8..8)` vs `[0..16)` rejected before copy.
    assert_eq!(
        unsafe { xlaxiom_pjrt_buffer_to_host(&mut overlap_backward) },
        PJRT_Error_Code::InvalidArgument
    );

    // Overlapping `from_host.data` inside SRAM client arena rejected.
    let mut overlap_sram_from = PJRT_Buffer_FromHostBuffer_Args {
        struct_size: size_of::<PJRT_Buffer_FromHostBuffer_Args>(),
        client: rb_cli_args.client,
        data: sram_payload_ptr,
        buffer_type: PJRT_Buffer_Type::F32 as u32,
        dims: dims.as_ptr(),
        num_dims: dims.len(),
        buffer: core::ptr::null_mut(),
    };
    // SAFETY: Overlap between `data` and client SRAM arena is rejected cleanly.
    assert_eq!(
        unsafe { xlaxiom_pjrt_buffer_from_host(&mut overlap_sram_from) },
        PJRT_Error_Code::InvalidArgument
    );

    // Overlapping `PJRT_Buffer_ToHostBuffer_Args` and `src.data` inside SRAM (both exact start
    // overlap and partial byte overlap) must fail closed before `copy_nonoverlapping`.
    let mut host_dst_overlap = [0.0_f32; 4];
    let overlap_to_args_ptr = sram_payload_ptr.cast::<PJRT_Buffer_ToHostBuffer_Args>();
    let partial_to_args_ptr = sram_payload_ptr
        .wrapping_byte_add(align_of::<PJRT_Buffer_ToHostBuffer_Args>())
        .cast::<PJRT_Buffer_ToHostBuffer_Args>();
    // SAFETY: `overlap_to_args_ptr` is aligned within 2048-byte `readback_pool` after `PJRT_Buffer` header.
    unsafe {
        core::ptr::write(
            overlap_to_args_ptr,
            PJRT_Buffer_ToHostBuffer_Args {
                struct_size: size_of::<PJRT_Buffer_ToHostBuffer_Args>(),
                src: rb_from_args.buffer,
                dst: host_dst_overlap.as_mut_ptr().cast::<u8>(),
                dst_size: core::mem::size_of_val(&host_dst_overlap),
            },
        );
    }
    // SAFETY: Overlapping `args` and `src.data` rejected cleanly with `InvalidArgument`.
    assert_eq!(
        unsafe { xlaxiom_pjrt_buffer_to_host(overlap_to_args_ptr) },
        PJRT_Error_Code::InvalidArgument
    );
    // SAFETY: `partial_to_args_ptr` is aligned within `readback_pool`, partially overlapping `src.data`.
    unsafe {
        core::ptr::write(
            partial_to_args_ptr,
            PJRT_Buffer_ToHostBuffer_Args {
                struct_size: size_of::<PJRT_Buffer_ToHostBuffer_Args>(),
                src: rb_from_args.buffer,
                dst: host_dst_overlap.as_mut_ptr().cast::<u8>(),
                dst_size: core::mem::size_of_val(&host_dst_overlap),
            },
        );
    }
    // SAFETY: Partial overlap between `args` and `src.data` rejected cleanly with `InvalidArgument`.
    assert_eq!(
        unsafe { xlaxiom_pjrt_buffer_to_host(partial_to_args_ptr) },
        PJRT_Error_Code::InvalidArgument
    );

    // Overlapping `PJRT_Executable_Receipt_Args` and `args.executable` (both orders) must fail
    // closed with `InvalidArgument` before forming `&mut` or borrowing `executable`.
    let mut shared_receipt = Aligned64([0u8; 256]);
    let shared_receipt_raw = core::ptr::addr_of_mut!(shared_receipt.0).cast::<u8>();
    let overlap_args_first = shared_receipt_raw.cast::<PJRT_Executable_Receipt_Args>();
    let overlap_exec_second = shared_receipt_raw
        .wrapping_byte_add(2 * size_of::<usize>())
        .cast::<PJRT_LoadedExecutable>();
    let mut overlap_exec = PJRT_LoadedExecutable::empty();
    overlap_exec.has_receipt = true;
    overlap_exec.receipt_sha256 = [0xAB; 32];
    // SAFETY: Both structs fit cleanly and aligned inside 256-byte `shared_receipt`, overlapping at `digest_out`.
    unsafe {
        core::ptr::write(
            overlap_args_first,
            PJRT_Executable_Receipt_Args::new(overlap_exec_second),
        );
        core::ptr::write(overlap_exec_second, overlap_exec);
    }
    // SAFETY: Overlapping `args` and `args.executable` rejected cleanly with `InvalidArgument`.
    assert_eq!(
        unsafe { xlaxiom_pjrt_executable_receipt_digest(overlap_args_first) },
        PJRT_Error_Code::InvalidArgument
    );

    let mut overlap_exec_first_val = PJRT_LoadedExecutable::empty();
    overlap_exec_first_val.has_receipt = true;
    overlap_exec_first_val.receipt_sha256 = [0xCD; 32];
    let overlap_exec_first = shared_receipt_raw.cast::<PJRT_LoadedExecutable>();
    let overlap_args_second = shared_receipt_raw
        .wrapping_byte_add(2 * size_of::<usize>())
        .cast::<PJRT_Executable_Receipt_Args>();
    // SAFETY: Both structs fit cleanly and aligned inside 256-byte `shared_receipt`, with `args` overlapping `exec.receipt_sha256`.
    unsafe {
        core::ptr::write(overlap_exec_first, overlap_exec_first_val);
        core::ptr::write(
            overlap_args_second,
            PJRT_Executable_Receipt_Args::new(overlap_exec_first),
        );
    }
    // SAFETY: Overlapping `args` and `args.executable` rejected cleanly with `InvalidArgument`.
    assert_eq!(
        unsafe { xlaxiom_pjrt_executable_receipt_digest(overlap_args_second) },
        PJRT_Error_Code::InvalidArgument
    );

    // Overlapping `PJRT_Program_Compile_Args` and `program_code` / `client` rejected cleanly.
    let mut shared_compile = Aligned64([0u8; 256]);
    let shared_compile_raw = core::ptr::addr_of_mut!(shared_compile.0).cast::<u8>();
    let overlap_compile_args = shared_compile_raw.cast::<PJRT_Program_Compile_Args>();
    let overlap_code_ptr = shared_compile_raw.wrapping_byte_add(16);
    // SAFETY: Aligned `PJRT_Program_Compile_Args` within `shared_compile` overlapping `program_code`.
    unsafe {
        core::ptr::write(
            overlap_compile_args,
            PJRT_Program_Compile_Args {
                struct_size: size_of::<PJRT_Program_Compile_Args>(),
                client: cli_args.client,
                program_code: overlap_code_ptr,
                program_code_size: 16,
                executable: core::ptr::null_mut(),
            },
        );
    }
    // SAFETY: Overlapping `args` and `program_code` rejected cleanly with `InvalidArgument`.
    assert_eq!(
        unsafe { xlaxiom_pjrt_program_compile(overlap_compile_args) },
        PJRT_Error_Code::InvalidArgument
    );

    // SAFETY: Clean up SRAM buffer, heap buffer, and both clients.
    unsafe {
        assert_eq!(
            xlaxiom_pjrt_buffer_destroy(rb_from_args.buffer),
            PJRT_Error_Code::Ok
        );
        assert_eq!(
            xlaxiom_pjrt_client_destroy(rb_cli_args.client),
            PJRT_Error_Code::Ok
        );
        assert_eq!(
            xlaxiom_pjrt_buffer_destroy(ok_from.buffer),
            PJRT_Error_Code::Ok
        );
        assert_eq!(
            xlaxiom_pjrt_client_destroy(cli_args.client),
            PJRT_Error_Code::Ok
        );
    }
}

#[cfg(feature = "std")]
#[test]
fn surface3_execute_invalid_pointers_and_aliasing_boundaries() {
    let mut cli_args = PJRT_Client_Create_Args::new(PJRT_Platform_Kind::Cpu);
    // SAFETY: Stack struct valid.
    assert_eq!(
        unsafe { xlaxiom_pjrt_client_create(&mut cli_args) },
        PJRT_Error_Code::Ok
    );
    let mut comp_args =
        PJRT_Program_Compile_Args::new(cli_args.client, VALID_F32_ADD_MLIR.as_bytes());
    // SAFETY: Valid client and MLIR bytes.
    assert_eq!(
        unsafe { xlaxiom_pjrt_program_compile(&mut comp_args) },
        PJRT_Error_Code::Ok
    );

    let vals = [1.0_f32, 2.0, 3.0, 4.0];
    let dims = [2usize, 2];
    let mut in_args = PJRT_Buffer_FromHostBuffer_Args {
        struct_size: size_of::<PJRT_Buffer_FromHostBuffer_Args>(),
        client: cli_args.client,
        data: vals.as_ptr().cast::<u8>(),
        buffer_type: PJRT_Buffer_Type::F32 as u32,
        dims: dims.as_ptr(),
        num_dims: dims.len(),
        buffer: core::ptr::null_mut(),
    };
    // SAFETY: Valid stack buffers and live client.
    assert_eq!(
        unsafe { xlaxiom_pjrt_buffer_from_host(&mut in_args) },
        PJRT_Error_Code::Ok
    );

    let arg_list: [*const PJRT_Buffer; 1] = [in_args.buffer];
    let mut out_list: [*mut PJRT_Buffer; 1] = [core::ptr::null_mut()];
    let mut raw_ptr_buf = [0usize; 4];
    let misaligned_ptr_list = raw_ptr_buf.as_mut_ptr().cast::<u8>().wrapping_byte_add(1);

    // Null and misaligned `argument_lists` / `output_lists` / element pointers.
    let mut exec_bad = PJRT_LoadedExecutable_Execute_Args {
        struct_size: size_of::<PJRT_LoadedExecutable_Execute_Args>(),
        client: cli_args.client,
        executable: comp_args.executable,
        argument_lists: core::ptr::null(),
        num_args: 1,
        output_lists: out_list.as_mut_ptr(),
        num_outputs: 1,
        sram_buffer: core::ptr::null_mut(),
        sram_size: 0,
        peak_sram_bytes: 0,
        sram_alloc_count: 0,
    };
    // SAFETY: Valid stack structs; null `argument_lists` rejected cleanly.
    assert_eq!(
        unsafe { xlaxiom_pjrt_executable_execute(&mut exec_bad) },
        PJRT_Error_Code::InvalidArgument
    );

    exec_bad.argument_lists = misaligned_ptr_list.cast::<*const PJRT_Buffer>();
    // SAFETY: Misaligned `argument_lists` rejected cleanly.
    assert_eq!(
        unsafe { xlaxiom_pjrt_executable_execute(&mut exec_bad) },
        PJRT_Error_Code::InvalidArgument
    );

    let null_elem_list: [*const PJRT_Buffer; 1] = [core::ptr::null()];
    exec_bad.argument_lists = null_elem_list.as_ptr();
    // SAFETY: Null element inside `argument_lists` rejected cleanly.
    assert_eq!(
        unsafe { xlaxiom_pjrt_executable_execute(&mut exec_bad) },
        PJRT_Error_Code::InvalidArgument
    );

    exec_bad.argument_lists = arg_list.as_ptr();
    exec_bad.output_lists = core::ptr::null_mut();
    // SAFETY: Null `output_lists` rejected cleanly.
    assert_eq!(
        unsafe { xlaxiom_pjrt_executable_execute(&mut exec_bad) },
        PJRT_Error_Code::InvalidArgument
    );

    exec_bad.output_lists = misaligned_ptr_list.cast::<*mut PJRT_Buffer>();
    // SAFETY: Misaligned `output_lists` rejected cleanly.
    assert_eq!(
        unsafe { xlaxiom_pjrt_executable_execute(&mut exec_bad) },
        PJRT_Error_Code::InvalidArgument
    );

    // Overlapping `argument_lists` and `output_lists` pointer arrays must fail closed cleanly
    // without creating aliasing `&[...]` and `&mut [...]` UB.
    let mut shared_io_list: [*mut PJRT_Buffer; 1] = [in_args.buffer];
    let shared_io_raw = core::ptr::addr_of_mut!(shared_io_list).cast::<*mut PJRT_Buffer>();
    let mut overlap_io_exec = PJRT_LoadedExecutable_Execute_Args {
        struct_size: size_of::<PJRT_LoadedExecutable_Execute_Args>(),
        client: cli_args.client,
        executable: comp_args.executable,
        argument_lists: shared_io_raw.cast::<*const PJRT_Buffer>(),
        num_args: 1,
        output_lists: shared_io_raw,
        num_outputs: 1,
        sram_buffer: core::ptr::null_mut(),
        sram_size: 0,
        peak_sram_bytes: 0,
        sram_alloc_count: 0,
    };
    // SAFETY: `shared_io_raw` points to a valid 1-element array; overlapping I/O lists must be
    // rejected before creating conflicting `&` and `&mut` slice aliases.
    let overlap_io_code = unsafe { xlaxiom_pjrt_executable_execute(&mut overlap_io_exec) };
    if overlap_io_code == PJRT_Error_Code::Ok {
        // SAFETY: Clean up any unexpectedly returned output buffer via raw read.
        let out_ptr = unsafe { shared_io_raw.read() };
        if !out_ptr.is_null() {
            // SAFETY: `out_ptr` is a newly created buffer.
            unsafe {
                let _ = xlaxiom_pjrt_buffer_destroy(out_ptr);
            }
        }
    }
    assert_eq!(overlap_io_code, PJRT_Error_Code::InvalidArgument);

    // Explicit `sram_buffer` overlapping `output_lists` must also fail closed without UB.
    let mut sram_and_out = Aligned64([0u8; 256]);
    let sram_and_out_raw = core::ptr::addr_of_mut!(sram_and_out.0).cast::<u8>();
    let mut overlap_sram_out_exec = PJRT_LoadedExecutable_Execute_Args {
        struct_size: size_of::<PJRT_LoadedExecutable_Execute_Args>(),
        client: cli_args.client,
        executable: comp_args.executable,
        argument_lists: arg_list.as_ptr(),
        num_args: 1,
        output_lists: sram_and_out_raw.cast::<*mut PJRT_Buffer>(),
        num_outputs: 1,
        sram_buffer: sram_and_out_raw,
        sram_size: 256,
        peak_sram_bytes: 0,
        sram_alloc_count: 0,
    };
    // SAFETY: `sram_and_out` is a valid 256-byte aligned buffer; overlapping `sram_buffer`
    // and `output_lists` must be rejected with `InvalidArgument` before forming `&mut` aliases.
    assert_eq!(
        unsafe { xlaxiom_pjrt_executable_execute(&mut overlap_sram_out_exec) },
        PJRT_Error_Code::InvalidArgument
    );

    // Explicit `sram_buffer` overlapping input buffer's SRAM allocation rejected cleanly.
    let mut client_sram = Aligned64([0u8; 4096]);
    let mut sram_cli_args =
        PJRT_Client_Create_Args::with_sram(PJRT_Platform_Kind::Cpu, &mut client_sram.0);
    // SAFETY: Valid stack args and SRAM backing slice.
    assert_eq!(
        unsafe { xlaxiom_pjrt_client_create(&mut sram_cli_args) },
        PJRT_Error_Code::Ok
    );
    let mut sram_in_args = PJRT_Buffer_FromHostBuffer_Args {
        struct_size: size_of::<PJRT_Buffer_FromHostBuffer_Args>(),
        client: sram_cli_args.client,
        data: vals.as_ptr().cast::<u8>(),
        buffer_type: PJRT_Buffer_Type::F32 as u32,
        dims: dims.as_ptr(),
        num_dims: dims.len(),
        buffer: core::ptr::null_mut(),
    };
    // SAFETY: Valid SRAM client and stack buffers.
    assert_eq!(
        unsafe { xlaxiom_pjrt_buffer_from_host(&mut sram_in_args) },
        PJRT_Error_Code::Ok
    );
    let sram_arg_list: [*const PJRT_Buffer; 1] = [sram_in_args.buffer];
    let mut sram_out_list: [*mut PJRT_Buffer; 1] = [core::ptr::null_mut()];
    let mut overlap_scratch_exec = PJRT_LoadedExecutable_Execute_Args {
        struct_size: size_of::<PJRT_LoadedExecutable_Execute_Args>(),
        client: cli_args.client,
        executable: comp_args.executable,
        argument_lists: sram_arg_list.as_ptr(),
        num_args: 1,
        output_lists: sram_out_list.as_mut_ptr(),
        num_outputs: 1,
        sram_buffer: sram_in_args
            .buffer
            .cast::<u8>()
            .wrapping_byte_add(size_of::<PJRT_Buffer>()),
        sram_size: 16,
        peak_sram_bytes: 0,
        sram_alloc_count: 0,
    };
    // SAFETY: Overlap between `sram_buffer` and input buffer data rejected cleanly.
    assert_eq!(
        unsafe { xlaxiom_pjrt_executable_execute(&mut overlap_scratch_exec) },
        PJRT_Error_Code::InvalidArgument
    );

    // SAFETY: Clean up all live handles.
    unsafe {
        assert_eq!(
            xlaxiom_pjrt_buffer_destroy(sram_in_args.buffer),
            PJRT_Error_Code::Ok
        );
        assert_eq!(
            xlaxiom_pjrt_client_destroy(sram_cli_args.client),
            PJRT_Error_Code::Ok
        );
        assert_eq!(
            xlaxiom_pjrt_buffer_destroy(in_args.buffer),
            PJRT_Error_Code::Ok
        );
        assert_eq!(
            xlaxiom_pjrt_executable_destroy(comp_args.executable),
            PJRT_Error_Code::Ok
        );
        assert_eq!(
            xlaxiom_pjrt_client_destroy(cli_args.client),
            PJRT_Error_Code::Ok
        );
    }
}

#[cfg(all(feature = "std", not(miri)))]
#[test]
fn surface3_panic_across_extern_c_caught_cleanly_as_internal() {
    assert_eq!(
        xlaxiom_pjrt_panic_firewall_probe(false),
        PJRT_Error_Code::Ok
    );
    assert_eq!(
        xlaxiom_pjrt_panic_firewall_probe(true),
        PJRT_Error_Code::Internal
    );

    // Custom extern "C" callback panicking inside ffi_firewall.
    extern "C" fn panicking_callback() -> PJRT_Error_Code {
        ffi_firewall(|| {
            panic!("challenger adversarial FFI unwind");
        })
    }
    assert_eq!(panicking_callback(), PJRT_Error_Code::Internal);
}
