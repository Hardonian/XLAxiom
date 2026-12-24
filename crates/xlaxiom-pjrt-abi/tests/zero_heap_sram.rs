// SPDX-License-Identifier: Apache-2.0

//! Integration test proving zero heap allocations occur during an `SramArena`-backed PJRT client,
//! buffer roundtrip, compiled execution, and `SramArena` allocation cycle under `#[global_allocator]`.
//!
//! All zero-heap assertions run inside a single serialized test function in this binary so no
//! background test-harness threads share the process global allocator during measurement.

#![deny(unsafe_op_in_unsafe_fn)]

#[cfg(not(miri))]
use std::alloc::System;
use std::alloc::{GlobalAlloc, Layout};
#[cfg(miri)]
use std::cell::UnsafeCell;
use std::mem::size_of;
use std::sync::atomic::{AtomicUsize, Ordering};

use xlaxiom_pjrt_abi::entrypoints::{
    xlaxiom_pjrt_buffer_destroy, xlaxiom_pjrt_buffer_from_host, xlaxiom_pjrt_buffer_to_host,
    xlaxiom_pjrt_client_create, xlaxiom_pjrt_client_destroy,
};
#[cfg(feature = "std")]
use xlaxiom_pjrt_abi::entrypoints::{
    xlaxiom_pjrt_executable_destroy, xlaxiom_pjrt_executable_execute,
    xlaxiom_pjrt_executable_receipt_digest, xlaxiom_pjrt_program_compile,
};
#[cfg(feature = "std")]
use xlaxiom_pjrt_abi::{
    PJRT_Buffer, PJRT_Executable_Receipt_Args, PJRT_LoadedExecutable_Execute_Args,
    PJRT_Program_Compile_Args,
};
use xlaxiom_pjrt_abi::{
    PJRT_Buffer_FromHostBuffer_Args, PJRT_Buffer_ToHostBuffer_Args, PJRT_Buffer_Type,
    PJRT_Client_Create_Args, PJRT_Error_Code, PJRT_Platform_Kind, SramArena,
};

struct CountingAllocator;

static HEAP_ALLOCS: AtomicUsize = AtomicUsize::new(0);

#[global_allocator]
static GLOBAL_ALLOC: CountingAllocator = CountingAllocator;

#[cfg(miri)]
#[repr(align(128))]
struct MiriHeapPool(UnsafeCell<[u8; 4 * 1024 * 1024]>);

// SAFETY: Accesses to disjoint sub-slices inside `MiriHeapPool` are strictly serialized by
// `MIRI_HEAP_OFFSET.fetch_update` atomic bump reservation; no two allocations overlap.
#[cfg(miri)]
unsafe impl Sync for MiriHeapPool {}

#[cfg(miri)]
static MIRI_HEAP: MiriHeapPool = MiriHeapPool(UnsafeCell::new([0u8; 4 * 1024 * 1024]));
#[cfg(miri)]
static MIRI_HEAP_OFFSET: AtomicUsize = AtomicUsize::new(0);

#[cfg(miri)]
fn miri_bump_alloc(layout: Layout) -> *mut u8 {
    let base = MIRI_HEAP.0.get().cast::<u8>();
    let base_addr = base as usize;
    let align = layout.align().max(1);
    let size = layout.size();
    let cap = 4 * 1024 * 1024;
    let mut cur = MIRI_HEAP_OFFSET.load(Ordering::SeqCst);
    loop {
        let addr = base_addr.saturating_add(cur);
        let rem = addr % align;
        let pad = if rem == 0 { 0 } else { align - rem };
        let Some(start) = cur.checked_add(pad) else {
            return core::ptr::null_mut();
        };
        let Some(end) = start.checked_add(size) else {
            return core::ptr::null_mut();
        };
        if end > cap {
            return core::ptr::null_mut();
        }
        match MIRI_HEAP_OFFSET.compare_exchange_weak(cur, end, Ordering::SeqCst, Ordering::SeqCst) {
            // SAFETY: `start <= end <= cap` within `MIRI_HEAP`, and this CAS guarantees exclusive
            // ownership of `[start..end)` to this allocation.
            Ok(_) => return unsafe { base.add(start) },
            Err(next) => cur = next,
        }
    }
}

#[cfg(not(miri))]
// SAFETY: Delegates directly to `std::alloc::System` while atomically counting allocations;
// preserves all `GlobalAlloc` layout, alignment, and null-on-OOM invariants.
unsafe impl GlobalAlloc for CountingAllocator {
    // SAFETY: Caller upholds `GlobalAlloc::alloc` layout requirements; forwarded to `System`.
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        HEAP_ALLOCS.fetch_add(1, Ordering::SeqCst);
        // SAFETY: Caller upholds `GlobalAlloc::alloc` layout invariants; forwarded to `System`.
        unsafe { System.alloc(layout) }
    }

    // SAFETY: Caller upholds `GlobalAlloc::dealloc` pointer and layout invariants.
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: `ptr` and `layout` came from a matching `System.alloc` / `alloc_zeroed` / `realloc`.
        unsafe { System.dealloc(ptr, layout) }
    }

    // SAFETY: Caller upholds `GlobalAlloc::alloc_zeroed` layout invariants.
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        HEAP_ALLOCS.fetch_add(1, Ordering::SeqCst);
        // SAFETY: Caller upholds `GlobalAlloc::alloc_zeroed` layout invariants; forwarded to `System`.
        unsafe { System.alloc_zeroed(layout) }
    }

    // SAFETY: Caller upholds `GlobalAlloc::realloc` pointer, layout, and `new_size` invariants.
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        HEAP_ALLOCS.fetch_add(1, Ordering::SeqCst);
        // SAFETY: Caller upholds `GlobalAlloc::realloc` pointer and layout preconditions.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[cfg(miri)]
// SAFETY: Under Miri on Windows, `System`'s over-aligned header prefix trick triggers a false
// Stacked Borrows tag error during `libtest` teardown; this disjoint atomic bump pool satisfies
// arbitrary alignments cleanly under Miri while still counting every heap allocation.
unsafe impl GlobalAlloc for CountingAllocator {
    // SAFETY: Caller upholds `GlobalAlloc::alloc` layout requirements; returns disjoint aligned slice or null.
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        HEAP_ALLOCS.fetch_add(1, Ordering::SeqCst);
        miri_bump_alloc(layout)
    }

    // SAFETY: Caller upholds `GlobalAlloc::dealloc` preconditions; bump pool is static and never reclaimed individually.
    unsafe fn dealloc(&self, _ptr: *mut u8, _layout: Layout) {}

    // SAFETY: Caller upholds `GlobalAlloc::alloc_zeroed` layout invariants; zeroes returned slice when non-null.
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        HEAP_ALLOCS.fetch_add(1, Ordering::SeqCst);
        let ptr = miri_bump_alloc(layout);
        if !ptr.is_null() {
            // SAFETY: `ptr` is newly reserved for `layout.size()` exclusive bytes.
            unsafe {
                core::ptr::write_bytes(ptr, 0, layout.size());
            }
        }
        ptr
    }

    // SAFETY: Caller upholds `GlobalAlloc::realloc` pointer and layout invariants; copies `min(old, new)` bytes.
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        HEAP_ALLOCS.fetch_add(1, Ordering::SeqCst);
        let Ok(new_layout) = Layout::from_size_align(new_size, layout.align()) else {
            return core::ptr::null_mut();
        };
        let new_ptr = miri_bump_alloc(new_layout);
        if !new_ptr.is_null() && !ptr.is_null() {
            let copy_len = layout.size().min(new_size);
            // SAFETY: `ptr` is valid for `layout.size()` bytes and `new_ptr` is a disjoint
            // newly allocated slice of `new_size` bytes.
            unsafe {
                core::ptr::copy_nonoverlapping(ptr, new_ptr, copy_len);
            }
        }
        new_ptr
    }
}

#[repr(C, align(64))]
struct AlignedSram8K([u8; 8192]);

#[repr(C, align(64))]
struct AlignedSram2K([u8; 2048]);

#[cfg(feature = "std")]
const CANONICAL_MLIR: &str = "\
module @sram_kernel {
  sdy.mesh @mesh = <[\"x\"=2]>
  func.func @main(%arg0: tensor<2x2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{\"x\"}, {}]>}) -> tensor<2x2xf32> {
    %v0 = stablehlo.constant dense<0x80000000> : tensor<2x2xf32>
    %v1 = stablehlo.constant dense<2.000000e+00> : tensor<2x2xf32>
    %v2 = stablehlo.add %arg0, %v0 : tensor<2x2xf32>
    %v3 = stablehlo.multiply %v2, %v1 : tensor<2x2xf32>
    return %v3 : tensor<2x2xf32>
  }
}
";

#[test]
fn sram_client_buffer_roundtrip_and_execute_zero_heap_allocations() {
    // Part 1: SramArena-backed PJRT client + buffer roundtrip + standalone SramArena cycle.
    let mut client_sram = AlignedSram8K([0u8; 8192]);
    let mut standalone_sram = AlignedSram2K([0u8; 2048]);
    let dims: [usize; 2] = [2, 2];
    let host_in: [f32; 4] = [
        f32::from_bits(0x8000_0000), // -0.0
        1.5,
        -3.25,
        f32::from_bits(0x7fc0_1234), // quiet NaN payload
    ];
    let mut host_out: [f32; 4] = [0.0; 4];

    // Warm up one-time Miri/runtime initialization (e.g. panic/unwind TLS) outside
    // the measured zero-heap window so the assertions cover only the SRAM path.
    {
        let mut warmup_sram = AlignedSram2K([0u8; 2048]);
        let mut warmup_args =
            PJRT_Client_Create_Args::with_sram(PJRT_Platform_Kind::Cpu, &mut warmup_sram.0);
        // SAFETY: Stack arguments and backing SRAM remain valid for this scope.
        if unsafe { xlaxiom_pjrt_client_create(&mut warmup_args) } == PJRT_Error_Code::Ok {
            // SAFETY: Client handle was created successfully by the call above.
            let _ = unsafe { xlaxiom_pjrt_client_destroy(warmup_args.client) };
        }
    }

    HEAP_ALLOCS.store(0, Ordering::SeqCst);

    let mut create_args =
        PJRT_Client_Create_Args::with_sram(PJRT_Platform_Kind::Cpu, &mut client_sram.0);
    // SAFETY: `create_args` and `client_sram` live on the stack for the entire scope.
    let create_code = unsafe { xlaxiom_pjrt_client_create(&mut create_args) };

    let mut from_args = PJRT_Buffer_FromHostBuffer_Args {
        struct_size: size_of::<PJRT_Buffer_FromHostBuffer_Args>(),
        client: create_args.client,
        data: host_in.as_ptr().cast::<u8>(),
        buffer_type: PJRT_Buffer_Type::F32 as u32,
        dims: dims.as_ptr(),
        num_dims: dims.len(),
        buffer: core::ptr::null_mut(),
    };
    // SAFETY: `from_args` points to valid initialized stack buffers and client.
    let from_code = unsafe { xlaxiom_pjrt_buffer_from_host(&mut from_args) };

    let mut to_args = PJRT_Buffer_ToHostBuffer_Args {
        struct_size: size_of::<PJRT_Buffer_ToHostBuffer_Args>(),
        src: from_args.buffer,
        dst: host_out.as_mut_ptr().cast::<u8>(),
        dst_size: core::mem::size_of_val(&host_out),
    };
    // SAFETY: `to_args` points to valid device buffer and stack output buffer.
    let to_code = unsafe { xlaxiom_pjrt_buffer_to_host(&mut to_args) };

    let mut arena = SramArena::new(&mut standalone_sram.0);
    let arena_zeroed = arena.alloc_slice_zeroed::<u32>(16);
    let arena_slice_ok = matches!(arena_zeroed, Ok(slice) if slice.iter().all(|&x| x == 0));
    arena.reset();
    let arena_raw = arena.alloc_aligned(128, 32);
    let arena_peak = arena.peak_bytes();

    // SAFETY: `from_args.buffer` was allocated by `xlaxiom_pjrt_buffer_from_host`.
    let buf_destroy_code = unsafe { xlaxiom_pjrt_buffer_destroy(from_args.buffer) };
    // SAFETY: `create_args.client` was allocated by `xlaxiom_pjrt_client_create`.
    let client_destroy_code = unsafe { xlaxiom_pjrt_client_destroy(create_args.client) };

    let part1_heap_allocs = HEAP_ALLOCS.load(Ordering::SeqCst);

    assert_eq!(part1_heap_allocs, 0, "SRAM roundtrip touched the heap!");
    assert_eq!(create_code, PJRT_Error_Code::Ok);
    assert_eq!(from_code, PJRT_Error_Code::Ok);
    assert_eq!(to_code, PJRT_Error_Code::Ok);
    assert_eq!(buf_destroy_code, PJRT_Error_Code::Ok);
    assert_eq!(client_destroy_code, PJRT_Error_Code::Ok);
    assert!(arena_slice_ok);
    assert!(arena_raw.is_ok());
    assert!(arena_peak >= 64);
    for (i, (&exp, &act)) in host_in.iter().zip(host_out.iter()).enumerate() {
        assert_eq!(
            exp.to_bits(),
            act.to_bits(),
            "bit pattern drift at index {i}"
        );
    }

    // Part 2 (std): Compiled executable executed in SRAM with 0 heap allocations.
    #[cfg(feature = "std")]
    {
        let mut compile_client_args = PJRT_Client_Create_Args::new(PJRT_Platform_Kind::Cpu);
        // SAFETY: `compile_client_args` is initialized on the stack.
        assert_eq!(
            unsafe { xlaxiom_pjrt_client_create(&mut compile_client_args) },
            PJRT_Error_Code::Ok
        );
        let mut compile_args =
            PJRT_Program_Compile_Args::new(compile_client_args.client, CANONICAL_MLIR.as_bytes());
        // SAFETY: `compile_args` references active client and valid UTF-8 MLIR bytes.
        assert_eq!(
            unsafe { xlaxiom_pjrt_program_compile(&mut compile_args) },
            PJRT_Error_Code::Ok
        );
        let mut receipt_args = PJRT_Executable_Receipt_Args::new(compile_args.executable);
        // SAFETY: `receipt_args` and `compile_args.executable` are valid.
        assert_eq!(
            unsafe { xlaxiom_pjrt_executable_receipt_digest(&mut receipt_args) },
            PJRT_Error_Code::Ok
        );
        assert_ne!(receipt_args.digest_out, [0u8; 32]);

        let mut exec_sram = AlignedSram8K([0u8; 8192]);
        let mut host_out_sram: [f32; 4] = [0.0; 4];

        HEAP_ALLOCS.store(0, Ordering::SeqCst);

        let mut sram_client_args =
            PJRT_Client_Create_Args::with_sram(PJRT_Platform_Kind::Cpu, &mut exec_sram.0);
        // SAFETY: Stack args and backing SRAM buffer remain valid for scope.
        let c_code = unsafe { xlaxiom_pjrt_client_create(&mut sram_client_args) };

        let mut in_buf_args = PJRT_Buffer_FromHostBuffer_Args {
            struct_size: size_of::<PJRT_Buffer_FromHostBuffer_Args>(),
            client: sram_client_args.client,
            data: host_in.as_ptr().cast::<u8>(),
            buffer_type: PJRT_Buffer_Type::F32 as u32,
            dims: dims.as_ptr(),
            num_dims: dims.len(),
            buffer: core::ptr::null_mut(),
        };
        // SAFETY: Valid host buffer and SRAM client.
        let f_code = unsafe { xlaxiom_pjrt_buffer_from_host(&mut in_buf_args) };

        let arg_list: [*const PJRT_Buffer; 1] = [in_buf_args.buffer];
        let mut out_list: [*mut PJRT_Buffer; 1] = [core::ptr::null_mut()];
        let mut exec_args = PJRT_LoadedExecutable_Execute_Args {
            struct_size: size_of::<PJRT_LoadedExecutable_Execute_Args>(),
            client: sram_client_args.client,
            executable: compile_args.executable,
            argument_lists: arg_list.as_ptr(),
            num_args: 1,
            output_lists: out_list.as_mut_ptr(),
            num_outputs: 1,
            sram_buffer: core::ptr::null_mut(),
            sram_size: 0,
            peak_sram_bytes: 0,
            sram_alloc_count: 0,
        };
        // SAFETY: All pointers reference valid active handles on stack/SRAM.
        let e_code = unsafe { xlaxiom_pjrt_executable_execute(&mut exec_args) };

        let mut to_host_args = PJRT_Buffer_ToHostBuffer_Args {
            struct_size: size_of::<PJRT_Buffer_ToHostBuffer_Args>(),
            src: out_list[0],
            dst: host_out_sram.as_mut_ptr().cast::<u8>(),
            dst_size: core::mem::size_of_val(&host_out_sram),
        };
        // SAFETY: `out_list[0]` is a valid SRAM buffer and `host_out_sram` is aligned stack memory.
        let t_code = unsafe { xlaxiom_pjrt_buffer_to_host(&mut to_host_args) };

        // SAFETY: Valid SRAM buffers and SRAM client destroyed in-place.
        let d_in = unsafe { xlaxiom_pjrt_buffer_destroy(in_buf_args.buffer) };
        // SAFETY: Valid SRAM output buffer destroyed in-place.
        let d_out = unsafe { xlaxiom_pjrt_buffer_destroy(out_list[0]) };
        // SAFETY: Valid SRAM client destroyed in-place.
        let d_cli = unsafe { xlaxiom_pjrt_client_destroy(sram_client_args.client) };

        let part2_heap_allocs = HEAP_ALLOCS.load(Ordering::SeqCst);

        assert_eq!(
            part2_heap_allocs, 0,
            "SRAM execute path performed heap allocations!"
        );
        assert_eq!(c_code, PJRT_Error_Code::Ok);
        assert_eq!(f_code, PJRT_Error_Code::Ok);
        assert_eq!(e_code, PJRT_Error_Code::Ok);
        assert_eq!(t_code, PJRT_Error_Code::Ok);
        assert_eq!(d_in, PJRT_Error_Code::Ok);
        assert_eq!(d_out, PJRT_Error_Code::Ok);
        assert_eq!(d_cli, PJRT_Error_Code::Ok);
        assert!(exec_args.peak_sram_bytes > 0);
        assert!(exec_args.peak_sram_bytes <= 8192);

        assert_eq!(host_out_sram[0].to_bits(), 0x8000_0000);
        assert_eq!(host_out_sram[1].to_bits(), 3.0_f32.to_bits());
        assert_eq!(host_out_sram[2].to_bits(), (-6.5_f32).to_bits());
        assert!(host_out_sram[3].is_nan());

        // SAFETY: Clean up compile executable and compile client outside the zero-heap region.
        unsafe {
            assert_eq!(
                xlaxiom_pjrt_executable_destroy(compile_args.executable),
                PJRT_Error_Code::Ok
            );
            assert_eq!(
                xlaxiom_pjrt_client_destroy(compile_client_args.client),
                PJRT_Error_Code::Ok
            );
        }
    }
}
