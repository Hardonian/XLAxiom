// SPDX-License-Identifier: Apache-2.0

//! `extern "C"` PJRT plugin entrypoints with strict pointer validation and panic firewall.

use alloc::boxed::Box;
use alloc::vec;
#[cfg(feature = "std")]
use core::ffi::c_void;
use core::mem::{align_of, size_of};
use core::ptr::NonNull;

use crate::abi::{
    PJRT_Api, PJRT_Api_Version, PJRT_Buffer, PJRT_Buffer_FromHostBuffer_Args,
    PJRT_Buffer_ToHostBuffer_Args, PJRT_Buffer_Type, PJRT_Capability_Query_Args, PJRT_Client,
    PJRT_Client_Create_Args, PJRT_Error_Code, PJRT_Executable_Receipt_Args, PJRT_LoadedExecutable,
    PJRT_LoadedExecutable_Execute_Args, PJRT_Platform_Kind, PJRT_Program_Compile_Args,
    PJRT_CAPABILITY_QUERY_ABI_VERSION, PJRT_MAX_RANK,
};
use crate::sram::RawSramBump;
use crate::validate::{
    checked_dims_byte_len, ffi_firewall, ranges_are_disjoint, validate_args_const_ptr,
    validate_args_ptr, validate_mut_slice_ptr, validate_ptrs_byte_len, validate_raw_slice_bounds,
    validate_single_host_buffer, validate_slice_ptr,
};

#[cfg(feature = "std")]
use crate::plan::{compile_mlir_and_seal, eval_plan_op, CompiledPlan, ExecutablePayload};

/// Static PJRT C API dispatch table exported by [`GetPjrtApi`].
pub static PJRT_API: PJRT_Api = PJRT_Api {
    struct_size: size_of::<PJRT_Api>(),
    extension_start: core::ptr::null(),
    pjrt_api_version: PJRT_Api_Version::CURRENT,
    xlaxiom_pjrt_api_version,
    xlaxiom_pjrt_client_create,
    xlaxiom_pjrt_client_destroy,
    xlaxiom_pjrt_buffer_from_host,
    xlaxiom_pjrt_buffer_to_host,
    xlaxiom_pjrt_buffer_destroy,
    xlaxiom_pjrt_program_compile,
    xlaxiom_pjrt_executable_receipt_digest,
    xlaxiom_pjrt_executable_execute,
    xlaxiom_pjrt_executable_destroy,
};

/// Returns the static XLAxiom PJRT C API dispatch table pointer.
// SAFETY: Returns a pointer to the immutable `'static` `PJRT_API` table; takes no caller pointers.
#[no_mangle]
#[allow(non_snake_case)]
pub extern "C" fn GetPjrtApi() -> *const PJRT_Api {
    core::ptr::addr_of!(PJRT_API)
}

/// Returns the XLAxiom PJRT plugin ABI version descriptor.
#[no_mangle]
pub extern "C" fn xlaxiom_pjrt_api_version() -> PJRT_Api_Version {
    PJRT_Api_Version::CURRENT
}

const CAP_STABLEHLO_TEXT_PROFILE: &str = "1.0.0";
const CAP_RECEIPT_SCHEMA_VERSION: &str = "xlaxiom.receipt.v1";
const CAP_PAIRED_CACHE_SCHEMA_VERSION: &str = "xlaxiom.paired-cache.v1";
const CAP_IN_TOTO_STATEMENT_TYPE: &str = "https://in-toto.io/Statement/v1";
const CAP_COMPILE_SCHEMA_VERSION: &str = "xlaxiom.compile.v1";

/// Populates a versioned [`PJRT_Capability_Query_Args`] descriptor with supported IR profiles
/// and receipt schema identifiers without heap allocation.
///
/// # Safety
/// `args` must be null or point to a valid, initialized [`PJRT_Capability_Query_Args`] structure.
// SAFETY: `extern "C"` ABI entrypoint taking raw caller pointer; validates non-null, alignment,
// and leading `struct_size` via `validate_args_ptr` behind `ffi_firewall`.
#[no_mangle]
pub unsafe extern "C" fn xlaxiom_pjrt_capability_query(
    args: *mut PJRT_Capability_Query_Args,
) -> PJRT_Error_Code {
    ffi_firewall(|| {
        // SAFETY: Caller of `xlaxiom_pjrt_capability_query` guarantees `args` is null or valid.
        let out = unsafe { validate_args_ptr(args, size_of::<PJRT_Capability_Query_Args>()) }?;
        if out.abi_version == 0 {
            return Err(PJRT_Error_Code::InvalidArgument);
        }
        if out.abi_version != PJRT_CAPABILITY_QUERY_ABI_VERSION {
            return Err(PJRT_Error_Code::Unimplemented);
        }

        out.stablehlo_text_min_major = 1;
        out.stablehlo_text_min_minor = 0;
        out.stablehlo_text_min_patch = 0;
        out.stablehlo_text_max_major = 1;
        out.stablehlo_text_max_minor = 0;
        out.stablehlo_text_max_patch = 0;
        out.vhlo_backward_compat_years = 5;
        out.vhlo_forward_compat_years = 2;
        out.vhlo_bytecode_supported = false;
        out._reserved = 0;
        out.stablehlo_text_profile = CAP_STABLEHLO_TEXT_PROFILE.as_ptr();
        out.stablehlo_text_profile_len = CAP_STABLEHLO_TEXT_PROFILE.len();
        out.receipt_schema_version = CAP_RECEIPT_SCHEMA_VERSION.as_ptr();
        out.receipt_schema_version_len = CAP_RECEIPT_SCHEMA_VERSION.len();
        out.paired_cache_schema_version = CAP_PAIRED_CACHE_SCHEMA_VERSION.as_ptr();
        out.paired_cache_schema_version_len = CAP_PAIRED_CACHE_SCHEMA_VERSION.len();
        out.in_toto_statement_type = CAP_IN_TOTO_STATEMENT_TYPE.as_ptr();
        out.in_toto_statement_type_len = CAP_IN_TOTO_STATEMENT_TYPE.len();
        out.compile_schema_version = CAP_COMPILE_SCHEMA_VERSION.as_ptr();
        out.compile_schema_version_len = CAP_COMPILE_SCHEMA_VERSION.len();
        Ok(())
    })
}

/// Creates a PJRT client, failing closed for non-CPU platforms (`Cuda`, `Tpu`, `Rocm` -> `Unavailable`).
///
/// When `args.sram_buffer` is non-null, places both the [`PJRT_Client`] and its internal
/// [`crate::sram::SramArena`] bump allocator inside `sram_buffer[..sram_size]` with zero heap usage.
///
/// # Safety
/// `args` must be null or point to a valid, initialized [`PJRT_Client_Create_Args`] structure, and
/// any non-null `sram_buffer` must reference a writable buffer of `sram_size` bytes outliving the client.
// SAFETY: `extern "C"` ABI entrypoint taking raw caller pointers; validates all pointers via
// `validate_args_ptr` / `validate_mut_slice_ptr` and runs behind `ffi_firewall`.
#[no_mangle]
pub unsafe extern "C" fn xlaxiom_pjrt_client_create(
    args: *mut PJRT_Client_Create_Args,
) -> PJRT_Error_Code {
    ffi_firewall(|| {
        let args_raw = args;
        // SAFETY: Caller of `xlaxiom_pjrt_client_create` guarantees `args` is null or valid.
        let args = unsafe { validate_args_ptr(args_raw, size_of::<PJRT_Client_Create_Args>()) }?;
        let platform = PJRT_Platform_Kind::from_u32(args.platform_kind)
            .ok_or(PJRT_Error_Code::InvalidArgument)?;
        match platform {
            PJRT_Platform_Kind::Cpu => {}
            PJRT_Platform_Kind::Cuda | PJRT_Platform_Kind::Tpu | PJRT_Platform_Kind::Rocm => {
                return Err(PJRT_Error_Code::Unavailable);
            }
        }

        let sram_raw = args.sram_buffer;
        let sram_size = args.sram_size;
        if sram_raw.is_null() {
            if sram_size != 0 {
                return Err(PJRT_Error_Code::InvalidArgument);
            }
            let client = Box::new(PJRT_Client {
                struct_size: size_of::<PJRT_Client>(),
                platform_kind: platform as u32,
                owned_on_heap: true,
                arena_base: core::ptr::null_mut(),
                arena_capacity: 0,
                arena_offset: 0,
                arena_peak_bytes: 0,
                arena_alloc_count: 0,
                arena_total_budget: 0,
                arena_header_bytes: 0,
            });
            args.client = Box::into_raw(client);
            return Ok(());
        }

        validate_raw_slice_bounds(sram_raw.cast_const(), sram_size)?;
        if sram_size == 0 {
            return Err(PJRT_Error_Code::ResourceExhausted);
        }
        if !ranges_are_disjoint(
            args_raw.cast::<u8>(),
            size_of::<PJRT_Client_Create_Args>(),
            sram_raw.cast_const(),
            sram_size,
        ) {
            return Err(PJRT_Error_Code::InvalidArgument);
        }

        // SAFETY: Caller guarantees non-null `sram_buffer` is valid for `sram_size` writable bytes,
        // checked above as `<= isize::MAX` and disjoint from `args_raw`.
        let sram_slice = unsafe { validate_mut_slice_ptr(sram_raw, sram_size) }?;
        if sram_slice.is_empty() {
            return Err(PJRT_Error_Code::ResourceExhausted);
        }
        let pad = sram_slice
            .as_mut_ptr()
            .align_offset(align_of::<PJRT_Client>());
        if pad == usize::MAX {
            return Err(PJRT_Error_Code::ResourceExhausted);
        }
        let client_end = pad
            .checked_add(size_of::<PJRT_Client>())
            .ok_or(PJRT_Error_Code::ResourceExhausted)?;
        if client_end > sram_slice.len() {
            return Err(PJRT_Error_Code::ResourceExhausted);
        }

        let (head, tail) = sram_slice.split_at_mut(client_end);
        let arena_raw = RawSramBump::from_slice(tail);
        let client_ptr = head[pad..client_end].as_mut_ptr().cast::<PJRT_Client>();
        // SAFETY: `client_ptr` is aligned to `align_of::<PJRT_Client>()`, strictly within `head`,
        // and completely disjoint from `tail` (`arena_raw.base`).
        unsafe {
            core::ptr::write(
                client_ptr,
                PJRT_Client {
                    struct_size: size_of::<PJRT_Client>(),
                    platform_kind: platform as u32,
                    owned_on_heap: false,
                    arena_base: arena_raw.base.as_ptr(),
                    arena_capacity: arena_raw.capacity,
                    arena_offset: arena_raw.offset,
                    arena_peak_bytes: arena_raw.peak_bytes,
                    arena_alloc_count: arena_raw.alloc_count,
                    arena_total_budget: args.sram_size,
                    arena_header_bytes: client_end,
                },
            );
        }
        args.client = client_ptr;
        Ok(())
    })
}

/// Destroys a [`PJRT_Client`] created by [`xlaxiom_pjrt_client_create`].
///
/// # Safety
/// `client` must be null or a valid pointer previously returned by `xlaxiom_pjrt_client_create`
/// that has not yet been destroyed.
// SAFETY: `extern "C"` ABI entrypoint validating `client` before dropping heap or SRAM-in-place state.
#[no_mangle]
pub unsafe extern "C" fn xlaxiom_pjrt_client_destroy(client: *mut PJRT_Client) -> PJRT_Error_Code {
    ffi_firewall(|| {
        // SAFETY: Caller guarantees `client` is null or a live `PJRT_Client` from `client_create`.
        let client_ref = unsafe { validate_args_ptr(client, size_of::<PJRT_Client>()) }?;
        let owned = client_ref.owned_on_heap;
        if owned {
            // SAFETY: `client` was created via `Box::into_raw` when `owned_on_heap == true` and is
            // exclusively owned here for destruction.
            unsafe {
                drop(Box::from_raw(client));
            }
        } else {
            // SAFETY: `client` resides inside caller-owned SRAM and is dropped in place with zero heap free.
            unsafe {
                core::ptr::drop_in_place(client);
            }
        }
        Ok(())
    })
}

/// Transfers a validated host tensor buffer into a [`PJRT_Buffer`] backed by SRAM (if the client
/// is SRAM-backed) or the heap.
///
/// # Safety
/// `args` must point to a valid [`PJRT_Buffer_FromHostBuffer_Args`] with valid `client`, `dims`,
/// and `data` host buffers for the duration of the call.
// SAFETY: `extern "C"` ABI entrypoint validating struct sizes, dimensions, overflow, alignment,
// and non-overlapping address ranges before `copy_nonoverlapping`.
#[no_mangle]
pub unsafe extern "C" fn xlaxiom_pjrt_buffer_from_host(
    args: *mut PJRT_Buffer_FromHostBuffer_Args,
) -> PJRT_Error_Code {
    ffi_firewall(|| {
        let args_raw = args;
        // SAFETY: Caller guarantees `args` is null or a valid `PJRT_Buffer_FromHostBuffer_Args`.
        let args =
            unsafe { validate_args_ptr(args_raw, size_of::<PJRT_Buffer_FromHostBuffer_Args>()) }?;
        let client_raw = args.client;
        if !client_raw.is_null()
            && !ranges_are_disjoint(
                args_raw.cast::<u8>(),
                size_of::<PJRT_Buffer_FromHostBuffer_Args>(),
                client_raw.cast::<u8>(),
                size_of::<PJRT_Client>(),
            )
        {
            return Err(PJRT_Error_Code::InvalidArgument);
        }
        // SAFETY: Caller guarantees `args.client` is null or a live `PJRT_Client`.
        let client = unsafe { validate_args_ptr(client_raw, size_of::<PJRT_Client>()) }?;

        let buf_ty =
            PJRT_Buffer_Type::from_u32(args.buffer_type).ok_or(PJRT_Error_Code::InvalidArgument)?;
        let dtype = buf_ty.to_dtype()?;
        if args.num_dims > PJRT_MAX_RANK {
            return Err(PJRT_Error_Code::InvalidArgument);
        }
        let dims_bytes = validate_raw_slice_bounds(args.dims, args.num_dims)?;
        if args.num_dims > 0
            && (!ranges_are_disjoint(
                args_raw.cast::<u8>(),
                size_of::<PJRT_Buffer_FromHostBuffer_Args>(),
                args.dims.cast::<u8>(),
                dims_bytes,
            ) || !ranges_are_disjoint(
                client_raw.cast::<u8>(),
                size_of::<PJRT_Client>(),
                args.dims.cast::<u8>(),
                dims_bytes,
            ))
        {
            return Err(PJRT_Error_Code::InvalidArgument);
        }
        // SAFETY: Caller guarantees `args.dims` is valid for `args.num_dims` `usize` elements when `num_dims > 0`.
        let dims_slice = unsafe { validate_slice_ptr(args.dims, args.num_dims) }?;
        let byte_len = checked_dims_byte_len(dims_slice, dtype)?;
        validate_single_host_buffer(args.data, byte_len, dtype)?;
        if !ranges_are_disjoint(
            args_raw.cast::<u8>(),
            size_of::<PJRT_Buffer_FromHostBuffer_Args>(),
            args.data,
            byte_len,
        ) || !ranges_are_disjoint(
            client_raw.cast::<u8>(),
            size_of::<PJRT_Client>(),
            args.data,
            byte_len,
        ) {
            return Err(PJRT_Error_Code::InvalidArgument);
        }

        let mut dims_arr = [0usize; PJRT_MAX_RANK];
        dims_arr[..dims_slice.len()].copy_from_slice(dims_slice);

        if !client.arena_base.is_null() {
            if !ranges_are_disjoint(
                args.data,
                byte_len,
                client.arena_base,
                client.arena_capacity,
            ) || !ranges_are_disjoint(
                args_raw.cast::<u8>(),
                size_of::<PJRT_Buffer_FromHostBuffer_Args>(),
                client.arena_base,
                client.arena_capacity,
            ) || (args.num_dims > 0
                && !ranges_are_disjoint(
                    args.dims.cast::<u8>(),
                    dims_bytes,
                    client.arena_base,
                    client.arena_capacity,
                ))
            {
                return Err(PJRT_Error_Code::InvalidArgument);
            }
            let arena_base =
                NonNull::new(client.arena_base).ok_or(PJRT_Error_Code::FailedPrecondition)?;
            let saved_offset = client.arena_offset;
            let saved_allocs = client.arena_alloc_count;
            // SAFETY: `client.arena_base` covers `client.arena_capacity` writable SRAM bytes disjoint
            // from `&mut PJRT_Client` and from `args.data`.
            let mut bump = unsafe {
                RawSramBump::from_raw_parts(
                    arena_base,
                    client.arena_capacity,
                    client.arena_offset,
                    client.arena_peak_bytes,
                    client.arena_alloc_count,
                )
            };

            let hdr_ptr =
                bump.alloc_aligned(size_of::<PJRT_Buffer>(), align_of::<PJRT_Buffer>())?;
            let data_ptr = match bump.alloc_aligned(byte_len, PJRT_Buffer_Type::dtype_align(dtype))
            {
                Ok(ptr) => ptr,
                Err(code) => {
                    client.arena_offset = saved_offset;
                    client.arena_alloc_count = saved_allocs;
                    return Err(code);
                }
            };

            validate_ptrs_byte_len(args.data, data_ptr.as_ptr(), byte_len, dtype)?;
            // SAFETY: `validate_ptrs_byte_len` verified non-null, aligned, non-overlapping ranges
            // of length `byte_len`, and `data_ptr` is freshly allocated inside SRAM.
            unsafe {
                core::ptr::copy_nonoverlapping(args.data, data_ptr.as_ptr(), byte_len);
            }

            let buf_ptr = hdr_ptr.as_ptr().cast::<PJRT_Buffer>();
            // SAFETY: `buf_ptr` is aligned and writable for `size_of::<PJRT_Buffer>()` bytes in SRAM,
            // disjoint from `data_ptr`.
            unsafe {
                core::ptr::write(
                    buf_ptr,
                    PJRT_Buffer {
                        struct_size: size_of::<PJRT_Buffer>(),
                        buffer_type: buf_ty as u32,
                        rank: dims_slice.len(),
                        dims: dims_arr,
                        data: data_ptr.as_ptr(),
                        byte_len,
                        heap_words: 0,
                        owned_on_heap: false,
                    },
                );
            }

            client.arena_offset = bump.offset;
            client.arena_peak_bytes = bump.peak_bytes;
            client.arena_alloc_count = bump.alloc_count;
            args.buffer = buf_ptr;
            return Ok(());
        }

        let words = byte_len.div_ceil(8).max(1);
        let backing = vec![0u64; words].into_boxed_slice();
        let raw_words = Box::into_raw(backing);
        let data_ptr = raw_words.cast::<u8>();

        if let Err(code) = validate_ptrs_byte_len(args.data, data_ptr, byte_len, dtype) {
            // SAFETY: Reclaims `raw_words` on validation failure before returning.
            unsafe {
                drop(Box::from_raw(raw_words));
            }
            return Err(code);
        }

        // SAFETY: `validate_ptrs_byte_len` proved both buffers are valid, aligned, and disjoint
        // for `byte_len <= words * 8` bytes.
        unsafe {
            core::ptr::copy_nonoverlapping(args.data, data_ptr, byte_len);
        }

        let buf = Box::new(PJRT_Buffer {
            struct_size: size_of::<PJRT_Buffer>(),
            buffer_type: buf_ty as u32,
            rank: dims_slice.len(),
            dims: dims_arr,
            data: data_ptr,
            byte_len,
            heap_words: words,
            owned_on_heap: true,
        });
        args.buffer = Box::into_raw(buf);
        Ok(())
    })
}

/// Copies tensor bytes from a [`PJRT_Buffer`] into a validated host destination buffer.
///
/// # Safety
/// `args` must point to a valid [`PJRT_Buffer_ToHostBuffer_Args`] with valid `src` and writable
/// `dst[..dst_size]` host memory.
// SAFETY: `extern "C"` ABI entrypoint validating struct sizes, dtype byte length, alignment,
// capacity, and non-overlapping ranges prior to `copy_nonoverlapping`.
#[no_mangle]
pub unsafe extern "C" fn xlaxiom_pjrt_buffer_to_host(
    args: *mut PJRT_Buffer_ToHostBuffer_Args,
) -> PJRT_Error_Code {
    ffi_firewall(|| {
        let args_raw = args.cast_const();
        let (src_raw, dst_raw, dst_size) = {
            // SAFETY: Caller guarantees `args` is null or a valid `PJRT_Buffer_ToHostBuffer_Args`.
            let args_ro = unsafe {
                validate_args_const_ptr(args_raw, size_of::<PJRT_Buffer_ToHostBuffer_Args>())
            }?;
            (args_ro.src, args_ro.dst, args_ro.dst_size)
        };
        if !src_raw.is_null()
            && !ranges_are_disjoint(
                args_raw.cast::<u8>(),
                size_of::<PJRT_Buffer_ToHostBuffer_Args>(),
                src_raw.cast::<u8>(),
                size_of::<PJRT_Buffer>(),
            )
        {
            return Err(PJRT_Error_Code::InvalidArgument);
        }
        let (buf_type, rank, dims, data, src_byte_len) = {
            // SAFETY: `src_raw` is checked disjoint from `args_raw` and guaranteed null or a live `PJRT_Buffer`.
            let src = unsafe { validate_args_const_ptr(src_raw, size_of::<PJRT_Buffer>()) }?;
            (src.buffer_type, src.rank, src.dims, src.data, src.byte_len)
        };
        let buf_ty =
            PJRT_Buffer_Type::from_u32(buf_type).ok_or(PJRT_Error_Code::InvalidArgument)?;
        let dtype = buf_ty.to_dtype()?;
        if rank > PJRT_MAX_RANK {
            return Err(PJRT_Error_Code::InvalidArgument);
        }
        let byte_len = checked_dims_byte_len(&dims[..rank], dtype)?;
        if byte_len != src_byte_len || dst_size < byte_len {
            return Err(PJRT_Error_Code::InvalidArgument);
        }
        validate_ptrs_byte_len(data, dst_raw, byte_len, dtype)?;
        if !ranges_are_disjoint(
            args_raw.cast::<u8>(),
            size_of::<PJRT_Buffer_ToHostBuffer_Args>(),
            data,
            byte_len,
        ) || !ranges_are_disjoint(
            args_raw.cast::<u8>(),
            size_of::<PJRT_Buffer_ToHostBuffer_Args>(),
            dst_raw.cast_const(),
            byte_len,
        ) || !ranges_are_disjoint(
            src_raw.cast::<u8>(),
            size_of::<PJRT_Buffer>(),
            dst_raw.cast_const(),
            byte_len,
        ) {
            return Err(PJRT_Error_Code::InvalidArgument);
        }
        // SAFETY: `validate_ptrs_byte_len` verified non-null, alignment, and non-overlapping bounds
        // for `byte_len` bytes, `dst_size >= byte_len`, and `args_raw`/`src_raw` are disjoint.
        unsafe {
            core::ptr::copy_nonoverlapping(data, dst_raw, byte_len);
        }
        Ok(())
    })
}

/// Destroys a [`PJRT_Buffer`], freeing heap storage only when `owned_on_heap` is `true`.
///
/// # Safety
/// `buffer` must be null or a valid pointer previously returned by [`xlaxiom_pjrt_buffer_from_host`]
/// or [`xlaxiom_pjrt_executable_execute`] that has not yet been destroyed.
// SAFETY: `extern "C"` ABI entrypoint validating `buffer` before freeing heap or dropping SRAM header.
#[no_mangle]
pub unsafe extern "C" fn xlaxiom_pjrt_buffer_destroy(buffer: *mut PJRT_Buffer) -> PJRT_Error_Code {
    ffi_firewall(|| {
        // SAFETY: Caller guarantees `buffer` is null or a live `PJRT_Buffer` not yet destroyed.
        let buf_ref = unsafe { validate_args_ptr(buffer, size_of::<PJRT_Buffer>()) }?;
        let owned = buf_ref.owned_on_heap;
        let data = buf_ref.data;
        let heap_words = buf_ref.heap_words;
        if owned {
            if !data.is_null() && heap_words > 0 {
                // SAFETY: `data` was produced by `Box::into_raw` on a `Box<[u64]>` of length `heap_words`.
                unsafe {
                    drop(Box::from_raw(core::ptr::slice_from_raw_parts_mut(
                        data.cast::<u64>(),
                        heap_words,
                    )));
                }
            }
            // SAFETY: `buffer` was allocated via `Box::into_raw` when `owned_on_heap == true`.
            unsafe {
                drop(Box::from_raw(buffer));
            }
        } else {
            // SAFETY: `buffer` resides in caller SRAM; drop in place with zero heap operations.
            unsafe {
                core::ptr::drop_in_place(buffer);
            }
        }
        Ok(())
    })
}

/// Compiles UTF-8 StableHLO/Shardy MLIR text, runs the 4 compiler passes, seals a
/// `CompilationReceipt`, and produces a [`PJRT_LoadedExecutable`].
///
/// Under `#![no_std]` (`not(feature = "std")`), validates pointer arguments and returns
/// [`PJRT_Error_Code::Unimplemented`] cleanly without panicking.
///
/// # Safety
/// `args` must point to a valid [`PJRT_Program_Compile_Args`] with valid `client` and readable
/// `program_code[..program_code_size]`.
// SAFETY: `extern "C"` ABI entrypoint validating caller args and UTF-8 bytes inside `ffi_firewall`.
#[no_mangle]
pub unsafe extern "C" fn xlaxiom_pjrt_program_compile(
    args: *mut PJRT_Program_Compile_Args,
) -> PJRT_Error_Code {
    ffi_firewall(|| {
        let args_raw = args;
        let (client_raw, code_ptr, code_size) = {
            // SAFETY: Caller guarantees `args` is null or a valid `PJRT_Program_Compile_Args`.
            let args_ro = unsafe {
                validate_args_const_ptr(
                    args_raw.cast_const(),
                    size_of::<PJRT_Program_Compile_Args>(),
                )
            }?;
            (
                args_ro.client,
                args_ro.program_code,
                args_ro.program_code_size,
            )
        };
        if !client_raw.is_null()
            && !ranges_are_disjoint(
                args_raw.cast::<u8>().cast_const(),
                size_of::<PJRT_Program_Compile_Args>(),
                client_raw.cast::<u8>().cast_const(),
                size_of::<PJRT_Client>(),
            )
        {
            return Err(PJRT_Error_Code::InvalidArgument);
        }
        {
            // SAFETY: `client_raw` is checked disjoint from `args_raw` and guaranteed null or a live `PJRT_Client`.
            let _client = unsafe {
                validate_args_const_ptr(client_raw.cast_const(), size_of::<PJRT_Client>())
            }?;
        }
        if code_size == 0 {
            return Err(PJRT_Error_Code::InvalidArgument);
        }
        let code_len = validate_raw_slice_bounds(code_ptr, code_size)?;
        if !ranges_are_disjoint(
            args_raw.cast::<u8>().cast_const(),
            size_of::<PJRT_Program_Compile_Args>(),
            code_ptr,
            code_len,
        ) || !ranges_are_disjoint(
            client_raw.cast::<u8>().cast_const(),
            size_of::<PJRT_Client>(),
            code_ptr,
            code_len,
        ) {
            return Err(PJRT_Error_Code::InvalidArgument);
        }

        #[cfg(not(feature = "std"))]
        {
            // SAFETY: `code_ptr` passed `validate_raw_slice_bounds` and disjointness checks.
            let _code_bytes = unsafe { validate_slice_ptr(code_ptr, code_size) }?;
            Err(PJRT_Error_Code::Unimplemented)
        }

        #[cfg(feature = "std")]
        {
            let exec_ptr = {
                // SAFETY: `code_ptr` passed `validate_raw_slice_bounds` and disjointness checks.
                let code_bytes = unsafe { validate_slice_ptr(code_ptr, code_size) }?;
                let mlir_text = core::str::from_utf8(code_bytes)
                    .map_err(|_| PJRT_Error_Code::InvalidArgument)?;
                let payload = compile_mlir_and_seal(mlir_text)?;
                let receipt_sha256 = payload.receipt_sha256;
                let payload_raw = Box::into_raw(Box::new(payload)).cast::<c_void>();
                Box::into_raw(Box::new(PJRT_LoadedExecutable {
                    struct_size: size_of::<PJRT_LoadedExecutable>(),
                    receipt_sha256,
                    has_receipt: true,
                    owned_on_heap: true,
                    payload: payload_raw,
                }))
            };
            // SAFETY: `args_raw` was validated above and is disjoint from `client_raw` and `code_ptr`.
            let args_mut =
                unsafe { validate_args_ptr(args_raw, size_of::<PJRT_Program_Compile_Args>()) }?;
            args_mut.executable = exec_ptr;
            Ok(())
        }
    })
}

/// Copies the sealed 32-byte `CompilationReceipt` SHA-256 digest from `executable`.
///
/// # Safety
/// `args` must point to a valid [`PJRT_Executable_Receipt_Args`] with a valid `executable`.
// SAFETY: `extern "C"` ABI entrypoint validating `args` and `executable` before reading digest.
#[no_mangle]
pub unsafe extern "C" fn xlaxiom_pjrt_executable_receipt_digest(
    args: *mut PJRT_Executable_Receipt_Args,
) -> PJRT_Error_Code {
    ffi_firewall(|| {
        let args_raw = args;
        let exec_raw = {
            // SAFETY: Caller guarantees `args` is null or a valid `PJRT_Executable_Receipt_Args`.
            let args_ro = unsafe {
                validate_args_const_ptr(
                    args_raw.cast_const(),
                    size_of::<PJRT_Executable_Receipt_Args>(),
                )
            }?;
            args_ro.executable
        };
        if !exec_raw.is_null()
            && !ranges_are_disjoint(
                args_raw.cast::<u8>().cast_const(),
                size_of::<PJRT_Executable_Receipt_Args>(),
                exec_raw.cast::<u8>(),
                size_of::<PJRT_LoadedExecutable>(),
            )
        {
            return Err(PJRT_Error_Code::InvalidArgument);
        }
        let (has_receipt, receipt_sha256) = {
            // SAFETY: `exec_raw` is checked disjoint from `args_raw` and guaranteed null or a live `PJRT_LoadedExecutable`.
            let exec =
                unsafe { validate_args_const_ptr(exec_raw, size_of::<PJRT_LoadedExecutable>()) }?;
            (exec.has_receipt, exec.receipt_sha256)
        };
        if !has_receipt {
            return Err(PJRT_Error_Code::NotFound);
        }
        // SAFETY: `args_raw` was validated above and is strictly disjoint from `exec_raw`.
        let args_mut =
            unsafe { validate_args_ptr(args_raw, size_of::<PJRT_Executable_Receipt_Args>()) }?;
        args_mut.digest_out = receipt_sha256;
        Ok(())
    })
}

/// Executes a compiled [`PJRT_LoadedExecutable`] using either an explicit scratch SRAM slice,
/// the client's SRAM arena, or heap-backed storage.
///
/// # Safety
/// `args` must point to a valid [`PJRT_LoadedExecutable_Execute_Args`] with valid `client`,
/// `executable`, `argument_lists[..num_args]`, `output_lists[..num_outputs]`, and optional
/// `sram_buffer[..sram_size]`.
// SAFETY: `extern "C"` ABI entrypoint validating all pointers, shapes, dtypes, and disjointness
// inside `ffi_firewall`.
#[no_mangle]
pub unsafe extern "C" fn xlaxiom_pjrt_executable_execute(
    args: *mut PJRT_LoadedExecutable_Execute_Args,
) -> PJRT_Error_Code {
    ffi_firewall(|| {
        let args_raw = args;
        // SAFETY: Caller guarantees `args` is null or a valid `PJRT_LoadedExecutable_Execute_Args`.
        let args = unsafe {
            validate_args_ptr(args_raw, size_of::<PJRT_LoadedExecutable_Execute_Args>())
        }?;
        let client_raw = args.client;
        let exec_raw = args.executable;
        let arg_lists_raw = args.argument_lists;
        let num_args = args.num_args;
        let out_lists_raw = args.output_lists;
        let num_outputs = args.num_outputs;
        let sram_raw = args.sram_buffer;
        let sram_size = args.sram_size;

        if !client_raw.is_null()
            && !ranges_are_disjoint(
                args_raw.cast::<u8>(),
                size_of::<PJRT_LoadedExecutable_Execute_Args>(),
                client_raw.cast::<u8>(),
                size_of::<PJRT_Client>(),
            )
        {
            return Err(PJRT_Error_Code::InvalidArgument);
        }
        if !exec_raw.is_null()
            && (!ranges_are_disjoint(
                args_raw.cast::<u8>(),
                size_of::<PJRT_LoadedExecutable_Execute_Args>(),
                exec_raw.cast::<u8>(),
                size_of::<PJRT_LoadedExecutable>(),
            ) || (!client_raw.is_null()
                && !ranges_are_disjoint(
                    client_raw.cast::<u8>(),
                    size_of::<PJRT_Client>(),
                    exec_raw.cast::<u8>(),
                    size_of::<PJRT_LoadedExecutable>(),
                )))
        {
            return Err(PJRT_Error_Code::InvalidArgument);
        }

        // SAFETY: Caller guarantees `args.client` is null or a live `PJRT_Client`.
        let client = unsafe { validate_args_ptr(client_raw, size_of::<PJRT_Client>()) }?;
        // SAFETY: Caller guarantees `args.executable` is null or a live `PJRT_LoadedExecutable`.
        let exec =
            unsafe { validate_args_const_ptr(exec_raw, size_of::<PJRT_LoadedExecutable>()) }?;

        if sram_raw.is_null() && sram_size != 0 {
            return Err(PJRT_Error_Code::InvalidArgument);
        }

        #[cfg(not(feature = "std"))]
        {
            let _ = (
                client,
                exec,
                arg_lists_raw,
                num_args,
                out_lists_raw,
                num_outputs,
            );
            Err(PJRT_Error_Code::Unimplemented)
        }

        #[cfg(feature = "std")]
        {
            if exec.payload.is_null() {
                return Err(PJRT_Error_Code::FailedPrecondition);
            }
            // SAFETY: `exec.payload` was created by `Box::into_raw` on `ExecutablePayload` during
            // `xlaxiom_pjrt_program_compile` and remains immutable until `executable_destroy`.
            let payload = unsafe { &*exec.payload.cast::<ExecutablePayload>() };
            let plan = &payload.plan;

            if num_args != plan.num_inputs || num_outputs != plan.output_slots.len() {
                return Err(PJRT_Error_Code::InvalidArgument);
            }

            // Validate raw slice bounds and all pairwise range disjointness BEFORE materializing
            // any `&[...]` or `&mut [...]` slice references so Miri Stacked Borrows never sees aliases.
            let in_list_bytes = validate_raw_slice_bounds(arg_lists_raw, num_args)?;
            let out_list_bytes =
                validate_raw_slice_bounds(out_lists_raw.cast_const(), num_outputs)?;
            if num_args > 0
                && num_outputs > 0
                && !ranges_are_disjoint(
                    arg_lists_raw.cast::<u8>(),
                    in_list_bytes,
                    out_lists_raw.cast::<u8>(),
                    out_list_bytes,
                )
            {
                return Err(PJRT_Error_Code::InvalidArgument);
            }

            let fixed_meta_ranges = [
                (
                    args_raw.cast::<u8>().cast_const(),
                    size_of::<PJRT_LoadedExecutable_Execute_Args>(),
                ),
                (
                    client_raw.cast::<u8>().cast_const(),
                    size_of::<PJRT_Client>(),
                ),
                (exec_raw.cast::<u8>(), size_of::<PJRT_LoadedExecutable>()),
            ];
            if num_args > 0 {
                ensure_disjoint_from_all(
                    arg_lists_raw.cast::<u8>(),
                    in_list_bytes,
                    &fixed_meta_ranges[..2],
                )?;
            }
            if num_outputs > 0 {
                ensure_disjoint_from_all(
                    out_lists_raw.cast::<u8>(),
                    out_list_bytes,
                    &fixed_meta_ranges,
                )?;
            }

            let sram_bytes = if !sram_raw.is_null() {
                let bytes = validate_raw_slice_bounds(sram_raw.cast_const(), sram_size)?;
                if bytes == 0 {
                    return Err(PJRT_Error_Code::ResourceExhausted);
                }
                ensure_disjoint_from_all(
                    sram_raw.cast_const(),
                    bytes,
                    &[
                        fixed_meta_ranges[0],
                        fixed_meta_ranges[1],
                        fixed_meta_ranges[2],
                        (arg_lists_raw.cast::<u8>(), in_list_bytes),
                        (out_lists_raw.cast::<u8>(), out_list_bytes),
                    ],
                )?;
                bytes
            } else {
                0
            };

            let (arena_free_ptr, arena_free_len) =
                if sram_raw.is_null() && !client.arena_base.is_null() {
                    if client.arena_offset > client.arena_capacity {
                        return Err(PJRT_Error_Code::FailedPrecondition);
                    }
                    let free_len = client.arena_capacity - client.arena_offset;
                    let free_ptr = client.arena_base.wrapping_add(client.arena_offset);
                    if free_len > 0 {
                        ensure_disjoint_from_all(
                            free_ptr.cast_const(),
                            free_len,
                            &[
                                fixed_meta_ranges[0],
                                fixed_meta_ranges[1],
                                fixed_meta_ranges[2],
                                (arg_lists_raw.cast::<u8>(), in_list_bytes),
                                (out_lists_raw.cast::<u8>(), out_list_bytes),
                            ],
                        )?;
                    }
                    (free_ptr.cast_const(), free_len)
                } else {
                    (core::ptr::null(), 0)
                };

            // SAFETY: `arg_lists_raw` passed `validate_raw_slice_bounds` and was verified disjoint
            // from `out_lists_raw`, `args_raw`, `client_raw`, and any active SRAM/arena region.
            let in_buf_ptrs = unsafe { validate_slice_ptr(arg_lists_raw, num_args) }?;

            // Validate every input PJRT_Buffer header and payload against signature & disjointness
            // BEFORE materializing `out_buf_ptrs: &mut [*mut PJRT_Buffer]` or `sram_slice: &mut [u8]`.
            for (idx, &buf_ptr) in in_buf_ptrs.iter().enumerate() {
                if !buf_ptr.is_null() {
                    ensure_disjoint_from_all(
                        buf_ptr.cast::<u8>(),
                        size_of::<PJRT_Buffer>(),
                        &[
                            fixed_meta_ranges[0],
                            fixed_meta_ranges[1],
                            (out_lists_raw.cast::<u8>(), out_list_bytes),
                            (sram_raw.cast_const(), sram_bytes),
                            (arena_free_ptr, arena_free_len),
                        ],
                    )?;
                }
                // SAFETY: `buf_ptr` was checked disjoint from mutable outputs/SRAM and validated here.
                let buf = unsafe { validate_args_const_ptr(buf_ptr, size_of::<PJRT_Buffer>()) }?;
                let buf_ty = PJRT_Buffer_Type::from_u32(buf.buffer_type)
                    .ok_or(PJRT_Error_Code::InvalidArgument)?;
                let dtype = buf_ty.to_dtype()?;
                let spec = &plan.slots[idx];
                if dtype != spec.dtype || buf.rank != spec.rank || buf.byte_len != spec.byte_len {
                    return Err(PJRT_Error_Code::InvalidArgument);
                }
                if buf.dims() != &spec.dims[..spec.rank] {
                    return Err(PJRT_Error_Code::InvalidArgument);
                }
                validate_single_host_buffer(buf.data, buf.byte_len, dtype)?;
                ensure_disjoint_from_all(
                    buf.data,
                    buf.byte_len,
                    &[
                        fixed_meta_ranges[0],
                        fixed_meta_ranges[1],
                        (out_lists_raw.cast::<u8>(), out_list_bytes),
                        (sram_raw.cast_const(), sram_bytes),
                        (arena_free_ptr, arena_free_len),
                    ],
                )?;
            }

            // SAFETY: `out_lists_raw` passed `validate_raw_slice_bounds` and was verified disjoint
            // from all metadata, input pointer lists, input buffers, and active SRAM regions.
            let out_buf_ptrs = unsafe { validate_mut_slice_ptr(out_lists_raw, num_outputs) }?;

            if !sram_raw.is_null() {
                // SAFETY: `sram_raw` passed `validate_raw_slice_bounds` and was verified disjoint
                // from `out_buf_ptrs`, `in_buf_ptrs`, every input header/payload, and metadata structs.
                let sram_slice = unsafe { validate_mut_slice_ptr(sram_raw, sram_size) }?;
                let mut bump = RawSramBump::from_slice(sram_slice);
                execute_plan_in_bump(plan, in_buf_ptrs, out_buf_ptrs, &mut bump)?;
                args.peak_sram_bytes = bump.peak_bytes;
                args.sram_alloc_count = bump.alloc_count;
                return Ok(());
            }

            if !client.arena_base.is_null() {
                let arena_base =
                    NonNull::new(client.arena_base).ok_or(PJRT_Error_Code::FailedPrecondition)?;
                let saved_offset = client.arena_offset;
                let saved_allocs = client.arena_alloc_count;
                // SAFETY: `client.arena_base` covers `client.arena_capacity` writable SRAM bytes
                // and `[arena_offset..arena_capacity)` was verified disjoint from inputs/outputs/args.
                let mut bump = unsafe {
                    RawSramBump::from_raw_parts(
                        arena_base,
                        client.arena_capacity,
                        client.arena_offset,
                        client.arena_peak_bytes,
                        client.arena_alloc_count,
                    )
                };
                if let Err(code) = execute_plan_in_bump(plan, in_buf_ptrs, out_buf_ptrs, &mut bump)
                {
                    client.arena_offset = saved_offset;
                    client.arena_alloc_count = saved_allocs;
                    return Err(code);
                }
                client.arena_offset = bump.offset;
                client.arena_peak_bytes = bump.peak_bytes;
                client.arena_alloc_count = bump.alloc_count;
                args.peak_sram_bytes = client.sram_peak_bytes();
                args.sram_alloc_count = client.sram_alloc_count();
                return Ok(());
            }

            execute_plan_on_heap(plan, in_buf_ptrs, out_buf_ptrs)?;
            args.peak_sram_bytes = 0;
            args.sram_alloc_count = 0;
            Ok(())
        }
    })
}

/// Destroys a [`PJRT_LoadedExecutable`] returned by [`xlaxiom_pjrt_program_compile`].
///
/// # Safety
/// `executable` must be null or a valid pointer previously returned by
/// [`xlaxiom_pjrt_program_compile`] that has not yet been destroyed.
// SAFETY: `extern "C"` ABI entrypoint validating `executable` before freeing payload and handle.
#[no_mangle]
pub unsafe extern "C" fn xlaxiom_pjrt_executable_destroy(
    executable: *mut PJRT_LoadedExecutable,
) -> PJRT_Error_Code {
    ffi_firewall(|| {
        // SAFETY: Caller guarantees `executable` is null or a live `PJRT_LoadedExecutable`.
        let exec_ref =
            unsafe { validate_args_ptr(executable, size_of::<PJRT_LoadedExecutable>()) }?;
        let owned = exec_ref.owned_on_heap;
        let payload = exec_ref.payload;
        #[cfg(feature = "std")]
        if !payload.is_null() {
            // SAFETY: `payload` was allocated via `Box::into_raw` on `ExecutablePayload` in compile.
            unsafe {
                drop(Box::from_raw(payload.cast::<ExecutablePayload>()));
            }
        }
        #[cfg(not(feature = "std"))]
        let _ = payload;

        if owned {
            // SAFETY: `executable` was allocated via `Box::into_raw` during compile.
            unsafe {
                drop(Box::from_raw(executable));
            }
        } else {
            // SAFETY: Non-heap executable handle dropped in place.
            unsafe {
                core::ptr::drop_in_place(executable);
            }
        }
        Ok(())
    })
}

/// Internal test probe verifying the FFI panic firewall catches panics across `extern "C"`.
// SAFETY: `extern "C"` test hook wrapping body inside `ffi_firewall`.
#[doc(hidden)]
#[no_mangle]
pub extern "C" fn xlaxiom_pjrt_panic_firewall_probe(should_panic: bool) -> PJRT_Error_Code {
    ffi_firewall(|| {
        if should_panic {
            panic!("intentional FFI firewall probe panic");
        }
        Ok(())
    })
}

#[cfg(feature = "std")]
fn ensure_disjoint_from_all(
    target_ptr: *const u8,
    target_len: usize,
    ranges: &[(*const u8, usize)],
) -> Result<(), PJRT_Error_Code> {
    for &(ptr, len) in ranges {
        if len > 0 && !ranges_are_disjoint(target_ptr, target_len, ptr, len) {
            return Err(PJRT_Error_Code::InvalidArgument);
        }
    }
    Ok(())
}

#[cfg(feature = "std")]
fn execute_plan_in_bump(
    plan: &CompiledPlan,
    in_buf_ptrs: &[*const PJRT_Buffer],
    out_buf_ptrs: &mut [*mut PJRT_Buffer],
    bump: &mut RawSramBump,
) -> Result<(), PJRT_Error_Code> {
    out_buf_ptrs.fill(core::ptr::null_mut());
    let res = execute_plan_in_bump_inner(plan, in_buf_ptrs, out_buf_ptrs, bump);
    if res.is_err() {
        out_buf_ptrs.fill(core::ptr::null_mut());
    }
    res
}

#[cfg(feature = "std")]
fn execute_plan_in_bump_inner(
    plan: &CompiledPlan,
    in_buf_ptrs: &[*const PJRT_Buffer],
    out_buf_ptrs: &mut [*mut PJRT_Buffer],
    bump: &mut RawSramBump,
) -> Result<(), PJRT_Error_Code> {
    let total_slots = plan.slots.len();
    let table_bytes = total_slots
        .checked_mul(size_of::<*mut u8>())
        .ok_or(PJRT_Error_Code::ResourceExhausted)?;
    let table_raw = bump.alloc_aligned(table_bytes, align_of::<*mut u8>())?;
    let slot_table_ptr = table_raw.as_ptr().cast::<*mut u8>();
    // SAFETY: `slot_table_ptr` was just allocated from `bump` for `total_slots` `*mut u8` entries
    // with `align_of::<*mut u8>()`.
    let slot_table = unsafe { core::slice::from_raw_parts_mut(slot_table_ptr, total_slots) };
    slot_table.fill(core::ptr::null_mut());

    for (idx, &buf_ptr) in in_buf_ptrs.iter().enumerate() {
        // SAFETY: `buf_ptr` was validated in `xlaxiom_pjrt_executable_execute`.
        let buf = unsafe { &*buf_ptr };
        slot_table[idx] = buf.data;
    }

    for (slot_idx, spec) in plan.slots.iter().enumerate().skip(plan.num_inputs) {
        let ptr = bump.alloc_aligned(spec.byte_len, spec.align)?;
        slot_table[slot_idx] = ptr.as_ptr();
    }

    for op in &plan.ops {
        let out_spec = &plan.slots[op.out_slot];
        let out_ptr = slot_table[op.out_slot];
        // SAFETY: Each SSA `out_slot` has a distinct non-overlapping buffer of `out_spec.byte_len`
        // bytes inside `bump`, disjoint from every operand slot read by `read_slot`.
        let out_slice = unsafe { core::slice::from_raw_parts_mut(out_ptr, out_spec.byte_len) };
        let read_slot = |slot_idx: usize| -> &[u8] {
            let spec = &plan.slots[slot_idx];
            let ptr = slot_table[slot_idx];
            // SAFETY: `slot_idx != op.out_slot` (strict SSA topological order), so `ptr` points to
            // an immutable initialized slot buffer disjoint from `out_slice`.
            unsafe { core::slice::from_raw_parts(ptr, spec.byte_len) }
        };
        eval_plan_op(&op.kind, read_slot, out_slice)?;
    }

    for (out_idx, &slot_idx) in plan.output_slots.iter().enumerate() {
        let spec = &plan.slots[slot_idx];
        let hdr_ptr = bump.alloc_aligned(size_of::<PJRT_Buffer>(), align_of::<PJRT_Buffer>())?;
        let data_ptr = bump.alloc_aligned(spec.byte_len, spec.align)?;
        let src_ptr = slot_table[slot_idx];
        // SAFETY: `src_ptr` holds `spec.byte_len` valid output bytes and `data_ptr` is a freshly
        // allocated disjoint SRAM buffer of `spec.byte_len` bytes.
        unsafe {
            core::ptr::copy_nonoverlapping(src_ptr, data_ptr.as_ptr(), spec.byte_len);
        }
        let buf_ptr = hdr_ptr.as_ptr().cast::<PJRT_Buffer>();
        // SAFETY: `buf_ptr` is freshly allocated and aligned for `PJRT_Buffer` in SRAM.
        unsafe {
            core::ptr::write(
                buf_ptr,
                PJRT_Buffer {
                    struct_size: size_of::<PJRT_Buffer>(),
                    buffer_type: PJRT_Buffer_Type::from_dtype(spec.dtype) as u32,
                    rank: spec.rank,
                    dims: spec.dims,
                    data: data_ptr.as_ptr(),
                    byte_len: spec.byte_len,
                    heap_words: 0,
                    owned_on_heap: false,
                },
            );
        }
        out_buf_ptrs[out_idx] = buf_ptr;
    }

    Ok(())
}

#[cfg(feature = "std")]
fn execute_plan_on_heap(
    plan: &CompiledPlan,
    in_buf_ptrs: &[*const PJRT_Buffer],
    out_buf_ptrs: &mut [*mut PJRT_Buffer],
) -> Result<(), PJRT_Error_Code> {
    out_buf_ptrs.fill(core::ptr::null_mut());
    let res = execute_plan_on_heap_inner(plan, in_buf_ptrs, out_buf_ptrs);
    if res.is_err() {
        out_buf_ptrs.fill(core::ptr::null_mut());
    }
    res
}

#[cfg(feature = "std")]
fn execute_plan_on_heap_inner(
    plan: &CompiledPlan,
    in_buf_ptrs: &[*const PJRT_Buffer],
    out_buf_ptrs: &mut [*mut PJRT_Buffer],
) -> Result<(), PJRT_Error_Code> {
    let total_slots = plan.slots.len();
    let mut owned_slots: Vec<Vec<u8>> = Vec::with_capacity(total_slots);
    for (idx, spec) in plan.slots.iter().enumerate() {
        if idx < plan.num_inputs {
            // SAFETY: `in_buf_ptrs[idx]` was validated in `xlaxiom_pjrt_executable_execute`.
            let buf = unsafe { &*in_buf_ptrs[idx] };
            // SAFETY: `buf.data` is valid for `buf.byte_len` bytes.
            let slice = unsafe { core::slice::from_raw_parts(buf.data, buf.byte_len) };
            owned_slots.push(slice.to_vec());
        } else {
            owned_slots.push(vec![0u8; spec.byte_len]);
        }
    }

    for op in &plan.ops {
        let out_len = plan.slots[op.out_slot].byte_len;
        let mut out_tmp = vec![0u8; out_len];
        eval_plan_op(
            &op.kind,
            |slot_idx| owned_slots[slot_idx].as_slice(),
            &mut out_tmp,
        )?;
        owned_slots[op.out_slot] = out_tmp;
    }

    for (out_idx, &slot_idx) in plan.output_slots.iter().enumerate() {
        let spec = &plan.slots[slot_idx];
        let words = spec.byte_len.div_ceil(8).max(1);
        let backing = vec![0u64; words].into_boxed_slice();
        let raw_words = Box::into_raw(backing);
        let data_ptr = raw_words.cast::<u8>();
        let src = owned_slots[slot_idx].as_slice();
        // SAFETY: `data_ptr` is newly heap-allocated for `words * 8 >= spec.byte_len` bytes,
        // completely disjoint from `src`.
        unsafe {
            core::ptr::copy_nonoverlapping(src.as_ptr(), data_ptr, spec.byte_len);
        }
        let buf = Box::new(PJRT_Buffer {
            struct_size: size_of::<PJRT_Buffer>(),
            buffer_type: PJRT_Buffer_Type::from_dtype(spec.dtype) as u32,
            rank: spec.rank,
            dims: spec.dims,
            data: data_ptr,
            byte_len: spec.byte_len,
            heap_words: words,
            owned_on_heap: true,
        });
        out_buf_ptrs[out_idx] = Box::into_raw(buf);
    }

    Ok(())
}
