// SPDX-License-Identifier: Apache-2.0

//! Strict pointer, alignment, overflow, disjoint-range, and FFI panic-firewall validation.

use core::mem::{align_of, offset_of, size_of};

use xlaxiom_core::{DType, Shape};

use crate::abi::{
    PJRT_Api, PJRT_Api_Version, PJRT_Buffer, PJRT_Buffer_FromHostBuffer_Args,
    PJRT_Buffer_ToHostBuffer_Args, PJRT_Buffer_Type, PJRT_Capability_Query_Args, PJRT_Client,
    PJRT_Client_Create_Args, PJRT_Error, PJRT_Error_Code, PJRT_Executable_Receipt_Args,
    PJRT_LoadedExecutable, PJRT_LoadedExecutable_Execute_Args, PJRT_Program_Compile_Args,
    PJRT_MAX_RANK,
};

/// Marker trait for `#[repr(C)]` PJRT ABI structs whose first field at offset 0 is `struct_size: usize`.
///
/// # Safety
/// Implementors MUST be `#[repr(C)]`, have `align_of::<Self>() >= align_of::<usize>()`, and
/// store `struct_size: usize` at byte offset 0.
// SAFETY: Every implementation below is guarded by a compile-time `const` assertion verifying
// `offset_of!(Self, struct_size) == 0` and `align_of::<Self>() >= align_of::<usize>()`.
pub unsafe trait AbiSizedStruct {}

macro_rules! impl_abi_sized_struct {
    ($($ty:ty),* $(,)?) => {
        $(
            const _: () = {
                assert!(offset_of!($ty, struct_size) == 0);
                assert!(align_of::<$ty>() >= align_of::<usize>());
            };
            // SAFETY: Verified above at compile time that `struct_size: usize` sits at offset 0
            // and `align_of::<$ty>() >= align_of::<usize>()`.
            unsafe impl AbiSizedStruct for $ty {}
        )*
    };
}

impl_abi_sized_struct!(
    PJRT_Api_Version,
    PJRT_Error,
    PJRT_Client,
    PJRT_Buffer,
    PJRT_LoadedExecutable,
    PJRT_Client_Create_Args,
    PJRT_Buffer_FromHostBuffer_Args,
    PJRT_Buffer_ToHostBuffer_Args,
    PJRT_Program_Compile_Args,
    PJRT_LoadedExecutable_Execute_Args,
    PJRT_Executable_Receipt_Args,
    PJRT_Capability_Query_Args,
    PJRT_Api,
);

/// Validates a mutable ABI struct pointer before forming `&'a mut T`.
///
/// Checks `!ptr.is_null()`, `ptr.is_aligned()`, `min_struct_size >= size_of::<T>()`, and
/// reads only the leading `struct_size: usize` word first so truncated caller structs are
/// rejected cleanly without forming an out-of-bounds `&mut T`.
///
/// # Safety
/// Any non-null, aligned `ptr` must point to at least one readable `usize` (`struct_size`) and,
/// if `struct_size >= min_struct_size`, to a valid writable `T` disjoint from other mutable refs.
// SAFETY: Marks raw-pointer dereference boundary `unsafe fn`; checks non-null, alignment, and
// leading `struct_size` before forming `&'a mut T`.
pub unsafe fn validate_args_ptr<'a, T: AbiSizedStruct>(
    ptr: *mut T,
    min_struct_size: usize,
) -> Result<&'a mut T, PJRT_Error_Code> {
    if ptr.is_null() || !ptr.is_aligned() || min_struct_size < size_of::<T>() {
        return Err(PJRT_Error_Code::InvalidArgument);
    }
    // SAFETY: `ptr` is non-null, aligned to `align_of::<T>() >= align_of::<usize>()`, and the
    // `AbiSizedStruct` contract places `struct_size: usize` at byte offset 0. Reading only that
    // leading `usize` avoids dereferencing truncated caller structs beyond their allocation.
    let actual_struct_size = unsafe { ptr.cast::<usize>().read() };
    if actual_struct_size < min_struct_size {
        return Err(PJRT_Error_Code::InvalidArgument);
    }
    // SAFETY: `ptr` is non-null, aligned, and `actual_struct_size >= min_struct_size >= size_of::<T>()`
    // guarantees the caller supplied a complete writable `T`.
    Ok(unsafe { &mut *ptr })
}

/// Validates an immutable ABI struct pointer before forming `&'a T`.
///
/// # Safety
/// Any non-null, aligned `ptr` must point to at least one readable `usize` (`struct_size`) and,
/// if `struct_size >= min_struct_size`, to a valid immutable `T` for lifetime `'a`.
// SAFETY: Marks raw-pointer dereference boundary `unsafe fn`; checks non-null, alignment, and
// leading `struct_size` before forming `&'a T`.
pub unsafe fn validate_args_const_ptr<'a, T: AbiSizedStruct>(
    ptr: *const T,
    min_struct_size: usize,
) -> Result<&'a T, PJRT_Error_Code> {
    if ptr.is_null() || !ptr.is_aligned() || min_struct_size < size_of::<T>() {
        return Err(PJRT_Error_Code::InvalidArgument);
    }
    // SAFETY: `ptr` is non-null, aligned to `align_of::<T>() >= align_of::<usize>()`, and
    // `struct_size: usize` is located at byte offset 0 per `AbiSizedStruct`.
    let actual_struct_size = unsafe { ptr.cast::<usize>().read() };
    if actual_struct_size < min_struct_size {
        return Err(PJRT_Error_Code::InvalidArgument);
    }
    // SAFETY: `ptr` is non-null, aligned, and `actual_struct_size >= size_of::<T>()` ensures
    // the full `T` is readable.
    Ok(unsafe { &*ptr })
}

/// Validates raw slice pointer `(ptr, len)` bounds (`len * size_of::<T>() <= isize::MAX as usize`
/// and non-wraparound) without forming a Rust slice reference, returning the total byte length.
pub fn validate_raw_slice_bounds<T>(ptr: *const T, len: usize) -> Result<usize, PJRT_Error_Code> {
    if len == 0 {
        if !ptr.is_null() && !ptr.is_aligned() {
            return Err(PJRT_Error_Code::InvalidArgument);
        }
        return Ok(0);
    }
    if ptr.is_null() || !ptr.is_aligned() {
        return Err(PJRT_Error_Code::InvalidArgument);
    }
    let byte_len = len
        .checked_mul(size_of::<T>())
        .ok_or(PJRT_Error_Code::InvalidArgument)?;
    if byte_len > isize::MAX as usize {
        return Err(PJRT_Error_Code::InvalidArgument);
    }
    let start = ptr as usize;
    start
        .checked_add(byte_len)
        .ok_or(PJRT_Error_Code::InvalidArgument)?;
    Ok(byte_len)
}

/// Validates a non-empty or empty raw slice pointer `(ptr, len)` before creating `&'a [T]`.
///
/// # Safety
/// For `len > 0`, non-null aligned `ptr` must reference `len` initialized `T` elements valid for `'a`.
// SAFETY: Marks raw-slice dereference boundary `unsafe fn`; checks non-null, alignment,
// `byte_len <= isize::MAX`, and non-wraparound before calling `slice::from_raw_parts`.
pub unsafe fn validate_slice_ptr<'a, T>(
    ptr: *const T,
    len: usize,
) -> Result<&'a [T], PJRT_Error_Code> {
    validate_raw_slice_bounds(ptr, len)?;
    if len == 0 {
        return Ok(&[]);
    }
    // SAFETY: `validate_raw_slice_bounds` verified non-null, aligned, `len * size_of::<T>() <= isize::MAX`,
    // and address-space non-wraparound.
    Ok(unsafe { core::slice::from_raw_parts(ptr, len) })
}

/// Validates a non-empty or empty mutable raw slice pointer `(ptr, len)` before creating `&'a mut [T]`.
///
/// # Safety
/// For `len > 0`, non-null aligned `ptr` must reference `len` writable, non-aliased `T` elements
/// valid for `'a`.
// SAFETY: Marks mutable raw-slice dereference boundary `unsafe fn`; checks non-null, alignment,
// `byte_len <= isize::MAX`, and non-wraparound before calling `slice::from_raw_parts_mut`.
pub unsafe fn validate_mut_slice_ptr<'a, T>(
    ptr: *mut T,
    len: usize,
) -> Result<&'a mut [T], PJRT_Error_Code> {
    validate_raw_slice_bounds(ptr.cast_const(), len)?;
    if len == 0 {
        return Ok(&mut []);
    }
    // SAFETY: `validate_raw_slice_bounds` verified non-null, aligned, `len * size_of::<T>() <= isize::MAX`,
    // and address-space non-wraparound.
    Ok(unsafe { core::slice::from_raw_parts_mut(ptr, len) })
}

/// Computes total tensor byte length from raw `dims` without heap allocation, rejecting zero dims
/// (`dim == 0`), rank exceeding [`PJRT_MAX_RANK`], arithmetic overflow, and `byte_len > isize::MAX`.
pub fn checked_dims_byte_len(dims: &[usize], dtype: DType) -> Result<usize, PJRT_Error_Code> {
    if dims.len() > PJRT_MAX_RANK {
        return Err(PJRT_Error_Code::InvalidArgument);
    }
    let mut total_elems: usize = 1;
    for &dim in dims {
        if dim == 0 {
            return Err(PJRT_Error_Code::InvalidArgument);
        }
        total_elems = total_elems
            .checked_mul(dim)
            .ok_or(PJRT_Error_Code::InvalidArgument)?;
    }
    let byte_len = total_elems
        .checked_mul(dtype.byte_width())
        .ok_or(PJRT_Error_Code::InvalidArgument)?;
    if byte_len > isize::MAX as usize {
        return Err(PJRT_Error_Code::InvalidArgument);
    }
    Ok(byte_len)
}

/// Validates source/destination pointer non-nullness, element alignment (`elem_align`), `<= isize::MAX`
/// byte length, address non-wraparound, and strict byte-range disjointness
/// (`src_end <= dst_start || dst_end <= src_start`) for a pre-checked `byte_len` transfer.
pub fn validate_ptrs_byte_len(
    src: *const u8,
    dst: *mut u8,
    byte_len: usize,
    dtype: DType,
) -> Result<usize, PJRT_Error_Code> {
    if src.is_null() || dst.is_null() || byte_len > isize::MAX as usize {
        return Err(PJRT_Error_Code::InvalidArgument);
    }
    let elem_align = PJRT_Buffer_Type::dtype_align(dtype);
    let src_start = src as usize;
    let dst_start = dst as usize;
    if src_start % elem_align != 0 || dst_start % elem_align != 0 {
        return Err(PJRT_Error_Code::InvalidArgument);
    }
    let src_end = src_start
        .checked_add(byte_len)
        .ok_or(PJRT_Error_Code::InvalidArgument)?;
    let dst_end = dst_start
        .checked_add(byte_len)
        .ok_or(PJRT_Error_Code::InvalidArgument)?;
    if !(src_end <= dst_start || dst_end <= src_start) {
        return Err(PJRT_Error_Code::InvalidArgument);
    }
    Ok(byte_len)
}

/// Validates host/device buffer pointers using `xlaxiom_core::Shape::checked_byte_len`, checking
/// non-nullness, `<= isize::MAX` byte length, element alignment (`elem_align`), and non-overlapping
/// byte ranges before `core::ptr::copy_nonoverlapping`.
pub fn validate_host_buffer_bytes(
    src: *const u8,
    dst: *mut u8,
    shape: &Shape,
    dtype: DType,
) -> Result<usize, PJRT_Error_Code> {
    let byte_len = shape
        .checked_byte_len(dtype)
        .map_err(|_| PJRT_Error_Code::InvalidArgument)?;
    validate_ptrs_byte_len(src, dst, byte_len, dtype)
}

/// Validates single source buffer alignment, `<= isize::MAX` length, and non-wraparound bounds.
pub fn validate_single_host_buffer(
    ptr: *const u8,
    byte_len: usize,
    dtype: DType,
) -> Result<(), PJRT_Error_Code> {
    if ptr.is_null() || byte_len > isize::MAX as usize {
        return Err(PJRT_Error_Code::InvalidArgument);
    }
    let elem_align = PJRT_Buffer_Type::dtype_align(dtype);
    let start = ptr as usize;
    if start % elem_align != 0 {
        return Err(PJRT_Error_Code::InvalidArgument);
    }
    start
        .checked_add(byte_len)
        .ok_or(PJRT_Error_Code::InvalidArgument)?;
    Ok(())
}

/// Checks whether two raw byte ranges `[a, a + a_len)` and `[b, b + b_len)` are disjoint.
#[must_use]
pub fn ranges_are_disjoint(a: *const u8, a_len: usize, b: *const u8, b_len: usize) -> bool {
    let a_start = a as usize;
    let b_start = b as usize;
    let Some(a_end) = a_start.checked_add(a_len) else {
        return false;
    };
    let Some(b_end) = b_start.checked_add(b_len) else {
        return false;
    };
    a_end <= b_start || b_end <= a_start
}

/// Wraps FFI entrypoint execution in a panic firewall.
///
/// Under `feature = "std"`, catches any panic via `std::panic::catch_unwind` and converts it
/// into [`PJRT_Error_Code::Internal`] so unwinding never crosses `extern "C"`.
/// Under `#![no_std]`, runs non-panicking `Result`-returning code directly.
#[inline]
pub fn ffi_firewall<F>(f: F) -> PJRT_Error_Code
where
    F: FnOnce() -> Result<(), PJRT_Error_Code>,
{
    #[cfg(feature = "std")]
    {
        match std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)) {
            Ok(Ok(())) => PJRT_Error_Code::Ok,
            Ok(Err(code)) => code,
            Err(_) => PJRT_Error_Code::Internal,
        }
    }
    #[cfg(not(feature = "std"))]
    {
        match f() {
            Ok(()) => PJRT_Error_Code::Ok,
            Err(code) => code,
        }
    }
}

#[cfg(test)]
mod tests {
    use alloc::vec;
    use core::mem::size_of;

    use xlaxiom_core::{DType, Shape};

    use super::{
        checked_dims_byte_len, ffi_firewall, validate_args_ptr, validate_host_buffer_bytes,
    };
    use crate::abi::{PJRT_Client_Create_Args, PJRT_Error_Code, PJRT_Platform_Kind};

    #[test]
    fn validate_args_ptr_rejects_null_unaligned_and_truncated() {
        let null_ptr: *mut PJRT_Client_Create_Args = core::ptr::null_mut();
        // SAFETY: `null_ptr` is null and rejected before any dereference.
        assert_eq!(
            unsafe { validate_args_ptr(null_ptr, size_of::<PJRT_Client_Create_Args>()) }
                .unwrap_err(),
            PJRT_Error_Code::InvalidArgument
        );

        // Unaligned pointer check.
        let mut raw = [0usize; 16];
        let byte_ptr = raw.as_mut_ptr().cast::<u8>();
        // SAFETY: `byte_ptr.add(1)` is within `raw`'s 16-word stack buffer.
        let unaligned = unsafe { byte_ptr.add(1).cast::<PJRT_Client_Create_Args>() };
        // SAFETY: `unaligned` points inside `raw`; rejected by alignment check before dereference.
        assert_eq!(
            unsafe { validate_args_ptr(unaligned, size_of::<PJRT_Client_Create_Args>()) }
                .unwrap_err(),
            PJRT_Error_Code::InvalidArgument
        );

        // Truncated struct containing ONLY the leading `struct_size` word (must pass Miri cleanly!).
        let mut tiny = [size_of::<usize>(); 1];
        let tiny_ptr = tiny.as_mut_ptr().cast::<PJRT_Client_Create_Args>();
        // SAFETY: `tiny_ptr` points to a readable `usize` (`struct_size`) and is rejected before forming `&mut T`.
        assert_eq!(
            unsafe { validate_args_ptr(tiny_ptr, size_of::<PJRT_Client_Create_Args>()) }
                .unwrap_err(),
            PJRT_Error_Code::InvalidArgument
        );

        // Valid struct succeeds.
        let mut valid = PJRT_Client_Create_Args::new(PJRT_Platform_Kind::Cpu);
        // SAFETY: `valid` is a complete stack-allocated `PJRT_Client_Create_Args`.
        let res = unsafe { validate_args_ptr(&mut valid, size_of::<PJRT_Client_Create_Args>()) };
        assert!(res.is_ok());
    }

    #[test]
    fn validate_host_buffer_bytes_checks_overflow_alignment_and_overlap() {
        let shape = Shape::new(vec![4]).unwrap();
        let a = [1.0_f32, 2.0, 3.0, 4.0];
        let mut b = [0.0_f32; 4];

        assert_eq!(
            validate_host_buffer_bytes(
                a.as_ptr().cast::<u8>(),
                b.as_mut_ptr().cast::<u8>(),
                &shape,
                DType::F32
            ),
            Ok(16)
        );

        // Null pointer rejected.
        assert_eq!(
            validate_host_buffer_bytes(
                core::ptr::null(),
                b.as_mut_ptr().cast::<u8>(),
                &shape,
                DType::F32
            ),
            Err(PJRT_Error_Code::InvalidArgument)
        );

        // Unaligned f32 pointer rejected (offset +1 byte).
        let mut unaligned_buf = [0u32; 8];
        // SAFETY: `add(1)` on `u8` pointer stays inside `unaligned_buf` (32 bytes).
        let unaligned_ptr = unsafe { unaligned_buf.as_mut_ptr().cast::<u8>().add(1) };
        assert_eq!(
            validate_host_buffer_bytes(
                unaligned_ptr,
                b.as_mut_ptr().cast::<u8>(),
                &shape,
                DType::F32
            ),
            Err(PJRT_Error_Code::InvalidArgument)
        );

        // Overlapping ranges inside same allocation rejected (`src == dst` and shifted overlap).
        let mut shared = [0.0_f32; 8];
        let s_ptr = shared.as_ptr().cast::<u8>();
        // SAFETY: `add(8)` shifts by 2 `f32` elements inside the 8-element slice, overlapping [0..16] with [8..24].
        let d_ptr = unsafe { shared.as_mut_ptr().cast::<u8>().add(8) };
        assert_eq!(
            validate_host_buffer_bytes(s_ptr, d_ptr, &shape, DType::F32),
            Err(PJRT_Error_Code::InvalidArgument)
        );

        // Disjoint sub-slices inside same allocation succeed (`[0..16)` and `[16..32)`).
        // SAFETY: `add(16)` starts right at `src_end`, cleanly disjoint within `shared`.
        let disjoint_dst = unsafe { shared.as_mut_ptr().cast::<u8>().add(16) };
        assert_eq!(
            validate_host_buffer_bytes(s_ptr, disjoint_dst, &shape, DType::F32),
            Ok(16)
        );

        // Shape overflow rejected cleanly.
        let huge = Shape::new(vec![usize::MAX / 2, 4]).unwrap();
        assert_eq!(
            validate_host_buffer_bytes(
                a.as_ptr().cast::<u8>(),
                b.as_mut_ptr().cast::<u8>(),
                &huge,
                DType::F32
            ),
            Err(PJRT_Error_Code::InvalidArgument)
        );

        // Zero dim rejected by raw dims checker.
        assert_eq!(
            checked_dims_byte_len(&[2, 0, 3], DType::F32),
            Err(PJRT_Error_Code::InvalidArgument)
        );
    }

    #[test]
    fn isize_max_slice_and_byte_bounds_fail_closed() {
        use super::{
            validate_mut_slice_ptr, validate_ptrs_byte_len, validate_single_host_buffer,
            validate_slice_ptr,
        };
        let over_isize = (isize::MAX as usize) + 1;
        let mut backing = [0u8; 16];
        let ptr = backing.as_mut_ptr();

        // SAFETY: `over_isize` exceeds `isize::MAX` and is rejected before constructing any slice.
        unsafe {
            assert_eq!(
                validate_slice_ptr(ptr.cast_const(), over_isize).unwrap_err(),
                PJRT_Error_Code::InvalidArgument
            );
            assert_eq!(
                validate_mut_slice_ptr(ptr, over_isize).unwrap_err(),
                PJRT_Error_Code::InvalidArgument
            );
        }
        assert_eq!(
            checked_dims_byte_len(&[over_isize], DType::Bool),
            Err(PJRT_Error_Code::InvalidArgument)
        );
        assert_eq!(
            validate_single_host_buffer(ptr.cast_const(), over_isize, DType::Bool),
            Err(PJRT_Error_Code::InvalidArgument)
        );
        let mut dst_backing = [0u8; 16];
        assert_eq!(
            validate_ptrs_byte_len(
                ptr.cast_const(),
                dst_backing.as_mut_ptr(),
                over_isize,
                DType::Bool
            ),
            Err(PJRT_Error_Code::InvalidArgument)
        );
        let over_shape = Shape::new(vec![over_isize]).unwrap();
        assert_eq!(
            validate_host_buffer_bytes(
                ptr.cast_const(),
                dst_backing.as_mut_ptr(),
                &over_shape,
                DType::Bool
            ),
            Err(PJRT_Error_Code::InvalidArgument)
        );
    }

    #[cfg(all(feature = "std", not(miri)))]
    #[test]
    fn ffi_firewall_catches_panics_as_internal_error() {
        let code = ffi_firewall(|| {
            panic!("simulated internal FFI fault");
        });
        assert_eq!(code, PJRT_Error_Code::Internal);
    }

    #[test]
    fn ffi_firewall_maps_ok_and_err_cleanly() {
        assert_eq!(ffi_firewall(|| Ok(())), PJRT_Error_Code::Ok);
        assert_eq!(
            ffi_firewall(|| Err(PJRT_Error_Code::Unavailable)),
            PJRT_Error_Code::Unavailable
        );
    }
}
