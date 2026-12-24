// SPDX-License-Identifier: Apache-2.0

//! In-process native shared-library (`cdylib`/`rlib`) C-ABI bridge for XLAxiom.
//!
//! Exports panic-firewalled `extern "C"` functions with strict pointer, alignment,
//! bounds, and disjointness validation for zero-copy Python `ctypes` interop:
//! - [`xlaxiom_capi_version`]
//! - [`xlaxiom_capi_get_pjrt_api`]
//! - [`xlaxiom_capi_max_ulp_f32`]
//! - [`xlaxiom_capi_compile_mlir`]
//! - [`xlaxiom_capi_sram_execute_unary_f32`]

#![deny(unsafe_op_in_unsafe_fn)]

use core::mem::{align_of, size_of};

use xlaxiom_core::ulp_distance_f32;
use xlaxiom_pjrt_abi::{
    compile_mlir_to_json, ffi_firewall, ranges_are_disjoint, validate_mut_slice_ptr,
    validate_raw_slice_bounds, validate_slice_ptr, GetPjrtApi, PJRT_Api, PJRT_Error_Code,
    SramArena,
};

/// Current C-ABI protocol version for `xlaxiom-capi`.
pub const XLAXIOM_CAPI_ABI_VERSION: u32 = 1;

/// Unary opcode constants accepted by [`xlaxiom_capi_sram_execute_unary_f32`].
pub const XLAXIOM_UNARY_OP_ABS: u32 = 0;
/// `f32` IEEE-754 negation (`-x`).
pub const XLAXIOM_UNARY_OP_NEGATE: u32 = 1;
/// `f32` IEEE-754 square root (`sqrt(x)`).
pub const XLAXIOM_UNARY_OP_SQRT: u32 = 2;
/// `f32` exponential (`exp(x)`).
pub const XLAXIOM_UNARY_OP_EXP: u32 = 3;
/// `f32` natural logarithm (`ln(x)`).
pub const XLAXIOM_UNARY_OP_LOG: u32 = 4;
/// `f32` sine (`sin(x)`).
pub const XLAXIOM_UNARY_OP_SIN: u32 = 5;
/// `f32` cosine (`cos(x)`).
pub const XLAXIOM_UNARY_OP_COS: u32 = 6;
/// `f32` hyperbolic tangent (`tanh(x)`).
pub const XLAXIOM_UNARY_OP_TANH: u32 = 7;

/// C-ABI version descriptor returned by [`xlaxiom_capi_version`].
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct XlaxiomCapiVersion {
    /// Crate major version (`CARGO_PKG_VERSION_MAJOR`).
    pub major: u32,
    /// Crate minor version (`CARGO_PKG_VERSION_MINOR`).
    pub minor: u32,
    /// Crate patch version (`CARGO_PKG_VERSION_PATCH`).
    pub patch: u32,
    /// C-ABI protocol version ([`XLAXIOM_CAPI_ABI_VERSION`]).
    pub abi_version: u32,
}

const fn parse_u32_const(raw: &str) -> u32 {
    let bytes = raw.as_bytes();
    let mut acc = 0u32;
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b >= b'0' && b <= b'9' {
            acc = acc * 10 + (b - b'0') as u32;
        }
        i += 1;
    }
    acc
}

/// Validates a non-null, aligned writable pointer to a single `T`.
///
/// # Safety
/// `ptr` must be null or point to a writable, properly initialized `T` for the duration of the call.
// SAFETY: Checks non-null and alignment before returning a mutable reference.
unsafe fn validate_out_scalar_ptr<'a, T>(ptr: *mut T) -> Result<&'a mut T, PJRT_Error_Code> {
    if ptr.is_null() || (ptr as usize) % align_of::<T>() != 0 {
        return Err(PJRT_Error_Code::InvalidArgument);
    }
    // SAFETY: Caller guarantees non-null `ptr` is valid and writable for `size_of::<T>()` bytes,
    // and alignment was verified above.
    Ok(unsafe { &mut *ptr })
}

/// Returns the semantic and ABI version of the loaded `xlaxiom-capi` shared library.
#[no_mangle]
pub extern "C" fn xlaxiom_capi_version() -> XlaxiomCapiVersion {
    XlaxiomCapiVersion {
        major: parse_u32_const(env!("CARGO_PKG_VERSION_MAJOR")),
        minor: parse_u32_const(env!("CARGO_PKG_VERSION_MINOR")),
        patch: parse_u32_const(env!("CARGO_PKG_VERSION_PATCH")),
        abi_version: XLAXIOM_CAPI_ABI_VERSION,
    }
}

/// Returns the static XLAxiom [`PJRT_Api`] C dispatch table pointer.
#[no_mangle]
pub extern "C" fn xlaxiom_capi_get_pjrt_api() -> *const PJRT_Api {
    GetPjrtApi()
}

/// Computes the exact maximum IEEE-754 `f32` ULP distance between `a_ptr[..len]` and
/// `b_ptr[..len]` and writes it to `out_max_ulp`.
///
/// Edge semantics match `xlaxiom_core::ulp_distance_f32` and Python `xlaxiom.ulp.max_ulp_error`:
/// - `len == 0` writes `0`.
/// - `-0.0` vs `+0.0` has distance `0`.
/// - Matching NaNs (quiet or signaling) have distance `0`.
/// - Exactly one NaN produces `u64::MAX` (which Python maps to `float("inf")`).
///
/// # Safety
/// `out_max_ulp` must be null or point to a writable `u64`. When `len > 0`, `a_ptr` and `b_ptr`
/// must point to readable `f32` slices of length `len`, disjoint from `out_max_ulp`.
// SAFETY: `extern "C"` ABI entrypoint validating pointers, alignment, slice bounds, and
// disjointness inside `ffi_firewall` before reading caller buffers.
#[no_mangle]
pub unsafe extern "C" fn xlaxiom_capi_max_ulp_f32(
    a_ptr: *const f32,
    b_ptr: *const f32,
    len: usize,
    out_max_ulp: *mut u64,
) -> PJRT_Error_Code {
    ffi_firewall(|| {
        if out_max_ulp.is_null() || (out_max_ulp as usize) % align_of::<u64>() != 0 {
            return Err(PJRT_Error_Code::InvalidArgument);
        }

        if len == 0 {
            // SAFETY: `out_max_ulp` was validated non-null and aligned above; `len == 0` reads no inputs.
            let out_ref = unsafe { validate_out_scalar_ptr(out_max_ulp) }?;
            *out_ref = 0;
            return Ok(());
        }

        let byte_len = validate_raw_slice_bounds(a_ptr, len)?;
        let _ = validate_raw_slice_bounds(b_ptr, len)?;
        if !ranges_are_disjoint(
            a_ptr.cast::<u8>(),
            byte_len,
            out_max_ulp.cast::<u8>().cast_const(),
            size_of::<u64>(),
        ) || !ranges_are_disjoint(
            b_ptr.cast::<u8>(),
            byte_len,
            out_max_ulp.cast::<u8>().cast_const(),
            size_of::<u64>(),
        ) {
            return Err(PJRT_Error_Code::InvalidArgument);
        }

        // SAFETY: `a_ptr` and `b_ptr` passed alignment, non-null, `isize::MAX` bounds, and
        // disjointness from `out_max_ulp`; shared read-only aliasing between `a` and `b` is valid.
        let a_slice = unsafe { validate_slice_ptr(a_ptr, len) }?;
        // SAFETY: Same invariants as `a_slice`.
        let b_slice = unsafe { validate_slice_ptr(b_ptr, len) }?;

        let mut max_ulp: u64 = 0;
        for (&a, &b) in a_slice.iter().zip(b_slice.iter()) {
            let d = ulp_distance_f32(a, b);
            if d > max_ulp {
                max_ulp = d;
                if max_ulp == u64::MAX {
                    break;
                }
            }
        }

        // SAFETY: `out_max_ulp` is validated non-null, aligned, and disjoint from `a_ptr` and `b_ptr`.
        let out_ref = unsafe { validate_out_scalar_ptr(out_max_ulp) }?;
        *out_ref = max_ulp;
        Ok(())
    })
}

/// Compiles UTF-8 StableHLO/Shardy MLIR text in-process and writes canonical JSON output
/// (`xlaxiom.compile.v1`) into caller-provided `out_json_buf[..out_json_cap]`.
///
/// Always writes the exact required byte length to `*out_json_len` when compilation succeeds.
/// If `out_json_buf` is null or `out_json_cap` is smaller than the serialized JSON, returns
/// [`PJRT_Error_Code::ResourceExhausted`] without overflowing so the caller can allocate the exact
/// required buffer and retry.
///
/// # Safety
/// - `mlir_ptr` must be valid for `mlir_len` readable bytes.
/// - When `hmac_key_len > 0`, `hmac_key_ptr` must be valid for `hmac_key_len` readable bytes;
///   when `hmac_key_len == 0`, `hmac_key_ptr` must be null.
/// - `out_json_len` must point to a writable `usize` disjoint from all input buffers and `out_json_buf`.
/// - When `out_json_cap > 0`, `out_json_buf` must be valid for `out_json_cap` writable bytes
///   disjoint from `mlir_ptr`, `hmac_key_ptr`, and `out_json_len`.
// SAFETY: `extern "C"` ABI entrypoint validating all raw caller pointers, bounds, and pairwise
// disjointness inside `ffi_firewall` with zero panics across FFI.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn xlaxiom_capi_compile_mlir(
    mlir_ptr: *const u8,
    mlir_len: usize,
    hmac_key_ptr: *const u8,
    hmac_key_len: usize,
    enable_egraph: u8,
    out_json_buf: *mut u8,
    out_json_cap: usize,
    out_json_len: *mut usize,
) -> PJRT_Error_Code {
    ffi_firewall(|| {
        if out_json_len.is_null() || (out_json_len as usize) % align_of::<usize>() != 0 {
            return Err(PJRT_Error_Code::InvalidArgument);
        }
        if mlir_len == 0 {
            return Err(PJRT_Error_Code::InvalidArgument);
        }
        let mlir_bytes_len = validate_raw_slice_bounds(mlir_ptr, mlir_len)?;
        if !ranges_are_disjoint(
            mlir_ptr,
            mlir_bytes_len,
            out_json_len.cast::<u8>().cast_const(),
            size_of::<usize>(),
        ) {
            return Err(PJRT_Error_Code::InvalidArgument);
        }

        let has_hmac = if hmac_key_ptr.is_null() {
            if hmac_key_len != 0 {
                return Err(PJRT_Error_Code::InvalidArgument);
            }
            false
        } else {
            if hmac_key_len == 0 {
                return Err(PJRT_Error_Code::InvalidArgument);
            }
            let key_bytes_len = validate_raw_slice_bounds(hmac_key_ptr, hmac_key_len)?;
            if !ranges_are_disjoint(
                hmac_key_ptr,
                key_bytes_len,
                out_json_len.cast::<u8>().cast_const(),
                size_of::<usize>(),
            ) {
                return Err(PJRT_Error_Code::InvalidArgument);
            }
            true
        };

        if out_json_buf.is_null() && out_json_cap != 0 {
            return Err(PJRT_Error_Code::InvalidArgument);
        }
        if !out_json_buf.is_null() && out_json_cap > 0 {
            let out_bytes_len = validate_raw_slice_bounds(out_json_buf.cast_const(), out_json_cap)?;
            if !ranges_are_disjoint(
                out_json_buf.cast_const(),
                out_bytes_len,
                out_json_len.cast::<u8>().cast_const(),
                size_of::<usize>(),
            ) || !ranges_are_disjoint(
                out_json_buf.cast_const(),
                out_bytes_len,
                mlir_ptr,
                mlir_len,
            ) || (has_hmac
                && !ranges_are_disjoint(
                    out_json_buf.cast_const(),
                    out_bytes_len,
                    hmac_key_ptr,
                    hmac_key_len,
                ))
            {
                return Err(PJRT_Error_Code::InvalidArgument);
            }
        }

        // SAFETY: `mlir_ptr` was validated non-null, in-bounds, and disjoint from writable outputs.
        let mlir_bytes = unsafe { validate_slice_ptr(mlir_ptr, mlir_len) }?;
        let mlir_text =
            core::str::from_utf8(mlir_bytes).map_err(|_| PJRT_Error_Code::InvalidArgument)?;

        let hmac_slice: Option<&[u8]> = if has_hmac {
            // SAFETY: `hmac_key_ptr` was validated non-null, in-bounds, and disjoint from outputs.
            Some(unsafe { validate_slice_ptr(hmac_key_ptr, hmac_key_len) }?)
        } else {
            None
        };

        let json_val = compile_mlir_to_json(mlir_text, hmac_slice, None, enable_egraph != 0)
            .map_err(|_| PJRT_Error_Code::InvalidArgument)?;
        let canonical = json_val.to_canonical_json();
        let canonical_bytes = canonical.as_bytes();

        // SAFETY: `out_json_len` was validated non-null, aligned, and disjoint from all other buffers.
        let len_ref = unsafe { validate_out_scalar_ptr(out_json_len) }?;
        *len_ref = canonical_bytes.len();

        if out_json_buf.is_null() || out_json_cap < canonical_bytes.len() {
            return Err(PJRT_Error_Code::ResourceExhausted);
        }

        // SAFETY: `out_json_buf` is non-null, writable for `out_json_cap >= canonical_bytes.len()`,
        // and disjoint from `canonical_bytes` (owned Rust buffer).
        unsafe {
            core::ptr::copy_nonoverlapping(
                canonical_bytes.as_ptr(),
                out_json_buf,
                canonical_bytes.len(),
            );
        }
        Ok(())
    })
}

#[inline]
fn eval_unary_f32(op_code: u32, v: f32) -> Result<f32, PJRT_Error_Code> {
    match op_code {
        XLAXIOM_UNARY_OP_ABS => Ok(v.abs()),
        XLAXIOM_UNARY_OP_NEGATE => Ok(-v),
        XLAXIOM_UNARY_OP_SQRT => Ok(v.sqrt()),
        XLAXIOM_UNARY_OP_EXP => Ok(v.exp()),
        XLAXIOM_UNARY_OP_LOG => Ok(v.ln()),
        XLAXIOM_UNARY_OP_SIN => Ok(v.sin()),
        XLAXIOM_UNARY_OP_COS => Ok(v.cos()),
        XLAXIOM_UNARY_OP_TANH => Ok(v.tanh()),
        _ => Err(PJRT_Error_Code::InvalidArgument),
    }
}

/// Executes a unary `f32` kernel strictly inside a caller-provided SRAM arena (`sram_buf[..sram_cap]`)
/// with zero heap allocations.
///
/// # Safety
/// - When `len > 0`, `input_ptr` and `output_ptr` must be valid, aligned, disjoint `f32` buffers
///   of `len` elements.
/// - `sram_buf` must be valid for `sram_cap` writable bytes (or null when `sram_cap == 0`),
///   disjoint from `input_ptr`, `output_ptr`, and `out_peak_sram_bytes`.
/// - `out_peak_sram_bytes` may be null or point to a writable `usize` disjoint from all buffers.
// SAFETY: `extern "C"` ABI entrypoint validating pointers, alignment, bounds, and disjointness
// inside `ffi_firewall`, then staging computation exclusively in caller-provided `SramArena`.
#[no_mangle]
pub unsafe extern "C" fn xlaxiom_capi_sram_execute_unary_f32(
    op_code: u32,
    input_ptr: *const f32,
    output_ptr: *mut f32,
    len: usize,
    sram_buf: *mut u8,
    sram_cap: usize,
    out_peak_sram_bytes: *mut usize,
) -> PJRT_Error_Code {
    ffi_firewall(|| {
        // Validate opcode upfront even when `len == 0`.
        let _ = eval_unary_f32(op_code, 0.0)?;

        if !out_peak_sram_bytes.is_null()
            && (out_peak_sram_bytes as usize) % align_of::<usize>() != 0
        {
            return Err(PJRT_Error_Code::InvalidArgument);
        }
        if sram_buf.is_null() && sram_cap != 0 {
            return Err(PJRT_Error_Code::InvalidArgument);
        }
        if !sram_buf.is_null() && sram_cap > 0 {
            let sram_bytes = validate_raw_slice_bounds(sram_buf.cast_const(), sram_cap)?;
            if !out_peak_sram_bytes.is_null()
                && !ranges_are_disjoint(
                    sram_buf.cast_const(),
                    sram_bytes,
                    out_peak_sram_bytes.cast::<u8>().cast_const(),
                    size_of::<usize>(),
                )
            {
                return Err(PJRT_Error_Code::InvalidArgument);
            }
        }

        if len == 0 {
            if !out_peak_sram_bytes.is_null() {
                // SAFETY: `out_peak_sram_bytes` is non-null, aligned, and disjoint from SRAM.
                let peak_ref = unsafe { validate_out_scalar_ptr(out_peak_sram_bytes) }?;
                *peak_ref = 0;
            }
            return Ok(());
        }

        let elem_bytes = validate_raw_slice_bounds(input_ptr, len)?;
        let _ = validate_raw_slice_bounds(output_ptr.cast_const(), len)?;
        if !ranges_are_disjoint(
            input_ptr.cast::<u8>(),
            elem_bytes,
            output_ptr.cast::<u8>().cast_const(),
            elem_bytes,
        ) {
            return Err(PJRT_Error_Code::InvalidArgument);
        }
        if !out_peak_sram_bytes.is_null()
            && (!ranges_are_disjoint(
                input_ptr.cast::<u8>(),
                elem_bytes,
                out_peak_sram_bytes.cast::<u8>().cast_const(),
                size_of::<usize>(),
            ) || !ranges_are_disjoint(
                output_ptr.cast::<u8>().cast_const(),
                elem_bytes,
                out_peak_sram_bytes.cast::<u8>().cast_const(),
                size_of::<usize>(),
            ))
        {
            return Err(PJRT_Error_Code::InvalidArgument);
        }
        if sram_buf.is_null() || sram_cap == 0 {
            return Err(PJRT_Error_Code::ResourceExhausted);
        }
        if !ranges_are_disjoint(
            sram_buf.cast_const(),
            sram_cap,
            input_ptr.cast::<u8>(),
            elem_bytes,
        ) || !ranges_are_disjoint(
            sram_buf.cast_const(),
            sram_cap,
            output_ptr.cast::<u8>().cast_const(),
            elem_bytes,
        ) {
            return Err(PJRT_Error_Code::InvalidArgument);
        }

        // SAFETY: `sram_buf`, `input_ptr`, and `output_ptr` have all been validated for non-null,
        // alignment, bounds (`<= isize::MAX`), and full pairwise disjointness.
        let sram_slice = unsafe { validate_mut_slice_ptr(sram_buf, sram_cap) }?;
        // SAFETY: Validated non-null, aligned, in-bounds, and disjoint from writable buffers.
        let in_slice = unsafe { validate_slice_ptr(input_ptr, len) }?;
        // SAFETY: Validated non-null, aligned, in-bounds, and disjoint from all other buffers.
        let out_slice = unsafe { validate_mut_slice_ptr(output_ptr, len) }?;

        let mut arena = SramArena::new(sram_slice);
        let scratch = arena.alloc_slice_zeroed::<f32>(len)?;
        for (dst, &src) in scratch.iter_mut().zip(in_slice.iter()) {
            *dst = eval_unary_f32(op_code, src)?;
        }
        out_slice.copy_from_slice(scratch);
        let peak = arena.peak_bytes();

        if !out_peak_sram_bytes.is_null() {
            // SAFETY: Validated non-null, aligned, and disjoint from all other buffers.
            let peak_ref = unsafe { validate_out_scalar_ptr(out_peak_sram_bytes) }?;
            *peak_ref = peak;
        }
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use core::ptr;

    use xlaxiom_pjrt_abi::PJRT_Error_Code;

    use super::{
        xlaxiom_capi_compile_mlir, xlaxiom_capi_get_pjrt_api, xlaxiom_capi_max_ulp_f32,
        xlaxiom_capi_sram_execute_unary_f32, xlaxiom_capi_version, XLAXIOM_CAPI_ABI_VERSION,
        XLAXIOM_UNARY_OP_ABS, XLAXIOM_UNARY_OP_NEGATE,
    };

    const SAMPLE_MLIR: &str = "\
module @xlaxiom {
  func.func @main(%arg0: tensor<4xf32>, %arg1: tensor<4xf32>) -> tensor<4xf32> {
    %v0 = stablehlo.add %arg0, %arg1 : tensor<4xf32>
    %v1 = stablehlo.add %arg0, %arg1 : tensor<4xf32>
    %v2 = stablehlo.multiply %v0, %v1 : tensor<4xf32>
    return %v2 : tensor<4xf32>
  }
}
";

    #[test]
    fn capi_version_and_pjrt_api_dispatch_table() {
        let ver = xlaxiom_capi_version();
        assert_eq!(ver.abi_version, XLAXIOM_CAPI_ABI_VERSION);
        assert!(ver.major >= 3);

        let api_ptr = xlaxiom_capi_get_pjrt_api();
        assert!(!api_ptr.is_null());
        // SAFETY: `xlaxiom_capi_get_pjrt_api` returns the immutable `'static` `PJRT_API` table.
        let api = unsafe { &*api_ptr };
        assert_eq!(
            api.struct_size,
            core::mem::size_of::<xlaxiom_pjrt_abi::PJRT_Api>()
        );
    }

    #[test]
    fn capi_max_ulp_f32_edges_and_pointer_validation() {
        let a = [
            0.0_f32,
            -0.0_f32,
            f32::from_bits(1),
            -f32::from_bits(1),
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
            f32::from_bits(0x7f80_0001), // signaling NaN
        ];
        let b = [
            -0.0_f32,
            0.0_f32,
            0.0_f32,
            f32::from_bits(1),
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::from_bits(0x7fc0_1234),
            f32::NAN,
        ];
        let mut out_ulp: u64 = 999;

        // SAFETY: Valid aligned arrays and disjoint `out_ulp`.
        let code =
            unsafe { xlaxiom_capi_max_ulp_f32(a.as_ptr(), b.as_ptr(), a.len(), &mut out_ulp) };
        assert_eq!(code, PJRT_Error_Code::Ok);
        assert_eq!(out_ulp, 2);

        // Exactly one NaN -> u64::MAX
        let one_nan_a = [f32::NAN];
        let one_nan_b = [1.0_f32];
        // SAFETY: Valid 1-element slices and disjoint `out_ulp`.
        let code = unsafe {
            xlaxiom_capi_max_ulp_f32(one_nan_a.as_ptr(), one_nan_b.as_ptr(), 1, &mut out_ulp)
        };
        assert_eq!(code, PJRT_Error_Code::Ok);
        assert_eq!(out_ulp, u64::MAX);

        // Empty slice allows null input pointers and yields 0.
        // SAFETY: `len == 0` with valid `out_ulp`.
        let code = unsafe { xlaxiom_capi_max_ulp_f32(ptr::null(), ptr::null(), 0, &mut out_ulp) };
        assert_eq!(code, PJRT_Error_Code::Ok);
        assert_eq!(out_ulp, 0);

        // Null output pointer or null non-empty input fails closed.
        // SAFETY: Testing fail-closed null rejection.
        assert_eq!(
            unsafe { xlaxiom_capi_max_ulp_f32(a.as_ptr(), b.as_ptr(), a.len(), ptr::null_mut()) },
            PJRT_Error_Code::InvalidArgument
        );
        // SAFETY: Testing fail-closed null input rejection.
        assert_eq!(
            unsafe { xlaxiom_capi_max_ulp_f32(ptr::null(), b.as_ptr(), 1, &mut out_ulp) },
            PJRT_Error_Code::InvalidArgument
        );
    }

    #[test]
    fn capi_compile_mlir_size_query_compile_and_invalid_args() {
        let mlir = SAMPLE_MLIR.as_bytes();
        let key = b"capi-test-hmac-key";
        let mut needed_len: usize = 0;

        // Step 1: size query with null output buffer returns ResourceExhausted + required length.
        // SAFETY: Valid MLIR and key slices, null output buffer for size query.
        let probe = unsafe {
            xlaxiom_capi_compile_mlir(
                mlir.as_ptr(),
                mlir.len(),
                key.as_ptr(),
                key.len(),
                1,
                ptr::null_mut(),
                0,
                &mut needed_len,
            )
        };
        assert_eq!(probe, PJRT_Error_Code::ResourceExhausted);
        assert!(needed_len > 64);

        // Step 2: allocate exact buffer and compile in-process.
        let mut out_buf = vec![0u8; needed_len];
        let mut written_len: usize = 0;
        // SAFETY: Valid MLIR, key, and disjoint output buffer of exact required length.
        let rc = unsafe {
            xlaxiom_capi_compile_mlir(
                mlir.as_ptr(),
                mlir.len(),
                key.as_ptr(),
                key.len(),
                1,
                out_buf.as_mut_ptr(),
                out_buf.len(),
                &mut written_len,
            )
        };
        assert_eq!(rc, PJRT_Error_Code::Ok);
        assert_eq!(written_len, needed_len);
        let json_text = core::str::from_utf8(&out_buf[..written_len]).expect("valid UTF-8");
        assert!(json_text.contains("\"schema_version\":\"xlaxiom.compile.v1\""));
        assert!(json_text.contains("\"pass_count\":5"));

        // Invalid UTF-8 or invalid HMAC pointer/len pair fails closed.
        let bad_utf8 = [0xffu8, 0xfeu8];
        // SAFETY: Testing invalid UTF-8 rejection.
        assert_eq!(
            unsafe {
                xlaxiom_capi_compile_mlir(
                    bad_utf8.as_ptr(),
                    bad_utf8.len(),
                    ptr::null(),
                    0,
                    1,
                    out_buf.as_mut_ptr(),
                    out_buf.len(),
                    &mut written_len,
                )
            },
            PJRT_Error_Code::InvalidArgument
        );
        // SAFETY: Testing null key with non-zero length rejection.
        assert_eq!(
            unsafe {
                xlaxiom_capi_compile_mlir(
                    mlir.as_ptr(),
                    mlir.len(),
                    ptr::null(),
                    4,
                    1,
                    out_buf.as_mut_ptr(),
                    out_buf.len(),
                    &mut written_len,
                )
            },
            PJRT_Error_Code::InvalidArgument
        );
    }

    #[test]
    fn capi_sram_execute_unary_f32_zero_heap_and_bounds() {
        let input = [
            -0.0_f32,
            -3.5_f32,
            f32::from_bits(0x8000_0001),
            f32::NEG_INFINITY,
        ];
        let mut output = [0.0_f32; 4];
        let mut sram = [0u8; 64];
        let mut peak: usize = 0;

        // SAFETY: All slices and scalar outputs are valid, aligned, and pairwise disjoint.
        let rc = unsafe {
            xlaxiom_capi_sram_execute_unary_f32(
                XLAXIOM_UNARY_OP_NEGATE,
                input.as_ptr(),
                output.as_mut_ptr(),
                input.len(),
                sram.as_mut_ptr(),
                sram.len(),
                &mut peak,
            )
        };
        assert_eq!(rc, PJRT_Error_Code::Ok);
        assert!(peak >= 16);
        assert_eq!(output[0].to_bits(), 0x0000_0000); // -(-0.0) == +0.0
        assert_eq!(output[1], 3.5_f32);
        assert_eq!(output[2].to_bits(), 0x0000_0001); // subnormal preserved
        assert_eq!(output[3], f32::INFINITY);

        // Insufficient SRAM fails closed with ResourceExhausted.
        let mut tiny_sram = [0u8; 8];
        // SAFETY: Testing small SRAM OOM rejection.
        let oom = unsafe {
            xlaxiom_capi_sram_execute_unary_f32(
                XLAXIOM_UNARY_OP_ABS,
                input.as_ptr(),
                output.as_mut_ptr(),
                input.len(),
                tiny_sram.as_mut_ptr(),
                tiny_sram.len(),
                &mut peak,
            )
        };
        assert_eq!(oom, PJRT_Error_Code::ResourceExhausted);

        // Invalid opcode fails closed.
        // SAFETY: Testing invalid opcode rejection.
        let bad_op = unsafe {
            xlaxiom_capi_sram_execute_unary_f32(
                99,
                input.as_ptr(),
                output.as_mut_ptr(),
                input.len(),
                sram.as_mut_ptr(),
                sram.len(),
                &mut peak,
            )
        };
        assert_eq!(bad_op, PJRT_Error_Code::InvalidArgument);

        // Overlapping input and output fails closed.
        let mut aliased = [1.0_f32, 2.0_f32];
        // SAFETY: Testing overlap rejection; function validates disjointness before dereferencing.
        let overlap = unsafe {
            xlaxiom_capi_sram_execute_unary_f32(
                XLAXIOM_UNARY_OP_ABS,
                aliased.as_ptr(),
                aliased.as_mut_ptr(),
                aliased.len(),
                sram.as_mut_ptr(),
                sram.len(),
                ptr::null_mut(),
            )
        };
        assert_eq!(overlap, PJRT_Error_Code::InvalidArgument);
    }
}
