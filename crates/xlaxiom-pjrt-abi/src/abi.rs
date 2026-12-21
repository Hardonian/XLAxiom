// SPDX-License-Identifier: Apache-2.0

//! C ABI definitions and compile-time layout assertions for the XLAxiom PJRT plugin.

#![allow(non_camel_case_types)]

use core::ffi::c_void;
use core::fmt;
use core::mem::{align_of, offset_of, size_of};

use xlaxiom_core::DType;

/// Maximum tensor rank supported in inline zero-heap [`PJRT_Buffer`] descriptors.
pub const PJRT_MAX_RANK: usize = 8;

/// XLAxiom PJRT C API major version.
pub const PJRT_API_MAJOR: i32 = 0;

/// XLAxiom PJRT C API minor version.
pub const PJRT_API_MINOR: i32 = 64;

/// ABI version for [`PJRT_Capability_Query_Args`] forward-compatible negotiation.
pub const PJRT_CAPABILITY_QUERY_ABI_VERSION: u32 = 1;

/// PJRT status / error codes mirroring OpenXLA `PJRT_Error_Code`.
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PJRT_Error_Code {
    Ok = 0,
    Cancelled = 1,
    Unknown = 2,
    InvalidArgument = 3,
    DeadlineExceeded = 4,
    NotFound = 5,
    AlreadyExists = 6,
    PermissionDenied = 7,
    ResourceExhausted = 8,
    FailedPrecondition = 9,
    Aborted = 10,
    OutOfRange = 11,
    Unimplemented = 12,
    Internal = 13,
    Unavailable = 14,
    DataLoss = 15,
    Unauthenticated = 16,
}

impl PJRT_Error_Code {
    /// Converts a raw `i32` discriminant to [`PJRT_Error_Code`] if valid.
    #[must_use]
    pub const fn from_i32(code: i32) -> Option<Self> {
        match code {
            0 => Some(Self::Ok),
            1 => Some(Self::Cancelled),
            2 => Some(Self::Unknown),
            3 => Some(Self::InvalidArgument),
            4 => Some(Self::DeadlineExceeded),
            5 => Some(Self::NotFound),
            6 => Some(Self::AlreadyExists),
            7 => Some(Self::PermissionDenied),
            8 => Some(Self::ResourceExhausted),
            9 => Some(Self::FailedPrecondition),
            10 => Some(Self::Aborted),
            11 => Some(Self::OutOfRange),
            12 => Some(Self::Unimplemented),
            13 => Some(Self::Internal),
            14 => Some(Self::Unavailable),
            15 => Some(Self::DataLoss),
            16 => Some(Self::Unauthenticated),
            _ => None,
        }
    }

    /// Returns the raw `i32` error code.
    #[must_use]
    pub const fn as_i32(self) -> i32 {
        self as i32
    }

    /// Returns a static human-readable status label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Ok => "OK",
            Self::Cancelled => "CANCELLED",
            Self::Unknown => "UNKNOWN",
            Self::InvalidArgument => "INVALID_ARGUMENT",
            Self::DeadlineExceeded => "DEADLINE_EXCEEDED",
            Self::NotFound => "NOT_FOUND",
            Self::AlreadyExists => "ALREADY_EXISTS",
            Self::PermissionDenied => "PERMISSION_DENIED",
            Self::ResourceExhausted => "RESOURCE_EXHAUSTED",
            Self::FailedPrecondition => "FAILED_PRECONDITION",
            Self::Aborted => "ABORTED",
            Self::OutOfRange => "OUT_OF_RANGE",
            Self::Unimplemented => "UNIMPLEMENTED",
            Self::Internal => "INTERNAL",
            Self::Unavailable => "UNAVAILABLE",
            Self::DataLoss => "DATA_LOSS",
            Self::Unauthenticated => "UNAUTHENTICATED",
        }
    }
}

impl fmt::Display for PJRT_Error_Code {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// PJRT scalar element types mirroring OpenXLA `PJRT_Buffer_Type`.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PJRT_Buffer_Type {
    Invalid = 0,
    Pred = 1,
    S32 = 4,
    S64 = 5,
    F16 = 10,
    F32 = 11,
    F64 = 12,
    BF16 = 16,
}

impl PJRT_Buffer_Type {
    /// Parses a raw `u32` element type tag into [`PJRT_Buffer_Type`].
    #[must_use]
    pub const fn from_u32(raw: u32) -> Option<Self> {
        match raw {
            0 => Some(Self::Invalid),
            1 => Some(Self::Pred),
            4 => Some(Self::S32),
            5 => Some(Self::S64),
            10 => Some(Self::F16),
            11 => Some(Self::F32),
            12 => Some(Self::F64),
            16 => Some(Self::BF16),
            _ => None,
        }
    }

    /// Maps to [`xlaxiom_core::DType`], rejecting [`Self::Invalid`].
    pub const fn to_dtype(self) -> Result<DType, PJRT_Error_Code> {
        match self {
            Self::Invalid => Err(PJRT_Error_Code::InvalidArgument),
            Self::Pred => Ok(DType::Bool),
            Self::S32 => Ok(DType::I32),
            Self::S64 => Ok(DType::I64),
            Self::F16 => Ok(DType::F16),
            Self::F32 => Ok(DType::F32),
            Self::F64 => Ok(DType::F64),
            Self::BF16 => Ok(DType::BF16),
        }
    }

    /// Maps a [`DType`] to its PJRT buffer element type.
    #[must_use]
    pub const fn from_dtype(dtype: DType) -> Self {
        match dtype {
            DType::Bool => Self::Pred,
            DType::I32 => Self::S32,
            DType::I64 => Self::S64,
            DType::F16 => Self::F16,
            DType::F32 => Self::F32,
            DType::F64 => Self::F64,
            DType::BF16 => Self::BF16,
        }
    }

    /// Minimum required alignment in bytes for host/device element storage.
    #[must_use]
    pub const fn dtype_align(dtype: DType) -> usize {
        dtype.byte_width()
    }
}

/// Requested execution hardware placement platform.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PJRT_Platform_Kind {
    Cpu = 1,
    Cuda = 2,
    Tpu = 3,
    Rocm = 4,
}

impl PJRT_Platform_Kind {
    /// Parses a raw `u32` platform identifier.
    #[must_use]
    pub const fn from_u32(raw: u32) -> Option<Self> {
        match raw {
            1 => Some(Self::Cpu),
            2 => Some(Self::Cuda),
            3 => Some(Self::Tpu),
            4 => Some(Self::Rocm),
            _ => None,
        }
    }
}

/// PJRT plugin ABI version descriptor.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PJRT_Api_Version {
    pub struct_size: usize,
    pub major_version: i32,
    pub minor_version: i32,
}

impl PJRT_Api_Version {
    /// Canonical XLAxiom PJRT API version constant.
    pub const CURRENT: Self = Self {
        struct_size: size_of::<Self>(),
        major_version: PJRT_API_MAJOR,
        minor_version: PJRT_API_MINOR,
    };
}

/// Static-message PJRT error descriptor (`#[repr(C)]`, zero heap allocation).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PJRT_Error {
    pub struct_size: usize,
    pub code: i32,
    pub message: *const u8,
    pub message_len: usize,
}

impl PJRT_Error {
    /// Constructs a static-message [`PJRT_Error`] from a [`PJRT_Error_Code`].
    #[must_use]
    pub const fn from_code(code: PJRT_Error_Code) -> Self {
        let msg = code.as_str();
        Self {
            struct_size: size_of::<Self>(),
            code: code.as_i32(),
            message: msg.as_ptr(),
            message_len: msg.len(),
        }
    }
}

/// Opaque PJRT client handle supporting heap-backed and caller-owned SRAM-backed placement.
#[repr(C)]
#[derive(Debug)]
pub struct PJRT_Client {
    pub struct_size: usize,
    pub platform_kind: u32,
    pub owned_on_heap: bool,
    pub(crate) arena_base: *mut u8,
    pub(crate) arena_capacity: usize,
    pub(crate) arena_offset: usize,
    pub(crate) arena_peak_bytes: usize,
    pub(crate) arena_alloc_count: usize,
    pub(crate) arena_total_budget: usize,
    pub(crate) arena_header_bytes: usize,
}

impl PJRT_Client {
    /// Returns the total SRAM budget in bytes (`0` for heap-backed clients).
    #[must_use]
    pub const fn sram_budget_bytes(&self) -> usize {
        self.arena_total_budget
    }

    /// Returns the current SRAM bytes used (`0` for heap-backed clients).
    #[must_use]
    pub fn sram_used_bytes(&self) -> usize {
        if self.arena_base.is_null() {
            0
        } else {
            self.arena_header_bytes.saturating_add(self.arena_offset)
        }
    }

    /// Returns the peak SRAM bytes observed (`0` for heap-backed clients).
    #[must_use]
    pub fn sram_peak_bytes(&self) -> usize {
        if self.arena_base.is_null() {
            0
        } else {
            self.arena_header_bytes
                .saturating_add(self.arena_peak_bytes)
        }
    }

    /// Returns the number of allocations satisfied from the client SRAM arena.
    #[must_use]
    pub const fn sram_alloc_count(&self) -> usize {
        self.arena_alloc_count
    }
}

/// Opaque PJRT tensor buffer handle storing tensor metadata inline with zero heap indirection.
#[repr(C)]
#[derive(Debug)]
pub struct PJRT_Buffer {
    pub struct_size: usize,
    pub buffer_type: u32,
    pub rank: usize,
    pub dims: [usize; PJRT_MAX_RANK],
    pub(crate) data: *mut u8,
    pub byte_len: usize,
    pub(crate) heap_words: usize,
    pub owned_on_heap: bool,
}

impl PJRT_Buffer {
    /// Returns the validated tensor dimensions slice.
    #[must_use]
    pub fn dims(&self) -> &[usize] {
        let len = self.rank.min(PJRT_MAX_RANK);
        &self.dims[..len]
    }
}

/// Opaque PJRT compiled executable handle carrying optional receipt commitment and compiled plan.
#[repr(C)]
#[derive(Debug)]
pub struct PJRT_LoadedExecutable {
    pub struct_size: usize,
    pub receipt_sha256: [u8; 32],
    pub has_receipt: bool,
    pub owned_on_heap: bool,
    pub(crate) payload: *mut c_void,
}

impl PJRT_LoadedExecutable {
    /// Constructs an empty uncompiled [`PJRT_LoadedExecutable`] descriptor.
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            struct_size: size_of::<Self>(),
            receipt_sha256: [0u8; 32],
            has_receipt: false,
            owned_on_heap: false,
            payload: core::ptr::null_mut(),
        }
    }
}

/// Arguments for `xlaxiom_pjrt_client_create`.
#[repr(C)]
#[derive(Debug)]
pub struct PJRT_Client_Create_Args {
    pub struct_size: usize,
    pub platform_kind: u32,
    pub sram_buffer: *mut u8,
    pub sram_size: usize,
    pub client: *mut PJRT_Client,
}

impl PJRT_Client_Create_Args {
    /// Creates heap-backed client creation arguments for `platform`.
    #[must_use]
    pub const fn new(platform: PJRT_Platform_Kind) -> Self {
        Self {
            struct_size: size_of::<Self>(),
            platform_kind: platform as u32,
            sram_buffer: core::ptr::null_mut(),
            sram_size: 0,
            client: core::ptr::null_mut(),
        }
    }

    /// Creates SRAM-backed client creation arguments backed exclusively by `sram_slice`.
    #[must_use]
    pub fn with_sram(platform: PJRT_Platform_Kind, sram_slice: &mut [u8]) -> Self {
        Self {
            struct_size: size_of::<Self>(),
            platform_kind: platform as u32,
            sram_buffer: sram_slice.as_mut_ptr(),
            sram_size: sram_slice.len(),
            client: core::ptr::null_mut(),
        }
    }
}

/// Arguments for `xlaxiom_pjrt_buffer_from_host`.
#[repr(C)]
#[derive(Debug)]
pub struct PJRT_Buffer_FromHostBuffer_Args {
    pub struct_size: usize,
    pub client: *mut PJRT_Client,
    pub data: *const u8,
    pub buffer_type: u32,
    pub dims: *const usize,
    pub num_dims: usize,
    pub buffer: *mut PJRT_Buffer,
}

impl PJRT_Buffer_FromHostBuffer_Args {
    /// Initializes empty arguments with `struct_size` populated.
    #[must_use]
    pub const fn zeroed() -> Self {
        Self {
            struct_size: size_of::<Self>(),
            client: core::ptr::null_mut(),
            data: core::ptr::null(),
            buffer_type: PJRT_Buffer_Type::Invalid as u32,
            dims: core::ptr::null(),
            num_dims: 0,
            buffer: core::ptr::null_mut(),
        }
    }
}

/// Arguments for `xlaxiom_pjrt_buffer_to_host`.
#[repr(C)]
#[derive(Debug)]
pub struct PJRT_Buffer_ToHostBuffer_Args {
    pub struct_size: usize,
    pub src: *const PJRT_Buffer,
    pub dst: *mut u8,
    pub dst_size: usize,
}

impl PJRT_Buffer_ToHostBuffer_Args {
    /// Initializes empty arguments with `struct_size` populated.
    #[must_use]
    pub const fn zeroed() -> Self {
        Self {
            struct_size: size_of::<Self>(),
            src: core::ptr::null(),
            dst: core::ptr::null_mut(),
            dst_size: 0,
        }
    }
}

/// Arguments for `xlaxiom_pjrt_program_compile`.
#[repr(C)]
#[derive(Debug)]
pub struct PJRT_Program_Compile_Args {
    pub struct_size: usize,
    pub client: *mut PJRT_Client,
    pub program_code: *const u8,
    pub program_code_size: usize,
    pub executable: *mut PJRT_LoadedExecutable,
}

impl PJRT_Program_Compile_Args {
    /// Initializes compilation arguments for an MLIR UTF-8 byte slice.
    #[must_use]
    pub const fn new(client: *mut PJRT_Client, mlir_utf8: &[u8]) -> Self {
        Self {
            struct_size: size_of::<Self>(),
            client,
            program_code: mlir_utf8.as_ptr(),
            program_code_size: mlir_utf8.len(),
            executable: core::ptr::null_mut(),
        }
    }
}

/// Arguments for `xlaxiom_pjrt_executable_execute`.
#[repr(C)]
#[derive(Debug)]
pub struct PJRT_LoadedExecutable_Execute_Args {
    pub struct_size: usize,
    pub client: *mut PJRT_Client,
    pub executable: *const PJRT_LoadedExecutable,
    pub argument_lists: *const *const PJRT_Buffer,
    pub num_args: usize,
    pub output_lists: *mut *mut PJRT_Buffer,
    pub num_outputs: usize,
    pub sram_buffer: *mut u8,
    pub sram_size: usize,
    pub peak_sram_bytes: usize,
    pub sram_alloc_count: usize,
}

impl PJRT_LoadedExecutable_Execute_Args {
    /// Initializes empty execution arguments with `struct_size` populated.
    #[must_use]
    pub const fn zeroed() -> Self {
        Self {
            struct_size: size_of::<Self>(),
            client: core::ptr::null_mut(),
            executable: core::ptr::null(),
            argument_lists: core::ptr::null(),
            num_args: 0,
            output_lists: core::ptr::null_mut(),
            num_outputs: 0,
            sram_buffer: core::ptr::null_mut(),
            sram_size: 0,
            peak_sram_bytes: 0,
            sram_alloc_count: 0,
        }
    }
}

/// Arguments for `xlaxiom_pjrt_executable_receipt_digest`.
#[repr(C)]
#[derive(Debug)]
pub struct PJRT_Executable_Receipt_Args {
    pub struct_size: usize,
    pub executable: *const PJRT_LoadedExecutable,
    pub digest_out: [u8; 32],
}

impl PJRT_Executable_Receipt_Args {
    /// Initializes receipt lookup arguments for `executable`.
    #[must_use]
    pub const fn new(executable: *const PJRT_LoadedExecutable) -> Self {
        Self {
            struct_size: size_of::<Self>(),
            executable,
            digest_out: [0u8; 32],
        }
    }
}

/// Forward-compatible, versioned capability query struct for `xlaxiom_pjrt_capability_query`.
///
/// All returned string pointers reference immutable `'static` UTF-8 byte slices with zero
/// heap allocation and remain valid for the lifetime of the loaded plugin.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PJRT_Capability_Query_Args {
    pub struct_size: usize,
    pub abi_version: u32,
    pub stablehlo_text_min_major: u32,
    pub stablehlo_text_min_minor: u32,
    pub stablehlo_text_min_patch: u32,
    pub stablehlo_text_max_major: u32,
    pub stablehlo_text_max_minor: u32,
    pub stablehlo_text_max_patch: u32,
    pub vhlo_backward_compat_years: u8,
    pub vhlo_forward_compat_years: u8,
    pub vhlo_bytecode_supported: bool,
    pub _reserved: u8,
    pub stablehlo_text_profile: *const u8,
    pub stablehlo_text_profile_len: usize,
    pub receipt_schema_version: *const u8,
    pub receipt_schema_version_len: usize,
    pub paired_cache_schema_version: *const u8,
    pub paired_cache_schema_version_len: usize,
    pub in_toto_statement_type: *const u8,
    pub in_toto_statement_type_len: usize,
    pub compile_schema_version: *const u8,
    pub compile_schema_version_len: usize,
}

impl PJRT_Capability_Query_Args {
    /// Initializes capability query arguments with current `struct_size` and `abi_version`.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            struct_size: size_of::<Self>(),
            abi_version: PJRT_CAPABILITY_QUERY_ABI_VERSION,
            stablehlo_text_min_major: 0,
            stablehlo_text_min_minor: 0,
            stablehlo_text_min_patch: 0,
            stablehlo_text_max_major: 0,
            stablehlo_text_max_minor: 0,
            stablehlo_text_max_patch: 0,
            vhlo_backward_compat_years: 0,
            vhlo_forward_compat_years: 0,
            vhlo_bytecode_supported: false,
            _reserved: 0,
            stablehlo_text_profile: core::ptr::null(),
            stablehlo_text_profile_len: 0,
            receipt_schema_version: core::ptr::null(),
            receipt_schema_version_len: 0,
            paired_cache_schema_version: core::ptr::null(),
            paired_cache_schema_version_len: 0,
            in_toto_statement_type: core::ptr::null(),
            in_toto_statement_type_len: 0,
            compile_schema_version: core::ptr::null(),
            compile_schema_version_len: 0,
        }
    }
}

impl Default for PJRT_Capability_Query_Args {
    fn default() -> Self {
        Self::new()
    }
}

// SAFETY: C ABI function pointer type for `xlaxiom_pjrt_capability_query`.
pub type PjrtCapabilityQueryFn =
    unsafe extern "C" fn(*mut PJRT_Capability_Query_Args) -> PJRT_Error_Code;

// SAFETY: C ABI function pointer type for `xlaxiom_pjrt_api_version`.
pub type PjrtApiVersionFn = unsafe extern "C" fn() -> PJRT_Api_Version;
// SAFETY: C ABI function pointer type for `xlaxiom_pjrt_client_create`.
pub type PjrtClientCreateFn = unsafe extern "C" fn(*mut PJRT_Client_Create_Args) -> PJRT_Error_Code;
// SAFETY: C ABI function pointer type for `xlaxiom_pjrt_client_destroy`.
pub type PjrtClientDestroyFn = unsafe extern "C" fn(*mut PJRT_Client) -> PJRT_Error_Code;
// SAFETY: C ABI function pointer type for `xlaxiom_pjrt_buffer_from_host`.
pub type PjrtBufferFromHostFn =
    unsafe extern "C" fn(*mut PJRT_Buffer_FromHostBuffer_Args) -> PJRT_Error_Code;
// SAFETY: C ABI function pointer type for `xlaxiom_pjrt_buffer_to_host`.
pub type PjrtBufferToHostFn =
    unsafe extern "C" fn(*mut PJRT_Buffer_ToHostBuffer_Args) -> PJRT_Error_Code;
// SAFETY: C ABI function pointer type for `xlaxiom_pjrt_buffer_destroy`.
pub type PjrtBufferDestroyFn = unsafe extern "C" fn(*mut PJRT_Buffer) -> PJRT_Error_Code;
// SAFETY: C ABI function pointer type for `xlaxiom_pjrt_program_compile`.
pub type PjrtProgramCompileFn =
    unsafe extern "C" fn(*mut PJRT_Program_Compile_Args) -> PJRT_Error_Code;
// SAFETY: C ABI function pointer type for `xlaxiom_pjrt_executable_receipt_digest`.
pub type PjrtExecutableReceiptDigestFn =
    unsafe extern "C" fn(*mut PJRT_Executable_Receipt_Args) -> PJRT_Error_Code;
// SAFETY: C ABI function pointer type for `xlaxiom_pjrt_executable_execute`.
pub type PjrtExecutableExecuteFn =
    unsafe extern "C" fn(*mut PJRT_LoadedExecutable_Execute_Args) -> PJRT_Error_Code;
// SAFETY: C ABI function pointer type for `xlaxiom_pjrt_executable_destroy`.
pub type PjrtExecutableDestroyFn =
    unsafe extern "C" fn(*mut PJRT_LoadedExecutable) -> PJRT_Error_Code;

/// Top-level PJRT C API dispatch table returned by `GetPjrtApi`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_Api {
    pub struct_size: usize,
    pub extension_start: *const c_void,
    pub pjrt_api_version: PJRT_Api_Version,
    pub xlaxiom_pjrt_api_version: PjrtApiVersionFn,
    pub xlaxiom_pjrt_client_create: PjrtClientCreateFn,
    pub xlaxiom_pjrt_client_destroy: PjrtClientDestroyFn,
    pub xlaxiom_pjrt_buffer_from_host: PjrtBufferFromHostFn,
    pub xlaxiom_pjrt_buffer_to_host: PjrtBufferToHostFn,
    pub xlaxiom_pjrt_buffer_destroy: PjrtBufferDestroyFn,
    pub xlaxiom_pjrt_program_compile: PjrtProgramCompileFn,
    pub xlaxiom_pjrt_executable_receipt_digest: PjrtExecutableReceiptDigestFn,
    pub xlaxiom_pjrt_executable_execute: PjrtExecutableExecuteFn,
    pub xlaxiom_pjrt_executable_destroy: PjrtExecutableDestroyFn,
}

// SAFETY: `PJRT_Api` is a static immutable dispatch table of function pointers and integer
// version constants; `extension_start` is null or points to immutable static metadata.
unsafe impl Sync for PJRT_Api {}
// SAFETY: `PJRT_Api` contains only immutable function pointers and plain values safe to send.
unsafe impl Send for PJRT_Api {}

// Compile-time ABI layout invariants verified across all supported targets (32-bit wasm & 64-bit).
const _: () = {
    assert!(size_of::<PJRT_Error_Code>() == size_of::<i32>());
    assert!(align_of::<PJRT_Error_Code>() == align_of::<i32>());
    assert!(size_of::<PJRT_Buffer_Type>() == size_of::<u32>());
    assert!(align_of::<PJRT_Buffer_Type>() == align_of::<u32>());
    assert!(size_of::<PJRT_Platform_Kind>() == size_of::<u32>());
    assert!(align_of::<PJRT_Platform_Kind>() == align_of::<u32>());

    assert!(offset_of!(PJRT_Api_Version, struct_size) == 0);
    assert!(offset_of!(PJRT_Error, struct_size) == 0);
    assert!(offset_of!(PJRT_Client, struct_size) == 0);
    assert!(offset_of!(PJRT_Buffer, struct_size) == 0);
    assert!(offset_of!(PJRT_LoadedExecutable, struct_size) == 0);
    assert!(offset_of!(PJRT_Client_Create_Args, struct_size) == 0);
    assert!(offset_of!(PJRT_Buffer_FromHostBuffer_Args, struct_size) == 0);
    assert!(offset_of!(PJRT_Buffer_ToHostBuffer_Args, struct_size) == 0);
    assert!(offset_of!(PJRT_Program_Compile_Args, struct_size) == 0);
    assert!(offset_of!(PJRT_LoadedExecutable_Execute_Args, struct_size) == 0);
    assert!(offset_of!(PJRT_Executable_Receipt_Args, struct_size) == 0);
    assert!(offset_of!(PJRT_Capability_Query_Args, struct_size) == 0);
    assert!(offset_of!(PJRT_Api, struct_size) == 0);

    assert!(align_of::<PJRT_Client>() >= align_of::<usize>());
    assert!(align_of::<PJRT_Buffer>() >= align_of::<usize>());
    assert!(align_of::<PJRT_LoadedExecutable>() >= align_of::<usize>());
    assert!(align_of::<PJRT_Client_Create_Args>() >= align_of::<usize>());
    assert!(align_of::<PJRT_Buffer_FromHostBuffer_Args>() >= align_of::<usize>());
    assert!(align_of::<PJRT_Buffer_ToHostBuffer_Args>() >= align_of::<usize>());
    assert!(align_of::<PJRT_Program_Compile_Args>() >= align_of::<usize>());
    assert!(align_of::<PJRT_LoadedExecutable_Execute_Args>() >= align_of::<usize>());
    assert!(align_of::<PJRT_Executable_Receipt_Args>() >= align_of::<usize>());
    assert!(align_of::<PJRT_Capability_Query_Args>() >= align_of::<usize>());
    assert!(align_of::<PJRT_Api>() >= align_of::<usize>());

    assert!(size_of::<PJRT_Api_Version>() >= size_of::<usize>() + 8);
    assert!(size_of::<PJRT_Error>() >= size_of::<usize>() * 2 + size_of::<*const u8>());
    assert!(size_of::<PJRT_Executable_Receipt_Args>() >= size_of::<usize>() + 32);
    assert!(
        size_of::<PJRT_Capability_Query_Args>()
            >= size_of::<usize>() * 11 + size_of::<u32>() * 7 + 4
    );
    assert!(size_of::<PJRT_Api>() >= size_of::<PJRT_Api_Version>() + size_of::<usize>() * 12);
};
