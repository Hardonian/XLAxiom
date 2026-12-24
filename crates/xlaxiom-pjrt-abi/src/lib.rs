// SPDX-License-Identifier: Apache-2.0

//! Safe PJRT-compatible C ABI plugin and zero-heap SRAM arena for XLAxiom.
//!
//! # Examples
//!
//! ```rust
//! use xlaxiom_pjrt_abi::SramArena;
//!
//! let mut backing = [0u8; 256];
//! let mut arena = SramArena::new(&mut backing);
//! let buf = arena.alloc_slice_zeroed::<f32>(8).expect("fits in SRAM");
//! assert_eq!(buf.len(), 8);
//! assert!(arena.peak_bytes() >= 32);
//! ```

#![cfg_attr(not(feature = "std"), no_std)]
#![deny(unsafe_op_in_unsafe_fn)]

extern crate alloc;

pub mod abi;
#[cfg(feature = "std")]
pub mod compile;
pub mod entrypoints;
#[cfg(feature = "std")]
mod plan;
pub mod safe;
pub mod sram;
pub mod validate;

pub use abi::{
    PJRT_Api, PJRT_Api_Version, PJRT_Buffer, PJRT_Buffer_FromHostBuffer_Args,
    PJRT_Buffer_ToHostBuffer_Args, PJRT_Buffer_Type, PJRT_Capability_Query_Args, PJRT_Client,
    PJRT_Client_Create_Args, PJRT_Error, PJRT_Error_Code, PJRT_Executable_Receipt_Args,
    PJRT_LoadedExecutable, PJRT_LoadedExecutable_Execute_Args, PJRT_Platform_Kind,
    PJRT_Program_Compile_Args, PjrtCapabilityQueryFn, PJRT_API_MAJOR, PJRT_API_MINOR,
    PJRT_CAPABILITY_QUERY_ABI_VERSION, PJRT_MAX_RANK,
};
#[cfg(feature = "std")]
pub use compile::{
    compile_mlir_to_json, cost_report_to_json, mesh_commitment, COMPILE_SCHEMA_VERSION,
};
pub use entrypoints::{
    xlaxiom_pjrt_api_version, xlaxiom_pjrt_buffer_destroy, xlaxiom_pjrt_buffer_from_host,
    xlaxiom_pjrt_buffer_to_host, xlaxiom_pjrt_capability_query, xlaxiom_pjrt_client_create,
    xlaxiom_pjrt_client_destroy, xlaxiom_pjrt_executable_destroy, xlaxiom_pjrt_executable_execute,
    xlaxiom_pjrt_executable_receipt_digest, xlaxiom_pjrt_program_compile, GetPjrtApi, PJRT_API,
};
pub use safe::{
    query_pjrt_capabilities, SafePjrtBuffer, SafePjrtClient, SafePjrtExecutable, SramExecuteMetrics,
};
pub use sram::{SramArena, SramZeroable};
pub use validate::{
    checked_dims_byte_len, ffi_firewall, ranges_are_disjoint, validate_args_const_ptr,
    validate_args_ptr, validate_host_buffer_bytes, validate_mut_slice_ptr, validate_ptrs_byte_len,
    validate_raw_slice_bounds, validate_single_host_buffer, validate_slice_ptr, AbiSizedStruct,
};
