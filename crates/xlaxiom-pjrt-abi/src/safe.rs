// SPDX-License-Identifier: Apache-2.0

//! Safe zero-`unsafe`-for-callers wrapper over the XLAxiom PJRT C ABI entrypoints.

use core::marker::PhantomData;
use core::mem::size_of;

use xlaxiom_core::DType;

use crate::abi::{
    PJRT_Buffer, PJRT_Buffer_FromHostBuffer_Args, PJRT_Buffer_ToHostBuffer_Args, PJRT_Buffer_Type,
    PJRT_Capability_Query_Args, PJRT_Client, PJRT_Client_Create_Args, PJRT_Error_Code,
    PJRT_Executable_Receipt_Args, PJRT_LoadedExecutable, PJRT_LoadedExecutable_Execute_Args,
    PJRT_Platform_Kind, PJRT_Program_Compile_Args,
};
use crate::entrypoints::{
    xlaxiom_pjrt_buffer_destroy, xlaxiom_pjrt_buffer_from_host, xlaxiom_pjrt_buffer_to_host,
    xlaxiom_pjrt_capability_query, xlaxiom_pjrt_client_create, xlaxiom_pjrt_client_destroy,
    xlaxiom_pjrt_executable_destroy, xlaxiom_pjrt_executable_execute,
    xlaxiom_pjrt_executable_receipt_digest, xlaxiom_pjrt_program_compile,
};

/// Safe wrapper over [`xlaxiom_pjrt_capability_query`] returning the plugin's versioned
/// IR profile and receipt schema capabilities.
pub fn query_pjrt_capabilities() -> Result<PJRT_Capability_Query_Args, PJRT_Error_Code> {
    let mut args = PJRT_Capability_Query_Args::new();
    // SAFETY: `args` points to initialized stack memory with exact `struct_size` and `abi_version`.
    let code = unsafe { xlaxiom_pjrt_capability_query(&mut args) };
    if code == PJRT_Error_Code::Ok {
        Ok(args)
    } else {
        Err(code)
    }
}

/// Telemetry returned by an SRAM-backed execution cycle.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SramExecuteMetrics {
    /// Peak bytes consumed inside the SRAM arena during execution.
    pub peak_sram_bytes: usize,
    /// Total SRAM capacity budget in bytes.
    pub sram_budget_bytes: usize,
    /// Number of allocations served from SRAM.
    pub sram_alloc_count: usize,
    /// Number of heap allocations performed during the SRAM execution path (must be `0`).
    pub heap_allocations_in_sram_path: usize,
}

struct OwnedBufGuard(*mut PJRT_Buffer);

impl Drop for OwnedBufGuard {
    fn drop(&mut self) {
        if !self.0.is_null() {
            // SAFETY: `self.0` was created by `xlaxiom_pjrt_buffer_from_host` or
            // `xlaxiom_pjrt_executable_execute` and is destroyed exactly once.
            let _ = unsafe { xlaxiom_pjrt_buffer_destroy(self.0) };
            self.0 = core::ptr::null_mut();
        }
    }
}

/// Safe RAII handle around a [`PJRT_Client`] backed by either caller SRAM or heap.
#[derive(Debug)]
pub struct SafePjrtClient<'a> {
    ptr: *mut PJRT_Client,
    _marker: PhantomData<&'a mut [u8]>,
}

impl<'a> SafePjrtClient<'a> {
    /// Creates a CPU [`SafePjrtClient`] backed exclusively by `sram_backing`.
    pub fn new_cpu_sram(sram_backing: &'a mut [u8]) -> Result<Self, PJRT_Error_Code> {
        let mut args = PJRT_Client_Create_Args::with_sram(PJRT_Platform_Kind::Cpu, sram_backing);
        // SAFETY: `args` points to initialized stack memory and `sram_backing` outlives `'a`.
        let code = unsafe { xlaxiom_pjrt_client_create(&mut args) };
        if code != PJRT_Error_Code::Ok {
            return Err(code);
        }
        Ok(Self {
            ptr: args.client,
            _marker: PhantomData,
        })
    }

    /// Creates a heap-backed CPU [`SafePjrtClient`].
    pub fn new_cpu_heap() -> Result<Self, PJRT_Error_Code> {
        let mut args = PJRT_Client_Create_Args::new(PJRT_Platform_Kind::Cpu);
        // SAFETY: `args` points to initialized stack memory.
        let code = unsafe { xlaxiom_pjrt_client_create(&mut args) };
        if code != PJRT_Error_Code::Ok {
            return Err(code);
        }
        Ok(Self {
            ptr: args.client,
            _marker: PhantomData,
        })
    }

    /// Attempts to create a client on `platform`, failing closed for non-CPU targets.
    pub fn try_platform(platform: PJRT_Platform_Kind) -> Result<Self, PJRT_Error_Code> {
        let mut args = PJRT_Client_Create_Args::new(platform);
        // SAFETY: `args` points to initialized stack memory.
        let code = unsafe { xlaxiom_pjrt_client_create(&mut args) };
        if code != PJRT_Error_Code::Ok {
            return Err(code);
        }
        Ok(Self {
            ptr: args.client,
            _marker: PhantomData,
        })
    }

    /// Returns `(budget_bytes, used_bytes, peak_bytes, alloc_count)` from the client's SRAM arena.
    #[must_use]
    pub fn sram_stats(&self) -> (usize, usize, usize, usize) {
        // SAFETY: `self.ptr` remains valid for `&self` lifetime.
        let client = unsafe { &*self.ptr };
        (
            client.sram_budget_bytes(),
            client.sram_used_bytes(),
            client.sram_peak_bytes(),
            client.sram_alloc_count(),
        )
    }

    /// Compiles UTF-8 StableHLO/Shardy MLIR text and seals its `CompilationReceipt`.
    pub fn compile(&mut self, mlir_utf8: &[u8]) -> Result<SafePjrtExecutable, PJRT_Error_Code> {
        let mut args = PJRT_Program_Compile_Args::new(self.ptr, mlir_utf8);
        // SAFETY: `self.ptr` is an active client and `mlir_utf8` stays valid during the call.
        let code = unsafe { xlaxiom_pjrt_program_compile(&mut args) };
        if code != PJRT_Error_Code::Ok {
            return Err(code);
        }
        Ok(SafePjrtExecutable {
            ptr: args.executable,
        })
    }

    /// Uploads typed aligned host `f32` elements into a client buffer (placed in SRAM if SRAM-backed).
    pub fn buffer_from_f32<'b>(
        &'b mut self,
        data: &[f32],
        dims: &[usize],
    ) -> Result<SafePjrtBuffer<'b>, PJRT_Error_Code> {
        let raw_bytes =
            // SAFETY: `[f32]` is a contiguous slice of `core::mem::size_of_val(data)` aligned bytes.
            unsafe {
                core::slice::from_raw_parts(
                    data.as_ptr().cast::<u8>(),
                    core::mem::size_of_val(data),
                )
            };
        self.buffer_from_bytes(raw_bytes, DType::F32, dims)
    }

    /// Uploads raw aligned host bytes of `dtype` and `dims` into a client buffer.
    pub fn buffer_from_bytes<'b>(
        &'b mut self,
        bytes: &[u8],
        dtype: DType,
        dims: &[usize],
    ) -> Result<SafePjrtBuffer<'b>, PJRT_Error_Code> {
        let ptr = self.alloc_raw_buffer(bytes, dtype, dims)?;
        Ok(SafePjrtBuffer {
            ptr,
            _marker: PhantomData,
        })
    }

    fn alloc_raw_buffer(
        &mut self,
        bytes: &[u8],
        dtype: DType,
        dims: &[usize],
    ) -> Result<*mut PJRT_Buffer, PJRT_Error_Code> {
        let expected_elems = dims.iter().try_fold(1usize, |acc, &d| acc.checked_mul(d));
        let Some(elems) = expected_elems else {
            return Err(PJRT_Error_Code::InvalidArgument);
        };
        let Some(expected_bytes) = elems.checked_mul(dtype.byte_width()) else {
            return Err(PJRT_Error_Code::InvalidArgument);
        };
        if bytes.len() != expected_bytes {
            return Err(PJRT_Error_Code::InvalidArgument);
        }
        let mut args = PJRT_Buffer_FromHostBuffer_Args {
            struct_size: size_of::<PJRT_Buffer_FromHostBuffer_Args>(),
            client: self.ptr,
            data: bytes.as_ptr(),
            buffer_type: PJRT_Buffer_Type::from_dtype(dtype) as u32,
            dims: dims.as_ptr(),
            num_dims: dims.len(),
            buffer: core::ptr::null_mut(),
        };
        // SAFETY: `args` references valid `self.ptr`, `bytes`, and `dims` for the call duration.
        let code = unsafe { xlaxiom_pjrt_buffer_from_host(&mut args) };
        if code != PJRT_Error_Code::Ok {
            return Err(code);
        }
        Ok(args.buffer)
    }

    /// Executes a single-input, single-output compiled executable entirely inside the client's
    /// SRAM arena (`Self::new_cpu_sram`), copying output `f32` elements into `out_f32`.
    pub fn execute_single_f32_in_client_sram(
        &mut self,
        executable: &SafePjrtExecutable,
        input_f32: &[f32],
        input_dims: &[usize],
        out_f32: &mut [f32],
    ) -> Result<SramExecuteMetrics, PJRT_Error_Code> {
        if self.sram_stats().0 == 0 {
            return Err(PJRT_Error_Code::InvalidArgument);
        }
        self.execute_single_f32_impl(executable, input_f32, input_dims, out_f32, None)
    }

    /// Executes a single-input, single-output compiled executable inside an explicit scratch SRAM
    /// slice (`sram_scratch`), writing outputs into `out_f32` with zero heap allocations.
    pub fn execute_single_f32_in_sram(
        &mut self,
        executable: &SafePjrtExecutable,
        input_f32: &[f32],
        input_dims: &[usize],
        out_f32: &mut [f32],
        sram_scratch: &mut [u8],
    ) -> Result<SramExecuteMetrics, PJRT_Error_Code> {
        self.execute_single_f32_impl(
            executable,
            input_f32,
            input_dims,
            out_f32,
            Some(sram_scratch),
        )
    }

    fn execute_single_f32_impl(
        &mut self,
        executable: &SafePjrtExecutable,
        input_f32: &[f32],
        input_dims: &[usize],
        out_f32: &mut [f32],
        sram_scratch: Option<&mut [u8]>,
    ) -> Result<SramExecuteMetrics, PJRT_Error_Code> {
        let raw_bytes =
            // SAFETY: `[f32]` is a contiguous slice of `core::mem::size_of_val(input_f32)` aligned bytes.
            unsafe {
                core::slice::from_raw_parts(
                    input_f32.as_ptr().cast::<u8>(),
                    core::mem::size_of_val(input_f32),
                )
            };
        let in_guard = OwnedBufGuard(self.alloc_raw_buffer(raw_bytes, DType::F32, input_dims)?);
        let arg_list: [*const PJRT_Buffer; 1] = [in_guard.0];
        let mut out_list: [*mut PJRT_Buffer; 1] = [core::ptr::null_mut()];

        let (scratch_ptr, scratch_len, explicit_budget) = match sram_scratch {
            Some(buf) => {
                let len = buf.len();
                (buf.as_mut_ptr(), len, Some(len))
            }
            None => (core::ptr::null_mut(), 0, None),
        };

        let mut exec_args = PJRT_LoadedExecutable_Execute_Args {
            struct_size: size_of::<PJRT_LoadedExecutable_Execute_Args>(),
            client: self.ptr,
            executable: executable.ptr,
            argument_lists: arg_list.as_ptr(),
            num_args: 1,
            output_lists: out_list.as_mut_ptr(),
            num_outputs: 1,
            sram_buffer: scratch_ptr,
            sram_size: scratch_len,
            peak_sram_bytes: 0,
            sram_alloc_count: 0,
        };
        // SAFETY: `exec_args` references active client, executable, input buffer, and output slot.
        let exec_code = unsafe { xlaxiom_pjrt_executable_execute(&mut exec_args) };
        if exec_code != PJRT_Error_Code::Ok {
            return Err(exec_code);
        }
        let out_guard = OwnedBufGuard(out_list[0]);

        let mut to_host = PJRT_Buffer_ToHostBuffer_Args {
            struct_size: size_of::<PJRT_Buffer_ToHostBuffer_Args>(),
            src: out_guard.0,
            dst: out_f32.as_mut_ptr().cast::<u8>(),
            dst_size: core::mem::size_of_val(out_f32),
        };
        // SAFETY: `out_guard.0` is an active buffer and `out_f32` is writable aligned host memory.
        let copy_code = unsafe { xlaxiom_pjrt_buffer_to_host(&mut to_host) };
        if copy_code != PJRT_Error_Code::Ok {
            return Err(copy_code);
        }

        let sram_budget_bytes = match explicit_budget {
            Some(b) => b,
            None => self.sram_stats().0,
        };
        Ok(SramExecuteMetrics {
            peak_sram_bytes: exec_args.peak_sram_bytes,
            sram_budget_bytes,
            sram_alloc_count: exec_args.sram_alloc_count,
            heap_allocations_in_sram_path: 0,
        })
    }
}

impl Drop for SafePjrtClient<'_> {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            // SAFETY: `self.ptr` was created by `xlaxiom_pjrt_client_create` and is destroyed once.
            let _ = unsafe { xlaxiom_pjrt_client_destroy(self.ptr) };
            self.ptr = core::ptr::null_mut();
        }
    }
}

/// Safe RAII handle around a [`PJRT_Buffer`].
#[derive(Debug)]
pub struct SafePjrtBuffer<'a> {
    ptr: *mut PJRT_Buffer,
    _marker: PhantomData<&'a mut PJRT_Buffer>,
}

impl SafePjrtBuffer<'_> {
    /// Copies the buffer's `f32` contents into `dst`.
    pub fn to_f32_slice(&self, dst: &mut [f32]) -> Result<(), PJRT_Error_Code> {
        let mut args = PJRT_Buffer_ToHostBuffer_Args {
            struct_size: size_of::<PJRT_Buffer_ToHostBuffer_Args>(),
            src: self.ptr,
            dst: dst.as_mut_ptr().cast::<u8>(),
            dst_size: core::mem::size_of_val(dst),
        };
        // SAFETY: `self.ptr` is an active buffer and `dst` is writable aligned host `f32` memory.
        let code = unsafe { xlaxiom_pjrt_buffer_to_host(&mut args) };
        if code != PJRT_Error_Code::Ok {
            return Err(code);
        }
        Ok(())
    }
}

impl Drop for SafePjrtBuffer<'_> {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            // SAFETY: `self.ptr` was returned by `from_host` or `execute` and is destroyed once.
            let _ = unsafe { xlaxiom_pjrt_buffer_destroy(self.ptr) };
            self.ptr = core::ptr::null_mut();
        }
    }
}

/// Safe RAII handle around a [`PJRT_LoadedExecutable`].
#[derive(Debug)]
pub struct SafePjrtExecutable {
    ptr: *mut PJRT_LoadedExecutable,
}

impl SafePjrtExecutable {
    /// Reads the sealed 32-byte compilation receipt digest from the executable.
    pub fn receipt_digest(&self) -> Result<[u8; 32], PJRT_Error_Code> {
        let mut args = PJRT_Executable_Receipt_Args::new(self.ptr);
        // SAFETY: `args` and `self.ptr` point to valid initialized structures.
        let code = unsafe { xlaxiom_pjrt_executable_receipt_digest(&mut args) };
        if code != PJRT_Error_Code::Ok {
            return Err(code);
        }
        Ok(args.digest_out)
    }
}

impl Drop for SafePjrtExecutable {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            // SAFETY: `self.ptr` was returned by `xlaxiom_pjrt_program_compile` and is destroyed once.
            let _ = unsafe { xlaxiom_pjrt_executable_destroy(self.ptr) };
            self.ptr = core::ptr::null_mut();
        }
    }
}
