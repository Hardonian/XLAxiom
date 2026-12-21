// SPDX-License-Identifier: Apache-2.0

//! Negative ABI boundary validation, fail-closed hardware placement, panic firewall, `no_std`
//! fallback, and multi-op parity tests against `xlaxiom-ir::eval_reference`.

#![deny(unsafe_op_in_unsafe_fn)]

use core::mem::size_of;

#[cfg(all(feature = "std", not(miri)))]
use xlaxiom_pjrt_abi::entrypoints::xlaxiom_pjrt_panic_firewall_probe;
use xlaxiom_pjrt_abi::entrypoints::{
    xlaxiom_pjrt_api_version, xlaxiom_pjrt_buffer_destroy, xlaxiom_pjrt_buffer_from_host,
    xlaxiom_pjrt_buffer_to_host, xlaxiom_pjrt_client_create, xlaxiom_pjrt_client_destroy,
    xlaxiom_pjrt_executable_destroy, xlaxiom_pjrt_executable_execute,
    xlaxiom_pjrt_executable_receipt_digest, xlaxiom_pjrt_program_compile, GetPjrtApi,
};
use xlaxiom_pjrt_abi::{
    PJRT_Api, PJRT_Api_Version, PJRT_Buffer_FromHostBuffer_Args, PJRT_Buffer_ToHostBuffer_Args,
    PJRT_Buffer_Type, PJRT_Client_Create_Args, PJRT_Error_Code, PJRT_Executable_Receipt_Args,
    PJRT_LoadedExecutable, PJRT_LoadedExecutable_Execute_Args, PJRT_Platform_Kind,
    PJRT_Program_Compile_Args, SafePjrtClient,
};

#[cfg(feature = "std")]
const COMPLEX_SHARDY_MLIR: &str = "\
module @complex_abi_parity {
  sdy.mesh @mesh = <[\"x\"=2]>
  func.func @main(%arg0: tensor<2x2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{\"x\"}, {}]>}) -> tensor<2x2xf32> {
    %v0 = stablehlo.constant dense<0x80000000> : tensor<2x2xf32>
    %v1 = stablehlo.constant dense<1.000000e+00> : tensor<2x2xf32>
    %v2 = stablehlo.add %arg0, %v0 : tensor<2x2xf32>
    %v3 = stablehlo.transpose %v2, dims = [1, 0] : (tensor<2x2xf32>) -> tensor<2x2xf32>
    %v4 = stablehlo.dot_general %v3, %v1, batching_dims = [] x [], contracting_dims = [1] x [0] : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xf32>
    %v5 = stablehlo.negate %v4 : tensor<2x2xf32>
    return %v5 : tensor<2x2xf32>
  }
}
";

#[cfg(feature = "std")]
#[repr(C, align(64))]
struct AlignedScratch([u8; 16384]);

#[test]
fn api_table_and_fail_closed_platform_placement() {
    let api_ptr = GetPjrtApi();
    assert!(!api_ptr.is_null());
    // SAFETY: `GetPjrtApi` returns a `'static` pointer to `PJRT_API`.
    let api = unsafe { &*api_ptr };
    assert_eq!(api.struct_size, size_of::<PJRT_Api>());
    assert_eq!(api.pjrt_api_version, PJRT_Api_Version::CURRENT);
    assert_eq!(xlaxiom_pjrt_api_version(), PJRT_Api_Version::CURRENT);

    // Hardware placement MUST fail closed on unavailable accelerators.
    for platform in [
        PJRT_Platform_Kind::Cuda,
        PJRT_Platform_Kind::Tpu,
        PJRT_Platform_Kind::Rocm,
    ] {
        assert_eq!(
            SafePjrtClient::try_platform(platform).unwrap_err(),
            PJRT_Error_Code::Unavailable
        );
    }

    // Invalid platform enum integer rejected cleanly.
    let mut bad_args = PJRT_Client_Create_Args {
        struct_size: size_of::<PJRT_Client_Create_Args>(),
        platform_kind: 999,
        sram_buffer: core::ptr::null_mut(),
        sram_size: 0,
        client: core::ptr::null_mut(),
    };
    // SAFETY: `bad_args` is a valid initialized stack struct.
    assert_eq!(
        unsafe { xlaxiom_pjrt_client_create(&mut bad_args) },
        PJRT_Error_Code::InvalidArgument
    );
}

#[test]
fn negative_abi_boundary_checks_reject_invalid_pointers_and_overflows() {
    // SAFETY: Null pointers rejected before dereference across all entrypoints.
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

    // Null SRAM pointer with non-zero size rejected cleanly.
    let mut null_sram_nonzero = PJRT_Client_Create_Args {
        struct_size: size_of::<PJRT_Client_Create_Args>(),
        platform_kind: PJRT_Platform_Kind::Cpu as u32,
        sram_buffer: core::ptr::null_mut(),
        sram_size: 128,
        client: core::ptr::null_mut(),
    };
    // SAFETY: Stack struct valid.
    assert_eq!(
        unsafe { xlaxiom_pjrt_client_create(&mut null_sram_nonzero) },
        PJRT_Error_Code::InvalidArgument
    );

    // Undersized SRAM rejected with ResourceExhausted.
    let mut tiny_sram = [0u8; 8];
    let mut tiny_args = PJRT_Client_Create_Args::with_sram(PJRT_Platform_Kind::Cpu, &mut tiny_sram);
    // SAFETY: Stack args and tiny slice valid.
    assert_eq!(
        unsafe { xlaxiom_pjrt_client_create(&mut tiny_args) },
        PJRT_Error_Code::ResourceExhausted
    );

    // Executable without receipt rejected cleanly on receipt lookup.
    let no_receipt_exec = PJRT_LoadedExecutable::empty();
    let mut rec_args = PJRT_Executable_Receipt_Args::new(&no_receipt_exec);
    // SAFETY: Stack structs valid.
    assert_eq!(
        unsafe { xlaxiom_pjrt_executable_receipt_digest(&mut rec_args) },
        PJRT_Error_Code::NotFound
    );

    // Invalid buffer types, zero dims, rank > 8, overflow dims, and unaligned host buffers.
    let mut cli_args = PJRT_Client_Create_Args::new(PJRT_Platform_Kind::Cpu);
    // SAFETY: Valid stack struct.
    assert_eq!(
        unsafe { xlaxiom_pjrt_client_create(&mut cli_args) },
        PJRT_Error_Code::Ok
    );

    let vals = [1.0_f32, 2.0, 3.0, 4.0];
    let zero_dims = [2usize, 0];
    let mut buf_args = PJRT_Buffer_FromHostBuffer_Args {
        struct_size: size_of::<PJRT_Buffer_FromHostBuffer_Args>(),
        client: cli_args.client,
        data: vals.as_ptr().cast::<u8>(),
        buffer_type: PJRT_Buffer_Type::F32 as u32,
        dims: zero_dims.as_ptr(),
        num_dims: zero_dims.len(),
        buffer: core::ptr::null_mut(),
    };
    // SAFETY: Valid stack buffers.
    assert_eq!(
        unsafe { xlaxiom_pjrt_buffer_from_host(&mut buf_args) },
        PJRT_Error_Code::InvalidArgument
    );

    let too_many_dims = [1usize; 9];
    buf_args.dims = too_many_dims.as_ptr();
    buf_args.num_dims = too_many_dims.len();
    // SAFETY: Valid stack buffers.
    assert_eq!(
        unsafe { xlaxiom_pjrt_buffer_from_host(&mut buf_args) },
        PJRT_Error_Code::InvalidArgument
    );

    let overflow_dims = [usize::MAX / 2, 4];
    buf_args.dims = overflow_dims.as_ptr();
    buf_args.num_dims = overflow_dims.len();
    // SAFETY: Valid stack buffers.
    assert_eq!(
        unsafe { xlaxiom_pjrt_buffer_from_host(&mut buf_args) },
        PJRT_Error_Code::InvalidArgument
    );

    buf_args.buffer_type = PJRT_Buffer_Type::Invalid as u32;
    let ok_dims = [4usize];
    buf_args.dims = ok_dims.as_ptr();
    buf_args.num_dims = ok_dims.len();
    // SAFETY: Valid stack buffers.
    assert_eq!(
        unsafe { xlaxiom_pjrt_buffer_from_host(&mut buf_args) },
        PJRT_Error_Code::InvalidArgument
    );

    // Valid upload followed by undersized host destination check and clean destroy.
    buf_args.buffer_type = PJRT_Buffer_Type::F32 as u32;
    // SAFETY: Valid stack buffers.
    assert_eq!(
        unsafe { xlaxiom_pjrt_buffer_from_host(&mut buf_args) },
        PJRT_Error_Code::Ok
    );
    let mut small_dst = [0.0_f32; 2];
    let mut to_host_small = PJRT_Buffer_ToHostBuffer_Args {
        struct_size: size_of::<PJRT_Buffer_ToHostBuffer_Args>(),
        src: buf_args.buffer,
        dst: small_dst.as_mut_ptr().cast::<u8>(),
        dst_size: core::mem::size_of_val(&small_dst),
    };
    // SAFETY: Valid device buffer and undersized destination slice.
    assert_eq!(
        unsafe { xlaxiom_pjrt_buffer_to_host(&mut to_host_small) },
        PJRT_Error_Code::InvalidArgument
    );
    // SAFETY: Destroy valid heap buffer.
    assert_eq!(
        unsafe { xlaxiom_pjrt_buffer_destroy(buf_args.buffer) },
        PJRT_Error_Code::Ok
    );

    // Empty MLIR program rejected cleanly in both std and no_std.
    let mut empty_compile = PJRT_Program_Compile_Args {
        struct_size: size_of::<PJRT_Program_Compile_Args>(),
        client: cli_args.client,
        program_code: core::ptr::null(),
        program_code_size: 0,
        executable: core::ptr::null_mut(),
    };
    // SAFETY: Stack struct and live client valid.
    assert_eq!(
        unsafe { xlaxiom_pjrt_program_compile(&mut empty_compile) },
        PJRT_Error_Code::InvalidArgument
    );

    // Null sram_buffer with non-zero sram_size rejected on execute.
    let mut bad_exec = PJRT_LoadedExecutable_Execute_Args::zeroed();
    bad_exec.client = cli_args.client;
    bad_exec.executable = &no_receipt_exec;
    bad_exec.sram_size = 64;
    // SAFETY: Stack structs and live client valid.
    assert_eq!(
        unsafe { xlaxiom_pjrt_executable_execute(&mut bad_exec) },
        PJRT_Error_Code::InvalidArgument
    );

    // SAFETY: Destroy heap CPU client cleanly.
    assert_eq!(
        unsafe { xlaxiom_pjrt_client_destroy(cli_args.client) },
        PJRT_Error_Code::Ok
    );
}

#[cfg(feature = "std")]
#[test]
fn complex_shardy_mlir_sram_vs_heap_vs_eval_reference_parity() {
    let mut scratch = AlignedScratch([0u8; 16384]);
    let mut client = SafePjrtClient::new_cpu_heap().expect("heap CPU client");
    let exec = client
        .compile(COMPLEX_SHARDY_MLIR.as_bytes())
        .expect("compile succeeds");
    let digest = exec.receipt_digest().expect("receipt present");
    assert_ne!(digest, [0u8; 32]);

    let input = [-0.0_f32, 1.5, -2.25, 3.0];
    let mut sram_out = [0.0_f32; 4];
    let metrics = client
        .execute_single_f32_in_sram(&exec, &input, &[2, 2], &mut sram_out, &mut scratch.0)
        .expect("SRAM execution succeeds");
    assert!(metrics.peak_sram_bytes > 0);
    assert!(metrics.peak_sram_bytes <= metrics.sram_budget_bytes);

    // Cross-check exact output against xlaxiom_ir::eval_reference.
    let parsed = xlaxiom_ir::parse_mlir(COMPLEX_SHARDY_MLIR).expect("valid MLIR");
    let ref_in = [xlaxiom_ir::TensorValue::from_f32(vec![2, 2], input.to_vec()).unwrap()];
    let ref_out = xlaxiom_ir::eval_reference(&parsed, &ref_in).unwrap();
    let expected_bits = ref_out[0].as_f32_bits().unwrap();
    for (i, (&exp_b, &act_f)) in expected_bits.iter().zip(sram_out.iter()).enumerate() {
        assert_eq!(
            exp_b,
            act_f.to_bits(),
            "SRAM output mismatch vs eval_reference at index {i}"
        );
    }

    // Invalid UTF-8 MLIR rejected cleanly.
    let bad_utf8 = [0xffu8, 0xfe, 0xfd];
    assert_eq!(
        client.compile(&bad_utf8).unwrap_err(),
        PJRT_Error_Code::InvalidArgument
    );
}

#[cfg(all(feature = "std", not(miri)))]
#[test]
fn extern_c_panic_firewall_probe_returns_internal() {
    assert_eq!(
        xlaxiom_pjrt_panic_firewall_probe(false),
        PJRT_Error_Code::Ok
    );
    assert_eq!(
        xlaxiom_pjrt_panic_firewall_probe(true),
        PJRT_Error_Code::Internal
    );
}

#[cfg(not(feature = "std"))]
#[test]
fn no_std_compile_and_execute_return_unimplemented() {
    let mut client = SafePjrtClient::new_cpu_heap().expect("no_std + alloc CPU client");
    assert_eq!(
        client.compile(b"module @noop {}").unwrap_err(),
        PJRT_Error_Code::Unimplemented
    );
    let dummy_exec = PJRT_LoadedExecutable::empty();
    let mut cli_args = PJRT_Client_Create_Args::new(PJRT_Platform_Kind::Cpu);
    // SAFETY: Stack struct valid.
    assert_eq!(
        unsafe { xlaxiom_pjrt_client_create(&mut cli_args) },
        PJRT_Error_Code::Ok
    );
    let mut exec_args = PJRT_LoadedExecutable_Execute_Args::zeroed();
    exec_args.client = cli_args.client;
    exec_args.executable = &dummy_exec;
    // SAFETY: Stack structs valid.
    assert_eq!(
        unsafe { xlaxiom_pjrt_executable_execute(&mut exec_args) },
        PJRT_Error_Code::Unimplemented
    );
    // SAFETY: Clean up heap client.
    assert_eq!(
        unsafe { xlaxiom_pjrt_client_destroy(cli_args.client) },
        PJRT_Error_Code::Ok
    );
}

#[test]
fn capability_query_abi_layout_null_misaligned_truncated_and_version_skew() {
    use core::mem::{align_of, offset_of};
    use xlaxiom_pjrt_abi::{
        query_pjrt_capabilities, xlaxiom_pjrt_capability_query, PJRT_Capability_Query_Args,
        PJRT_CAPABILITY_QUERY_ABI_VERSION,
    };

    assert_eq!(offset_of!(PJRT_Capability_Query_Args, struct_size), 0);
    assert!(align_of::<PJRT_Capability_Query_Args>() >= align_of::<usize>());
    assert!(size_of::<PJRT_Capability_Query_Args>() >= size_of::<usize>() * 11 + 32);

    // Null pointer fails closed.
    // SAFETY: Null pointer is explicitly handled and rejected by `xlaxiom_pjrt_capability_query`.
    assert_eq!(
        unsafe { xlaxiom_pjrt_capability_query(core::ptr::null_mut()) },
        PJRT_Error_Code::InvalidArgument
    );

    // Misaligned pointer fails closed without dereference.
    let mut unaligned_buf = [0usize; 32];
    let misaligned_ptr = unaligned_buf
        .as_mut_ptr()
        .cast::<u8>()
        .wrapping_add(1)
        .cast::<PJRT_Capability_Query_Args>();
    // SAFETY: Misaligned pointer is rejected before any memory read.
    assert_eq!(
        unsafe { xlaxiom_pjrt_capability_query(misaligned_ptr) },
        PJRT_Error_Code::InvalidArgument
    );

    // Truncated 1-word caller struct with small `struct_size` fails closed under Miri.
    let mut truncated_word = size_of::<usize>();
    let truncated_ptr =
        core::ptr::addr_of_mut!(truncated_word).cast::<PJRT_Capability_Query_Args>();
    // SAFETY: Leading `usize` (`struct_size`) is readable and smaller than `size_of::<PJRT_Capability_Query_Args>()`,
    // so `validate_args_ptr` rejects before reading beyond the first word.
    assert_eq!(
        unsafe { xlaxiom_pjrt_capability_query(truncated_ptr) },
        PJRT_Error_Code::InvalidArgument
    );

    // Version 0 fails closed with InvalidArgument; future versions fail closed with Unimplemented.
    let mut bad_zero = PJRT_Capability_Query_Args::new();
    bad_zero.abi_version = 0;
    // SAFETY: Valid initialized stack struct.
    assert_eq!(
        unsafe { xlaxiom_pjrt_capability_query(&mut bad_zero) },
        PJRT_Error_Code::InvalidArgument
    );

    let mut future_ver = PJRT_Capability_Query_Args::new();
    future_ver.abi_version = PJRT_CAPABILITY_QUERY_ABI_VERSION + 1;
    // SAFETY: Valid initialized stack struct.
    assert_eq!(
        unsafe { xlaxiom_pjrt_capability_query(&mut future_ver) },
        PJRT_Error_Code::Unimplemented
    );

    // Valid query populates StableHLO text profile, VHLO 5y/2y metadata, and receipt schemas.
    let caps = query_pjrt_capabilities().expect("valid capability query must succeed");
    assert_eq!(caps.struct_size, size_of::<PJRT_Capability_Query_Args>());
    assert_eq!(caps.abi_version, PJRT_CAPABILITY_QUERY_ABI_VERSION);
    assert_eq!(
        (
            caps.stablehlo_text_min_major,
            caps.stablehlo_text_min_minor,
            caps.stablehlo_text_min_patch
        ),
        (1, 0, 0)
    );
    assert_eq!(
        (
            caps.stablehlo_text_max_major,
            caps.stablehlo_text_max_minor,
            caps.stablehlo_text_max_patch
        ),
        (1, 0, 0)
    );
    assert_eq!(caps.vhlo_backward_compat_years, 5);
    assert_eq!(caps.vhlo_forward_compat_years, 2);
    assert!(!caps.vhlo_bytecode_supported);

    // SAFETY: Static UTF-8 byte slices returned by `xlaxiom_pjrt_capability_query` are valid for `'static`.
    let stablehlo_profile = unsafe {
        core::str::from_utf8_unchecked(core::slice::from_raw_parts(
            caps.stablehlo_text_profile,
            caps.stablehlo_text_profile_len,
        ))
    };
    // SAFETY: Static UTF-8 byte slice returned by `xlaxiom_pjrt_capability_query`.
    let receipt_schema = unsafe {
        core::str::from_utf8_unchecked(core::slice::from_raw_parts(
            caps.receipt_schema_version,
            caps.receipt_schema_version_len,
        ))
    };
    // SAFETY: Static UTF-8 byte slice returned by `xlaxiom_pjrt_capability_query`.
    let paired_cache_schema = unsafe {
        core::str::from_utf8_unchecked(core::slice::from_raw_parts(
            caps.paired_cache_schema_version,
            caps.paired_cache_schema_version_len,
        ))
    };
    // SAFETY: Static UTF-8 byte slice returned by `xlaxiom_pjrt_capability_query`.
    let in_toto_type = unsafe {
        core::str::from_utf8_unchecked(core::slice::from_raw_parts(
            caps.in_toto_statement_type,
            caps.in_toto_statement_type_len,
        ))
    };
    // SAFETY: Static UTF-8 byte slice returned by `xlaxiom_pjrt_capability_query`.
    let compile_schema = unsafe {
        core::str::from_utf8_unchecked(core::slice::from_raw_parts(
            caps.compile_schema_version,
            caps.compile_schema_version_len,
        ))
    };

    assert_eq!(stablehlo_profile, "1.0.0");
    assert_eq!(receipt_schema, "xlaxiom.receipt.v1");
    assert_eq!(paired_cache_schema, "xlaxiom.paired-cache.v1");
    assert_eq!(in_toto_type, "https://in-toto.io/Statement/v1");
    assert_eq!(compile_schema, "xlaxiom.compile.v1");
}
