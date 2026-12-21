// SPDX-License-Identifier: Apache-2.0

//! Golden version-skew test matrix for StableHLO v1.0+ textual profiles and VHLO roadmap metadata.

#![forbid(unsafe_code)]

use xlaxiom_ir::{
    compiler_capabilities, emit_mlir, negotiate_stablehlo_text_version,
    negotiate_vhlo_bytecode_version, parse_mlir, CompatibilityStatus, IrError, IrFormat, SemVer,
    COMPILE_SCHEMA_VERSION, RECEIPT_SCHEMA_VERSION, STABLEHLO_TEXT_PROFILE_VERSION,
    VHLO_BACKWARD_COMPAT_YEARS, VHLO_FORWARD_COMPAT_YEARS,
};

const LEGACY_UNVERSIONED_MLIR: &str = "\
module @xlaxiom {
  func.func @main(%arg0: tensor<4x4xf32>, %arg1: tensor<4x4xf32>) -> tensor<4x4xf32> {
    %v0 = stablehlo.add %arg0, %arg1 : tensor<4x4xf32>
    return %v0 : tensor<4x4xf32>
  }
}
";

fn with_version_attr(version: &str) -> String {
    LEGACY_UNVERSIONED_MLIR.replacen(
        "module @xlaxiom {",
        &format!("module @xlaxiom attributes {{xlaxiom.stablehlo_version = \"{version}\"}} {{"),
        1,
    )
}

#[test]
fn golden_matrix_accepts_unversioned_legacy_and_explicit_1_0_0_profile() {
    assert_eq!(
        negotiate_stablehlo_text_version(None),
        Ok(CompatibilityStatus::UnversionedLegacy)
    );
    assert_eq!(
        negotiate_stablehlo_text_version(Some("1.0.0")),
        Ok(CompatibilityStatus::Supported)
    );

    let legacy_mod = parse_mlir(LEGACY_UNVERSIONED_MLIR).expect("legacy MLIR must parse");
    let explicit_mod =
        parse_mlir(&with_version_attr(STABLEHLO_TEXT_PROFILE_VERSION)).expect("1.0.0 must parse");
    assert_eq!(emit_mlir(&legacy_mod), emit_mlir(&explicit_mod));
    assert_eq!(emit_mlir(&explicit_mod), LEGACY_UNVERSIONED_MLIR);
}

#[test]
fn golden_matrix_rejects_unsupported_past_minor_and_future_versions_fail_closed() {
    let unsupported_versions = [
        "0.0.0", "0.9.0", "0.99.9", "1.0.1", "1.1.0", "1.9.0", "2.0.0", "3.0.0", "99.0.0",
    ];
    for version in unsupported_versions {
        let neg = negotiate_stablehlo_text_version(Some(version));
        assert!(
            matches!(neg, Err(IrError::UnsupportedStablehloVersion(ref v)) if v == version),
            "expected UnsupportedStablehloVersion for {version:?}, got {neg:?}"
        );
        let parsed = parse_mlir(&with_version_attr(version));
        assert!(
            matches!(parsed, Err(IrError::UnsupportedStablehloVersion(ref v)) if v == version),
            "parse_mlir must fail closed for {version:?}, got {parsed:?}"
        );
    }
}

#[test]
fn golden_matrix_rejects_malformed_version_strings_and_attributes_fail_closed() {
    let malformed_versions = [
        "",
        "1",
        "1.0",
        "1.0.0.0",
        "v1.0.0",
        "01.0.0",
        "1.00.0",
        "1.0.00",
        "1.0.0-rc1",
        "1.0.0+build",
        " 1.0.0",
        "1.0.0 ",
        "1.0.a",
        "-1.0.0",
        "4294967296.0.0",
    ];
    for raw in malformed_versions {
        assert!(
            matches!(SemVer::parse(raw), Err(IrError::UnsupportedStablehloVersion(ref v)) if v == raw),
            "SemVer::parse must reject malformed {raw:?}"
        );
        assert!(
            matches!(
                parse_mlir(&with_version_attr(raw)),
                Err(IrError::UnsupportedStablehloVersion(ref v)) if v == raw
            ),
            "parse_mlir must fail closed for malformed version {raw:?}"
        );
    }

    let malformed_headers = [
        LEGACY_UNVERSIONED_MLIR.replacen(
            "module @xlaxiom {",
            "module @xlaxiom attributes {unknown.attr = \"1.0.0\"} {",
            1,
        ),
        LEGACY_UNVERSIONED_MLIR.replacen("module @xlaxiom {", "module @xlaxiom attributes {} {", 1),
        LEGACY_UNVERSIONED_MLIR.replacen(
            "module @xlaxiom {",
            "module @xlaxiom attributes {xlaxiom.stablehlo_version = 1.0.0} {",
            1,
        ),
    ];
    for header in malformed_headers {
        assert!(
            matches!(parse_mlir(&header), Err(IrError::MlirParseError { .. })),
            "malformed attribute header must return MlirParseError"
        );
    }
}

#[test]
fn capability_descriptor_documents_text_profile_and_vhlo_5y_2y_roadmap() {
    let caps = compiler_capabilities();
    assert_eq!(caps.stablehlo_text.format, IrFormat::StableHloText);
    assert_eq!(caps.stablehlo_text.min_version, SemVer::new(1, 0, 0));
    assert_eq!(caps.stablehlo_text.max_version, SemVer::new(1, 0, 0));
    assert_eq!(caps.stablehlo_text.status, CompatibilityStatus::Supported);
    assert_eq!(caps.stablehlo_text.backward_compat_years, 0);
    assert_eq!(caps.stablehlo_text.forward_compat_years, 0);

    assert_eq!(caps.vhlo_bytecode.format, IrFormat::VhloBytecode);
    assert_eq!(
        caps.vhlo_bytecode.status,
        CompatibilityStatus::PlannedNotImplemented
    );
    assert_eq!(
        caps.vhlo_bytecode.backward_compat_years,
        VHLO_BACKWARD_COMPAT_YEARS
    );
    assert_eq!(
        caps.vhlo_bytecode.forward_compat_years,
        VHLO_FORWARD_COMPAT_YEARS
    );
    assert_eq!(caps.vhlo_bytecode.backward_compat_years, 5);
    assert_eq!(caps.vhlo_bytecode.forward_compat_years, 2);

    assert_eq!(caps.receipt_schema_version, RECEIPT_SCHEMA_VERSION);
    assert_eq!(caps.compile_schema_version, COMPILE_SCHEMA_VERSION);

    assert!(matches!(
        negotiate_vhlo_bytecode_version("1.0.0"),
        Err(IrError::UnsupportedStablehloVersion(ref v)) if v == "vhlo:1.0.0"
    ));
}
