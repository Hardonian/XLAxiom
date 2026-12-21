// SPDX-License-Identifier: Apache-2.0

//! Capability descriptors and fail-closed version negotiation for StableHLO text profiles
//! versus the upstream VHLO portable bytecode compatibility roadmap.
//!
//! # Profile vs. Portable Artifact Contract
//!
//! - **XLAxiom StableHLO text profile (`1.0.0`)**: Strict, canonical textual MLIR subset
//!   supported by [`crate::mlir::parse_mlir`] and [`crate::mlir::emit_mlir`]. Unversioned
//!   legacy modules are accepted under this same profile. Any explicit
//!   `xlaxiom.stablehlo_version` attribute outside `1.0.0` fails closed with
//!   [`IrError::UnsupportedStablehloVersion`].
//! - **Upstream VHLO portable bytecode (roadmap)**: OpenXLA's StableHLO/VHLO compatibility
//!   guarantee targets **5 years backward** and **2 years forward** compatibility across
//!   serialized bytecode artifacts. XLAxiom documents this target in [`compiler_capabilities`]
//!   and fails closed until a native VHLO bytecode codec is implemented.

use std::fmt;

use crate::error::IrError;

/// Supported XLAxiom textual StableHLO profile version string.
pub const STABLEHLO_TEXT_PROFILE_VERSION: &str = "1.0.0";

/// Upstream VHLO portable bytecode backward-compatibility window target (in years).
pub const VHLO_BACKWARD_COMPAT_YEARS: u8 = 5;

/// Upstream VHLO portable bytecode forward-compatibility window target (in years).
pub const VHLO_FORWARD_COMPAT_YEARS: u8 = 2;

/// Canonical compilation receipt schema version supported by this compiler build.
pub const RECEIPT_SCHEMA_VERSION: &str = "xlaxiom.receipt.v1";

/// Canonical `xlaxiom-compile` JSON envelope schema version.
pub const COMPILE_SCHEMA_VERSION: &str = "xlaxiom.compile.v1";

/// Strict `MAJOR.MINOR.PATCH` semantic version (no leading zeros, pre-release, or build tags).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SemVer {
    /// Major version component.
    pub major: u32,
    /// Minor version component.
    pub minor: u32,
    /// Patch version component.
    pub patch: u32,
}

impl SemVer {
    /// Creates a new [`SemVer`] constant.
    #[must_use]
    pub const fn new(major: u32, minor: u32, patch: u32) -> Self {
        Self {
            major,
            minor,
            patch,
        }
    }

    /// Strictly parses `MAJOR.MINOR.PATCH` with ASCII digits only and no leading zeros.
    pub fn parse(raw: &str) -> Result<Self, IrError> {
        let mut parts = raw.split('.');
        let (Some(maj_s), Some(min_s), Some(pat_s), None) =
            (parts.next(), parts.next(), parts.next(), parts.next())
        else {
            return Err(IrError::UnsupportedStablehloVersion(raw.to_string()));
        };

        let major = parse_semver_component(maj_s, raw)?;
        let minor = parse_semver_component(min_s, raw)?;
        let patch = parse_semver_component(pat_s, raw)?;
        Ok(Self {
            major,
            minor,
            patch,
        })
    }
}

impl fmt::Display for SemVer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}.{}.{}", self.major, self.minor, self.patch)
    }
}

fn parse_semver_component(component: &str, full_raw: &str) -> Result<u32, IrError> {
    if component.is_empty()
        || !component.bytes().all(|b| b.is_ascii_digit())
        || (component.len() > 1 && component.starts_with('0'))
    {
        return Err(IrError::UnsupportedStablehloVersion(full_raw.to_string()));
    }
    component
        .parse::<u32>()
        .map_err(|_| IrError::UnsupportedStablehloVersion(full_raw.to_string()))
}

/// Wire format for IR artifacts exchanged with XLAxiom.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum IrFormat {
    /// Canonical textual StableHLO + OpenXLA Shardy MLIR profile.
    StableHloText,
    /// Upstream OpenXLA VHLO portable bytecode artifact format.
    VhloBytecode,
}

/// Negotiation outcome for a declared IR format and version.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CompatibilityStatus {
    /// Explicitly declared version is supported by this compiler build.
    Supported,
    /// Legacy module without a version attribute; accepted under the default 1.0.0 text profile.
    UnversionedLegacy,
    /// Format is on the roadmap (e.g. VHLO 5y/2y portable bytecode) and not yet enabled.
    PlannedNotImplemented,
    /// Version is outside the supported compatibility window.
    Unsupported,
}

/// Capability descriptor for a single IR wire format.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IrProfileCapability {
    /// Wire format described by this capability entry.
    pub format: IrFormat,
    /// Minimum supported version (inclusive).
    pub min_version: SemVer,
    /// Maximum supported version (inclusive).
    pub max_version: SemVer,
    /// Current implementation status of this profile.
    pub status: CompatibilityStatus,
    /// Backward compatibility window in years (`0` for pinned text profiles, `5` for VHLO).
    pub backward_compat_years: u8,
    /// Forward compatibility window in years (`0` for pinned text profiles, `2` for VHLO).
    pub forward_compat_years: u8,
}

/// Full compiler IR profile and receipt schema capability summary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CompilerCapabilities {
    /// Local canonical StableHLO textual profile capability.
    pub stablehlo_text: IrProfileCapability,
    /// Upstream VHLO portable bytecode roadmap capability.
    pub vhlo_bytecode: IrProfileCapability,
    /// Supported compilation receipt schema identifier.
    pub receipt_schema_version: &'static str,
    /// Supported `xlaxiom-compile` JSON envelope schema identifier.
    pub compile_schema_version: &'static str,
}

/// Returns the static capability matrix for this XLAxiom compiler build.
#[must_use]
pub const fn compiler_capabilities() -> CompilerCapabilities {
    CompilerCapabilities {
        stablehlo_text: IrProfileCapability {
            format: IrFormat::StableHloText,
            min_version: SemVer::new(1, 0, 0),
            max_version: SemVer::new(1, 0, 0),
            status: CompatibilityStatus::Supported,
            backward_compat_years: 0,
            forward_compat_years: 0,
        },
        vhlo_bytecode: IrProfileCapability {
            format: IrFormat::VhloBytecode,
            min_version: SemVer::new(1, 0, 0),
            max_version: SemVer::new(1, 0, 0),
            status: CompatibilityStatus::PlannedNotImplemented,
            backward_compat_years: VHLO_BACKWARD_COMPAT_YEARS,
            forward_compat_years: VHLO_FORWARD_COMPAT_YEARS,
        },
        receipt_schema_version: RECEIPT_SCHEMA_VERSION,
        compile_schema_version: COMPILE_SCHEMA_VERSION,
    }
}

/// Negotiates a declared `xlaxiom.stablehlo_version` attribute for textual MLIR input.
///
/// - `None` is accepted as [`CompatibilityStatus::UnversionedLegacy`].
/// - `Some("1.0.0")` is accepted as [`CompatibilityStatus::Supported`].
/// - Any other version string (including malformed or future versions) fails closed with
///   [`IrError::UnsupportedStablehloVersion`].
pub fn negotiate_stablehlo_text_version(
    declared: Option<&str>,
) -> Result<CompatibilityStatus, IrError> {
    let Some(raw) = declared else {
        return Ok(CompatibilityStatus::UnversionedLegacy);
    };
    let parsed = SemVer::parse(raw)?;
    let cap = compiler_capabilities().stablehlo_text;
    if parsed >= cap.min_version && parsed <= cap.max_version {
        Ok(CompatibilityStatus::Supported)
    } else {
        Err(IrError::UnsupportedStablehloVersion(raw.to_string()))
    }
}

/// Negotiates a declared VHLO portable bytecode version.
///
/// Always fails closed until native VHLO bytecode serialization/deserialization is implemented.
pub fn negotiate_vhlo_bytecode_version(declared: &str) -> Result<CompatibilityStatus, IrError> {
    let _ = SemVer::parse(declared)?;
    Err(IrError::UnsupportedStablehloVersion(format!(
        "vhlo:{declared}"
    )))
}
