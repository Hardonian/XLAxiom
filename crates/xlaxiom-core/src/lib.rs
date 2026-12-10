// SPDX-License-Identifier: Apache-2.0

//! Zero-dependency `no_std` core primitives for XLAxiom.
//!
//! # Examples
//!
//! ```rust
//! use xlaxiom_core::{hex_encode, sha256, ulp_distance_f32, DType, Shape};
//!
//! let digest = sha256(b"xlaxiom");
//! assert_eq!(hex_encode(&digest).len(), 64);
//! assert_eq!(ulp_distance_f32(1.0_f32, 1.0_f32 + f32::EPSILON), 1);
//!
//! let shape = Shape::new(vec![2, 4]).expect("non-zero dims");
//! assert_eq!(shape.checked_byte_len(DType::BF16).expect("checked bytes"), 16);
//! ```
//!
//! Provides pure safe implementations of:
//! - [`error::CoreError`]: structured error type implementing `core::error::Error`.
//! - [`sha256`]: FIPS 180-4 SHA-256, RFC 2104/4231 HMAC-SHA256, constant-time equality, and hex codecs.
//! - [`dtype::DType`]: canonical tensor scalar element types and MLIR names.
//! - [`shape::Shape`]: overflow-checked tensor dimensions and NumPy/XLA broadcasting.
//! - [`ulp`]: bit-exact IEEE-754 `f32`/`f64` ULP distances and `bf16` RNE conversions.
//! - [`prng::SplitMix64`]: deterministic PRNG with IEEE-754 edge-value emission.

#![cfg_attr(not(feature = "std"), no_std)]
#![forbid(unsafe_code)]

extern crate alloc;

pub mod dtype;
pub mod error;
pub mod prng;
pub mod sha256;
pub mod shape;
pub mod ulp;

pub use dtype::DType;
pub use error::CoreError;
pub use prng::SplitMix64;
pub use sha256::{ct_eq_32, hex_decode_32, hex_encode, hmac_sha256, sha256, Sha256};
pub use shape::Shape;
pub use ulp::{
    bf16_bits_to_f32, f32_to_bf16_bits_rne, same_bits_or_both_nan_f32, same_sign_zero_f32,
    ulp_distance_f32, ulp_distance_f64,
};
