// SPDX-License-Identifier: Apache-2.0

//! Overflow-checked tensor shapes and NumPy/XLA broadcasting.

use alloc::vec;
use alloc::vec::Vec;
use core::fmt;

use crate::dtype::DType;
use crate::error::CoreError;

/// Validated tensor shape whose dimensions are all strictly positive (`>= 1`).
///
/// An empty dimension vector (`[]`) represents a 0-D scalar tensor containing 1 element.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Shape(Vec<usize>);

impl Shape {
    /// Constructs a validated `Shape`, rejecting any zero-sized dimension.
    ///
    /// A 0-D scalar shape `vec![]` is valid and has 1 element.
    pub fn new(dims: Vec<usize>) -> Result<Self, CoreError> {
        for (axis, &dim) in dims.iter().enumerate() {
            if dim == 0 {
                return Err(CoreError::ZeroDimension { axis });
            }
        }
        Ok(Self(dims))
    }

    /// Constructs a 0-D scalar tensor shape (`[]`).
    #[must_use]
    pub fn scalar() -> Self {
        Self(Vec::new())
    }

    /// Returns the dimension slice.
    #[must_use]
    pub fn dims(&self) -> &[usize] {
        &self.0
    }

    /// Returns the tensor rank (number of dimensions).
    #[must_use]
    pub fn rank(&self) -> usize {
        self.0.len()
    }

    /// Computes total element count using checked multiplication.
    pub fn checked_num_elements(&self) -> Result<usize, CoreError> {
        let mut total: usize = 1;
        for &dim in &self.0 {
            total = total.checked_mul(dim).ok_or(CoreError::ShapeOverflow)?;
        }
        Ok(total)
    }

    /// Computes total tensor byte length for `dtype` using checked arithmetic.
    pub fn checked_byte_len(&self, dtype: DType) -> Result<usize, CoreError> {
        let elements = self.checked_num_elements()?;
        elements
            .checked_mul(dtype.byte_width())
            .ok_or(CoreError::ByteLengthOverflow)
    }

    /// Computes the NumPy/XLA broadcast shape of `self` and `other`.
    pub fn broadcast_with(&self, other: &Shape) -> Result<Shape, CoreError> {
        let left = &self.0;
        let right = &other.0;
        let out_rank = left.len().max(right.len());
        let mut out = vec![0usize; out_rank];

        for axis_from_right in 0..out_rank {
            let l = left
                .len()
                .checked_sub(1 + axis_from_right)
                .map_or(1, |idx| left[idx]);
            let r = right
                .len()
                .checked_sub(1 + axis_from_right)
                .map_or(1, |idx| right[idx]);

            let merged = if l == r {
                l
            } else if l == 1 {
                r
            } else if r == 1 {
                l
            } else {
                return Err(CoreError::IncompatibleBroadcast {
                    left: l,
                    right: r,
                    axis_from_right,
                });
            };
            out[out_rank - 1 - axis_from_right] = merged;
        }

        Ok(Self(out))
    }
}

impl fmt::Display for Shape {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("[")?;
        for (i, dim) in self.0.iter().enumerate() {
            if i > 0 {
                f.write_str(", ")?;
            }
            write!(f, "{dim}")?;
        }
        f.write_str("]")
    }
}

#[cfg(test)]
mod tests {
    use alloc::vec;

    use super::Shape;
    use crate::dtype::DType;
    use crate::error::CoreError;

    #[test]
    fn scalar_shape_properties() {
        let scalar = Shape::new(vec![]).expect("0-D scalar should be valid");
        assert_eq!(scalar, Shape::scalar());
        assert_eq!(scalar.rank(), 0);
        assert_eq!(scalar.dims(), &[]);
        assert_eq!(scalar.checked_num_elements(), Ok(1));
        assert_eq!(scalar.checked_byte_len(DType::F64), Ok(8));
        assert_eq!(scalar.checked_byte_len(DType::Bool), Ok(1));
    }

    #[test]
    fn rejects_zero_dimensions() {
        assert_eq!(
            Shape::new(vec![0]),
            Err(CoreError::ZeroDimension { axis: 0 })
        );
        assert_eq!(
            Shape::new(vec![4, 0, 2]),
            Err(CoreError::ZeroDimension { axis: 1 })
        );
    }

    #[test]
    fn overflow_detection_for_elements_and_bytes() {
        let huge = Shape::new(vec![usize::MAX, 2]).expect("positive dimensions should construct");
        assert_eq!(huge.checked_num_elements(), Err(CoreError::ShapeOverflow));
        assert_eq!(
            huge.checked_byte_len(DType::Bool),
            Err(CoreError::ShapeOverflow)
        );

        let fits_elements = Shape::new(vec![usize::MAX / 2 + 1]).expect("valid 1-D shape");
        assert_eq!(fits_elements.checked_num_elements(), Ok(usize::MAX / 2 + 1));
        assert_eq!(
            fits_elements.checked_byte_len(DType::Bool),
            Ok(usize::MAX / 2 + 1)
        );
        assert_eq!(
            fits_elements.checked_byte_len(DType::F32),
            Err(CoreError::ByteLengthOverflow)
        );
    }

    #[test]
    fn broadcast_rules_match_numpy_xla() {
        let scalar = Shape::scalar();
        let mat = Shape::new(vec![2, 3]).unwrap();
        assert_eq!(scalar.broadcast_with(&mat), Ok(mat.clone()));
        assert_eq!(mat.broadcast_with(&scalar), Ok(mat.clone()));
        assert_eq!(scalar.broadcast_with(&scalar), Ok(scalar.clone()));

        let a = Shape::new(vec![4, 1, 5]).unwrap();
        let b = Shape::new(vec![3, 1]).unwrap();
        assert_eq!(a.broadcast_with(&b), Ok(Shape::new(vec![4, 3, 5]).unwrap()));
        assert_eq!(b.broadcast_with(&a), Ok(Shape::new(vec![4, 3, 5]).unwrap()));

        let bad_a = Shape::new(vec![2, 3]).unwrap();
        let bad_b = Shape::new(vec![2, 4]).unwrap();
        assert_eq!(
            bad_a.broadcast_with(&bad_b),
            Err(CoreError::IncompatibleBroadcast {
                left: 3,
                right: 4,
                axis_from_right: 0,
            })
        );
    }
}
