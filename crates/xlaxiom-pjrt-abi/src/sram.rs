// SPDX-License-Identifier: Apache-2.0

//! Fixed-capacity aligned bump allocator backed exclusively by caller-provided SRAM slices.

use core::fmt;
use core::marker::PhantomData;
use core::ptr::NonNull;

use crate::abi::PJRT_Error_Code;

/// Marker trait for primitive types where all-zero bit patterns represent valid initialized values.
///
/// # Safety
/// Implementors must have no invalid all-zero bit representations and no interior mutability.
// SAFETY: Sealed marker trait implemented below only for primitive numeric types and `bool`
// (where `0u8` is `false`), all of which are valid when zero-initialized.
pub unsafe trait SramZeroable: Copy {}

// SAFETY: `u8` has no invalid bit patterns; all-zero is `0u8`.
unsafe impl SramZeroable for u8 {}
// SAFETY: `i8` has no invalid bit patterns; all-zero is `0i8`.
unsafe impl SramZeroable for i8 {}
// SAFETY: `u16` has no invalid bit patterns; all-zero is `0u16`.
unsafe impl SramZeroable for u16 {}
// SAFETY: `i16` has no invalid bit patterns; all-zero is `0i16`.
unsafe impl SramZeroable for i16 {}
// SAFETY: `u32` has no invalid bit patterns; all-zero is `0u32`.
unsafe impl SramZeroable for u32 {}
// SAFETY: `i32` has no invalid bit patterns; all-zero is `0i32`.
unsafe impl SramZeroable for i32 {}
// SAFETY: `u64` has no invalid bit patterns; all-zero is `0u64`.
unsafe impl SramZeroable for u64 {}
// SAFETY: `i64` has no invalid bit patterns; all-zero is `0i64`.
unsafe impl SramZeroable for i64 {}
// SAFETY: `usize` has no invalid bit patterns; all-zero is `0usize`.
unsafe impl SramZeroable for usize {}
// SAFETY: `isize` has no invalid bit patterns; all-zero is `0isize`.
unsafe impl SramZeroable for isize {}
// SAFETY: `f32` all-zero bit pattern `0x0000_0000` is `+0.0_f32`.
unsafe impl SramZeroable for f32 {}
// SAFETY: `f64` all-zero bit pattern `0x0000_0000_0000_0000` is `+0.0_f64`.
unsafe impl SramZeroable for f64 {}
// SAFETY: `bool` represents `false` with byte `0x00`.
unsafe impl SramZeroable for bool {}

/// Shared internal raw-pointer bump engine used by both [`SramArena`] and SRAM-backed
/// [`crate::abi::PJRT_Client`] instances without creating overlapping `&mut [u8]` retags.
#[derive(Debug)]
pub(crate) struct RawSramBump {
    pub(crate) base: NonNull<u8>,
    pub(crate) capacity: usize,
    pub(crate) offset: usize,
    pub(crate) peak_bytes: usize,
    pub(crate) alloc_count: usize,
}

impl RawSramBump {
    #[inline]
    pub(crate) fn from_slice(backing: &mut [u8]) -> Self {
        let capacity = backing.len();
        let base = NonNull::from(backing).cast::<u8>();
        Self {
            base,
            capacity,
            offset: 0,
            peak_bytes: 0,
            alloc_count: 0,
        }
    }

    /// Creates a bump state from pre-validated raw parts.
    ///
    /// # Safety
    /// `base` must point to a writable contiguous allocation of `capacity` bytes (disjoint from
    /// any live references), and `offset <= peak_bytes <= capacity`.
    // SAFETY: Caller upholds provenance, capacity bounds, and offset invariants.
    #[inline]
    pub(crate) unsafe fn from_raw_parts(
        base: NonNull<u8>,
        capacity: usize,
        offset: usize,
        peak_bytes: usize,
        alloc_count: usize,
    ) -> Self {
        Self {
            base,
            capacity,
            offset,
            peak_bytes,
            alloc_count,
        }
    }

    pub(crate) fn alloc_aligned(
        &mut self,
        size: usize,
        align: usize,
    ) -> Result<NonNull<u8>, PJRT_Error_Code> {
        if align == 0 || !align.is_power_of_two() {
            return Err(PJRT_Error_Code::ResourceExhausted);
        }
        if self.offset > self.capacity {
            return Err(PJRT_Error_Code::Internal);
        }

        // SAFETY: `self.base` is valid for `self.capacity` bytes and `self.offset <= self.capacity`,
        // so `add(self.offset)` stays within or one-past-the-end of the backing slice.
        let cur_ptr = unsafe { self.base.as_ptr().add(self.offset) };
        let pad = cur_ptr.align_offset(align);
        if pad == usize::MAX {
            return Err(PJRT_Error_Code::ResourceExhausted);
        }
        let start = self
            .offset
            .checked_add(pad)
            .ok_or(PJRT_Error_Code::ResourceExhausted)?;
        let end = start
            .checked_add(size)
            .ok_or(PJRT_Error_Code::ResourceExhausted)?;
        if end > self.capacity {
            return Err(PJRT_Error_Code::ResourceExhausted);
        }

        // SAFETY: `start <= end <= self.capacity`, so `add(start)` is within or one-past-the-end
        // of the backing allocation and remains non-null with `SharedReadWrite` provenance.
        let ptr = unsafe { self.base.as_ptr().add(start) };
        let non_null = NonNull::new(ptr).ok_or(PJRT_Error_Code::ResourceExhausted)?;
        self.offset = end;
        if end > self.peak_bytes {
            self.peak_bytes = end;
        }
        self.alloc_count = self.alloc_count.saturating_add(1);
        Ok(non_null)
    }

    #[inline]
    pub(crate) fn reset(&mut self) {
        self.offset = 0;
        self.alloc_count = 0;
    }
}

/// Fixed-capacity aligned bump allocator backed exclusively by a caller-provided `&'a mut [u8]`.
///
/// Never performs heap allocations, tracks high-water peak usage across resets, and maintains
/// clean raw-pointer provenance across disjoint allocations under Miri Stacked/Tree Borrows.
pub struct SramArena<'a> {
    raw: RawSramBump,
    _marker: PhantomData<&'a mut [u8]>,
}

impl<'a> SramArena<'a> {
    /// Constructs a new [`SramArena`] backed exclusively by `backing`.
    #[must_use]
    pub fn new(backing: &'a mut [u8]) -> Self {
        Self {
            raw: RawSramBump::from_slice(backing),
            _marker: PhantomData,
        }
    }

    /// Total SRAM capacity budget in bytes.
    #[must_use]
    pub const fn budget_bytes(&self) -> usize {
        self.raw.capacity
    }

    /// Bytes currently consumed from the backing slice (including alignment padding).
    #[must_use]
    pub const fn used_bytes(&self) -> usize {
        self.raw.offset
    }

    /// High-water mark of bytes consumed across all allocations (preserved across [`Self::reset`]).
    #[must_use]
    pub const fn peak_bytes(&self) -> usize {
        self.raw.peak_bytes
    }

    /// Remaining unallocated bytes in the backing slice.
    #[must_use]
    pub const fn remaining_bytes(&self) -> usize {
        self.raw.capacity.saturating_sub(self.raw.offset)
    }

    /// Number of allocations satisfied since creation or the last [`Self::reset`].
    #[must_use]
    pub const fn alloc_count(&self) -> usize {
        self.raw.alloc_count
    }

    /// Resets the bump cursor and allocation counter to zero while preserving [`Self::peak_bytes`].
    pub fn reset(&mut self) {
        self.raw.reset();
    }

    /// Allocates `size` bytes aligned to `align` from the backing SRAM slice.
    ///
    /// Returns [`PJRT_Error_Code::ResourceExhausted`] on zero `align`, non-power-of-two `align`,
    /// arithmetic overflow, or out-of-memory without touching the heap or mutating arena state.
    pub fn alloc_aligned(
        &mut self,
        size: usize,
        align: usize,
    ) -> Result<NonNull<u8>, PJRT_Error_Code> {
        self.raw.alloc_aligned(size, align)
    }

    /// Allocates and zero-initializes `size` bytes aligned to `align`, returning a raw pointer
    /// suitable for holding multiple concurrent disjoint SRAM buffers.
    pub fn alloc_zeroed_raw(
        &mut self,
        size: usize,
        align: usize,
    ) -> Result<NonNull<u8>, PJRT_Error_Code> {
        let ptr = self.alloc_aligned(size, align)?;
        // SAFETY: `ptr` was just allocated for `size` writable bytes inside `self.raw` and does
        // not alias any active slice; writing `size` zero bytes is within bounds.
        unsafe {
            core::ptr::write_bytes(ptr.as_ptr(), 0, size);
        }
        Ok(ptr)
    }

    /// Allocates and zero-initializes a raw byte slice `[u8; len]` aligned to `align`.
    pub fn alloc_bytes_zeroed(
        &mut self,
        len: usize,
        align: usize,
    ) -> Result<&mut [u8], PJRT_Error_Code> {
        let ptr = self.alloc_zeroed_raw(len, align)?;
        // SAFETY: `ptr` is non-null, valid for `len` initialized `u8` bytes, and `&mut self`
        // prevents overlapping mutable borrows for the lifetime of the returned slice.
        Ok(unsafe { core::slice::from_raw_parts_mut(ptr.as_ptr(), len) })
    }

    /// Allocates and zero-initializes a typed slice `&mut [T]` of length `len` from SRAM.
    pub fn alloc_slice_zeroed<T: SramZeroable>(
        &mut self,
        len: usize,
    ) -> Result<&mut [T], PJRT_Error_Code> {
        let elem_size = core::mem::size_of::<T>();
        let elem_align = core::mem::align_of::<T>();
        let byte_len = len
            .checked_mul(elem_size)
            .ok_or(PJRT_Error_Code::ResourceExhausted)?;
        let ptr = self.alloc_zeroed_raw(byte_len, elem_align)?;
        // SAFETY: `ptr` is non-null, aligned to `align_of::<T>()`, valid for `len` zeroed `T`
        // elements (`T: SramZeroable` guarantees all-zero bytes are valid), and exclusively
        // borrowed for the lifetime of `&mut self`.
        Ok(unsafe { core::slice::from_raw_parts_mut(ptr.as_ptr().cast::<T>(), len) })
    }
}

impl fmt::Debug for SramArena<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SramArena")
            .field("budget_bytes", &self.budget_bytes())
            .field("used_bytes", &self.used_bytes())
            .field("peak_bytes", &self.peak_bytes())
            .field("alloc_count", &self.alloc_count())
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::SramArena;
    use crate::abi::PJRT_Error_Code;

    #[repr(C, align(64))]
    struct AlignedBacking([u8; 512]);

    #[test]
    fn arena_enforces_alignment_bounds_overflow_and_reset() {
        let mut storage = AlignedBacking([0xAAu8; 512]);
        let mut arena = SramArena::new(&mut storage.0);

        assert_eq!(arena.budget_bytes(), 512);
        assert_eq!(arena.used_bytes(), 0);
        assert_eq!(arena.peak_bytes(), 0);
        assert_eq!(arena.alloc_count(), 0);

        // Reject invalid alignments without advancing state.
        assert_eq!(
            arena.alloc_aligned(16, 0),
            Err(PJRT_Error_Code::ResourceExhausted)
        );
        assert_eq!(
            arena.alloc_aligned(16, 3),
            Err(PJRT_Error_Code::ResourceExhausted)
        );
        assert_eq!(
            arena.alloc_aligned(16, 6),
            Err(PJRT_Error_Code::ResourceExhausted)
        );
        assert_eq!(arena.used_bytes(), 0);
        assert_eq!(arena.alloc_count(), 0);

        // Reject size overflow without panic or wraparound.
        assert_eq!(
            arena.alloc_aligned(usize::MAX, 8),
            Err(PJRT_Error_Code::ResourceExhausted)
        );
        assert_eq!(
            arena.alloc_slice_zeroed::<u64>(usize::MAX / 4),
            Err(PJRT_Error_Code::ResourceExhausted)
        );

        // Concurrent disjoint raw allocations remain valid under Miri.
        let p1 = arena.alloc_aligned(13, 1).expect("unaligned byte alloc");
        let p2 = arena.alloc_aligned(32, 32).expect("32-byte aligned alloc");
        assert_eq!((p2.as_ptr() as usize) % 32, 0);
        // SAFETY: `p1` and `p2` are disjoint non-null allocations of 13 and 32 bytes.
        unsafe {
            p1.as_ptr().write_bytes(0x11, 13);
            p2.as_ptr().write_bytes(0x22, 32);
            assert_eq!(*p1.as_ptr().add(12), 0x11);
            assert_eq!(*p2.as_ptr().add(31), 0x22);
        }

        let peak_before_reset = arena.peak_bytes();
        assert!(peak_before_reset >= 64);
        assert_eq!(arena.alloc_count(), 2);

        // OOM leaves state unchanged.
        assert_eq!(
            arena.alloc_aligned(512, 8),
            Err(PJRT_Error_Code::ResourceExhausted)
        );
        assert_eq!(arena.alloc_count(), 2);

        // Typed slice zeroed after prior raw writes.
        let slice = arena
            .alloc_slice_zeroed::<f32>(8)
            .expect("zeroed f32 slice fits");
        assert_eq!(slice.len(), 8);
        assert!(slice.iter().all(|&v| v.to_bits() == 0));
        slice[0] = -0.0_f32;
        slice[7] = 42.5_f32;

        // Reset restores cursor and alloc_count while preserving peak high-water mark.
        let peak_after_slice = arena.peak_bytes();
        arena.reset();
        assert_eq!(arena.used_bytes(), 0);
        assert_eq!(arena.alloc_count(), 0);
        assert_eq!(arena.peak_bytes(), peak_after_slice);

        let reused = arena.alloc_slice_zeroed::<u64>(64).expect("full 512 bytes");
        assert_eq!(reused.len(), 64);
        assert!(reused.iter().all(|&w| w == 0));
        assert_eq!(arena.used_bytes(), 512);
        assert_eq!(arena.remaining_bytes(), 0);
        assert_eq!(arena.peak_bytes(), 512);
    }

    #[test]
    fn empty_arena_handles_zero_and_nonzero_allocs() {
        let mut empty = [];
        let mut arena = SramArena::new(&mut empty);
        assert_eq!(arena.budget_bytes(), 0);
        assert!(arena.alloc_aligned(0, 1).is_ok());
        assert_eq!(
            arena.alloc_aligned(1, 1),
            Err(PJRT_Error_Code::ResourceExhausted)
        );
    }
}
