/// Trait for types that can be stored in a `TensorDigest`.
///
/// T-Digest centroids and weights always stay `f32` (algorithm requirement).
/// This trait provides the conversion needed when incoming values are consumed
/// during `compress()`.
pub trait TensorValue: Copy + Send + Sync + 'static + PartialOrd {
    /// One-byte tag stored as the first field of every saved `TensorDigest` file.
    const DTYPE_TAG: u8;
    /// Convert this value to `f32` for use in centroid arithmetic.
    fn to_f32(self) -> f32;
    /// Construct a value from its `f32` representation (used for centroid-derived bounds).
    fn from_f32(f: f32) -> Self;
    /// Returns `true` if this value is considered non-zero.
    fn is_nonzero(self) -> bool;
    /// Sentinel used to initialise minimum trackers (should be the type's maximum value).
    fn min_sentinel() -> Self;
    /// Sentinel used to initialise maximum trackers (should be the type's minimum value).
    fn max_sentinel() -> Self;
    /// Returns `true` if `slice` contains any NaN value.
    #[inline(always)]
    fn contains_nan(_slice: &[Self]) -> bool {
        false
    }
}

impl TensorValue for f32 {
    const DTYPE_TAG: u8 = 0;
    #[inline(always)]
    fn to_f32(self) -> f32 {
        self
    }
    #[inline(always)]
    fn from_f32(f: f32) -> Self {
        f
    }
    #[inline(always)]
    fn is_nonzero(self) -> bool {
        self.abs() > 1e-12
    }
    fn min_sentinel() -> Self {
        f32::INFINITY
    }
    fn max_sentinel() -> Self {
        f32::NEG_INFINITY
    }
    #[inline]
    fn contains_nan(slice: &[Self]) -> bool {
        // Unrolled chunk check lets LLVM vectorize to NEON/SSE/AVX unordered comparisons
        // without branching on every scalar element.
        let chunks = slice.chunks_exact(8);
        let remainder = chunks.remainder();
        for chunk in chunks {
            let any_nan = chunk[0].is_nan()
                | chunk[1].is_nan()
                | chunk[2].is_nan()
                | chunk[3].is_nan()
                | chunk[4].is_nan()
                | chunk[5].is_nan()
                | chunk[6].is_nan()
                | chunk[7].is_nan();
            if any_nan {
                return true;
            }
        }
        remainder.iter().any(|v| v.is_nan())
    }
}

impl TensorValue for i32 {
    const DTYPE_TAG: u8 = 1;
    #[inline(always)]
    fn to_f32(self) -> f32 {
        self as f32
    }
    #[inline(always)]
    fn from_f32(f: f32) -> Self {
        f as i32
    }
    #[inline(always)]
    fn is_nonzero(self) -> bool {
        self != 0
    }
    fn min_sentinel() -> Self {
        i32::MAX
    }
    fn max_sentinel() -> Self {
        i32::MIN
    }
}
