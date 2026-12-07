/// Trait for types that can be stored in a `TensorDigest`.
///
/// RankKnot knots and weights always stay `f32` (algorithm requirement).
/// This trait provides the conversion needed when incoming values are consumed
/// during compression.
pub trait TensorValue: Copy + Send + Sync + 'static {
    /// One-byte tag stored in every saved `TensorDigest` snapshot header.
    const DTYPE_TAG: u8;
    /// Convert this value to `f32` for knot arithmetic.
    fn to_f32(self) -> f32;
    /// Construct a value from its `f32` representation.
    fn from_f32(f: f32) -> Self;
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
}
