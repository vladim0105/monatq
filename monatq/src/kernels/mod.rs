pub(crate) mod rankknot;

/// One weighted support location in a [`crate::TensorDigest`] summary.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Knot {
    /// Representative value (exact for pure knots, weighted mean for mixed knots).
    pub value: f32,
    /// Stored observation count for this knot.
    pub count: u32,
    /// `true` when this knot represents one exact repeated value rather than a merged group.
    pub pure: bool,
}

/// Configuration for [`crate::TensorDigest`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RankKnotConfig {
    /// New values each block collects before parallel compression. The digest buffers
    /// `ceil(buffer_capacity / block_len)` whole tensor rows, so with one-element blocks this
    /// is the number of buffered samples. When one sample already fills a block, or when this
    /// is zero, every sample is compressed immediately without a buffer.
    pub buffer_capacity: usize,
}

impl Default for RankKnotConfig {
    fn default() -> Self {
        Self {
            buffer_capacity: 16,
        }
    }
}
