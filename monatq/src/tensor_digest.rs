use crate::{
    BlockConfig, Knot, RankKnotConfig, Result, TensorValue, block::BlockLayout,
    kernels::rankknot::RankKnotStorage,
};

/// A tensor-wide approximate quantile digest backed by RankKnot (268 bytes of state per block).
///
/// ```
/// use monatq::TensorDigest;
///
/// let mut digest = TensorDigest::<f32>::new(&[2, 2]);
/// digest.update(&[1.0, 2.0, 3.0, 4.0]).unwrap();
/// assert_eq!(digest.quantile(0.5), vec![1.0, 2.0, 3.0, 4.0]);
/// ```
#[repr(transparent)]
pub struct TensorDigest<T: TensorValue> {
    storage: RankKnotStorage<T>,
}

/// Reports the tensor geometry only.
impl<T: TensorValue> std::fmt::Debug for TensorDigest<T> {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("TensorDigest")
            .field("shape", &self.shape())
            .field("block_shape", &self.block_shape())
            .finish_non_exhaustive()
    }
}

impl<T: TensorValue> TensorDigest<T> {
    /// Construct a tensor digest using the default [`RankKnotConfig`].
    pub fn new(shape: &[usize]) -> Self {
        Self::with_config(shape, RankKnotConfig::default())
    }

    /// Construct a tensor digest using an explicit [`RankKnotConfig`].
    pub fn with_config(shape: &[usize], config: RankKnotConfig) -> Self {
        Self::from_storage(RankKnotStorage::with_config(shape, config))
    }

    /// Construct a digest with one-dimensional axis-local groups, selected by size or count.
    /// The axis, the positive size or count, and the resulting layout are validated.
    pub fn with_block_config(
        shape: &[usize],
        config: RankKnotConfig,
        blocks: BlockConfig,
    ) -> Result<Self> {
        let layout = BlockLayout::new(shape, blocks)?;
        Ok(Self::from_storage(RankKnotStorage::with_layout(
            layout, config,
        )))
    }

    /// Construct a blocked digest with the default [`RankKnotConfig`].
    pub fn with_blocks(shape: &[usize], blocks: BlockConfig) -> Result<Self> {
        Self::with_block_config(shape, RankKnotConfig::default(), blocks)
    }

    pub(crate) fn from_storage(storage: RankKnotStorage<T>) -> Self {
        Self { storage }
    }

    /// Shape of the tensors accepted by [`Self::update`], as passed at construction.
    ///
    /// For a blocked digest, query results follow [`Self::block_shape`] instead.
    pub fn shape(&self) -> &[usize] {
        self.storage.shape()
    }

    /// Total number of elements (the product of the shape dimensions).
    pub fn numel(&self) -> usize {
        self.storage.numel()
    }

    /// Compact row-major atomic-block shape used by queries, selections, and merges.
    ///
    /// Equal to [`Self::shape`] for an elementwise digest.
    pub fn block_shape(&self) -> &[usize] {
        self.storage.block_shape()
    }

    /// Number of independently tracked statistical blocks (the product of
    /// [`Self::block_shape`]).
    pub fn block_count(&self) -> usize {
        self.storage.block_count()
    }

    /// The block grouping in resolved form: the axis is a nonnegative index, and a count is
    /// the effective count after clamping to the axis length. A size is reported as
    /// requested; the effective number of groups along the axis is `block_shape()[axis]`.
    pub fn block_config(&self) -> BlockConfig {
        self.storage.block_config()
    }

    /// Active [`RankKnotConfig`] for this digest.
    pub fn config(&self) -> &RankKnotConfig {
        self.storage.config()
    }

    /// Number of accepted samples, including samples flushed for this query.
    pub fn sample_count(&mut self) -> u64 {
        self.flush();
        self.storage.sample_count()
    }

    /// Minimum for each statistical block, in compact row-major order.
    pub fn min(&mut self) -> Vec<f32> {
        self.storage.min()
    }

    /// Maximum for each statistical block, in compact row-major order.
    pub fn max(&mut self) -> Vec<f32> {
        self.storage.max()
    }

    /// Fails with [`crate::Error::IndexOutOfBounds`] if `idx` is not a valid block index.
    pub fn cell_min(&mut self, idx: usize) -> Result<f32> {
        crate::error::check_index(idx, self.block_count())?;
        Ok(self.storage.cell_min(idx))
    }

    /// Fails with [`crate::Error::IndexOutOfBounds`] if `idx` is not a valid block index.
    pub fn cell_max(&mut self, idx: usize) -> Result<f32> {
        crate::error::check_index(idx, self.block_count())?;
        Ok(self.storage.cell_max(idx))
    }

    /// Return the active weighted support knots for one atomic block in ascending value order.
    ///
    /// Fails with [`crate::Error::IndexOutOfBounds`] if `idx` is not a valid block index.
    pub fn cell_knots(&mut self, idx: usize) -> Result<Vec<Knot>> {
        crate::error::check_index(idx, self.block_count())?;
        Ok(self.storage.cell_knots(idx))
    }

    /// Change the tensor shape accepted by [`Self::update`], keeping the current block grouping.
    ///
    /// Each block's full summary stays where it is, and observations still waiting in the
    /// input buffer stay with the elements they already describe. Nothing is flushed or
    /// recompressed. On failure the digest is left unchanged.
    ///
    /// ```
    /// use monatq::TensorDigest;
    ///
    /// let mut digest = TensorDigest::<f32>::new(&[2, 3]);
    /// digest.update(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
    /// digest.reshape(&[3, 2]).unwrap();
    /// assert_eq!(digest.shape(), &[3, 2]);
    /// assert_eq!(digest.quantile(1.0), vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    /// ```
    pub fn reshape(&mut self, shape: &[usize]) -> Result<()> {
        self.storage.reshape(shape)
    }

    /// Change the tensor shape and the block grouping together.
    ///
    /// Preservation rules match [`Self::reshape`]: full per-block state and pending
    /// observations both survive, and a rejected call does not modify the digest.
    pub fn remap(&mut self, shape: &[usize], blocks: BlockConfig) -> Result<()> {
        self.storage.remap(shape, blocks)
    }

    /// Reorder the tensor axes, like numpy's `transpose(axes)` or torch's `permute(*dims)`.
    ///
    /// ```
    /// use monatq::TensorDigest;
    ///
    /// let mut digest = TensorDigest::<f32>::new(&[2, 3]);
    /// digest.update(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
    /// digest.permute(&[1, 0]).unwrap();
    /// assert_eq!(digest.shape(), &[3, 2]);
    /// assert_eq!(digest.quantile(1.0), vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0]);
    /// ```
    pub fn permute(&mut self, axes: &[isize]) -> Result<()> {
        self.storage.permute(axes)
    }

    /// Total flushed observation weight for an atomic block.
    ///
    /// Fails with [`crate::Error::IndexOutOfBounds`] if `idx` is not a valid block index.
    pub fn total_weight(&self, idx: usize) -> Result<u32> {
        self.storage.total_weight(idx)
    }

    /// Add one row-major tensor sample.
    ///
    /// Fails with [`crate::Error::ShapeMismatch`] if `data` does not have exactly
    /// [`Self::numel`] elements, or [`crate::Error::InvalidInput`] if `data` contains a `NaN`
    /// value. The digest is left untouched on error.
    pub fn update(&mut self, data: &[T]) -> Result<()> {
        self.storage.update(data)
    }

    /// Add a contiguous batch of `N` row-major tensor samples (`data.len() == N * numel()`).
    ///
    /// Fails with [`crate::Error::ShapeMismatch`] if `data.len()` is not a multiple of
    /// [`Self::numel`], or [`crate::Error::InvalidInput`] if `data` contains a `NaN` value.
    pub fn update_batch(&mut self, data: &[T]) -> Result<()> {
        self.storage.update_batch(data)
    }

    /// Flush buffered samples into storage.
    pub fn flush(&mut self) {
        self.storage.flush()
    }

    /// Compute one quantile per statistical block, in compact row-major block shape.
    pub fn quantile(&mut self, q: f32) -> Vec<f32> {
        self.storage.quantile(q)
    }

    /// Compute one quantile per statistical block directly into a caller-provided slice of
    /// length [`Self::block_count`], avoiding output allocation.
    ///
    /// Fails with [`crate::Error::ShapeMismatch`] if `out.len() != self.block_count()`.
    pub fn quantile_into(&mut self, q: f32, out: &mut [f32]) -> Result<()> {
        self.storage.quantile_into(q, out)
    }

    /// Compute several quantiles per statistical block.
    pub fn quantiles(&mut self, qs: &[f32]) -> Vec<Vec<f32>> {
        self.storage.quantiles(qs)
    }

    /// Compute several quantiles for one atomic block index.
    ///
    /// Fails with [`crate::Error::IndexOutOfBounds`] if `idx` is not a valid block index.
    pub fn cell_quantiles(&mut self, idx: usize, qs: &[f32]) -> Result<Vec<f32>> {
        self.storage.cell_quantiles(idx, qs)
    }

    /// Estimate the empirical CDF `P(X <= x)` for every statistical block, in compact
    /// row-major block shape.
    pub fn cdf(&mut self, x: f32) -> Vec<f32> {
        self.storage.cdf(x)
    }

    /// Estimate the empirical CDF `P(X <= x)` for each value in `xs` at one atomic block.
    ///
    /// Fails with [`crate::Error::IndexOutOfBounds`] if `idx` is not a valid block index.
    pub fn cell_cdf(&mut self, idx: usize, xs: &[f32]) -> Result<Vec<f32>> {
        self.storage.cell_cdf(idx, xs)
    }

    /// Merge another digest of the same shape and block layout into `self` block-by-block.
    ///
    /// Both digests are flushed first. Fails with [`crate::Error::IncompatibleLayout`] if
    /// `self` and `other` do not have identical shapes and block configurations, leaving
    /// `self` unchanged.
    pub fn merge(&mut self, other: &mut Self) -> Result<()> {
        self.storage.merge(&mut other.storage)
    }

    /// Merge selected atomic blocks into a scalar digest.
    ///
    /// Fails with [`crate::Error::IndexOutOfBounds`] for an invalid block index.
    pub fn merge_cells(&mut self, indices: &[usize]) -> Result<Self> {
        self.storage.merge_cells(indices).map(Self::from_storage)
    }

    /// Merge selected leading-dimension channels into one channel digest.
    ///
    /// Fails with [`crate::Error::IndexOutOfBounds`] for an invalid channel.
    pub fn merge_channels(&mut self, channel_indices: &[usize]) -> Result<Self> {
        self.storage
            .merge_channels(channel_indices)
            .map(Self::from_storage)
    }

    /// Merge every block along `axis` of [`Self::block_shape`], reducing that axis out of the
    /// resulting elementwise digest. Negative axes count from the end (`-1` is the last axis).
    ///
    /// Fails with [`crate::Error::InvalidConfig`] if `axis` does not name an existing block
    /// axis. Merging the only axis of a 1-D digest produces a `[1]` scalar digest.
    pub fn merge_axis(&mut self, axis: isize) -> Result<Self> {
        self.storage.merge_axis(axis).map(Self::from_storage)
    }

    /// Merge every atomic block exactly once into a scalar digest.
    pub fn merge_all(&mut self) -> Result<Self> {
        self.storage.merge_all().map(Self::from_storage)
    }

    /// Analyze the distribution of every statistical block, in compact row-major order.
    pub fn analyze(&mut self) -> Result<Vec<crate::Distribution>> {
        self.storage.analyze()
    }

    /// Return a copy with values centered at zero removed.
    pub fn without_zeros(&mut self) -> Result<Self> {
        Ok(Self::from_storage(self.storage.without_zeros()))
    }

    /// Serialize this digest.
    pub fn to_bytes(&mut self) -> Result<Vec<u8>>
    where
        T: serde::Serialize,
    {
        self.storage.to_bytes()
    }

    /// Save this digest to a file.
    pub fn save(&mut self, path: impl AsRef<std::path::Path>) -> Result<()>
    where
        T: serde::Serialize,
    {
        let bytes = self.to_bytes()?;
        std::fs::write(path, bytes).map_err(crate::Error::Io)
    }

    /// Deserialize a digest.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self>
    where
        T: serde::de::DeserializeOwned,
    {
        RankKnotStorage::from_bytes(bytes).map(Self::from_storage)
    }

    /// Load a digest from a file.
    pub fn load(path: impl AsRef<std::path::Path>) -> Result<Self>
    where
        T: serde::de::DeserializeOwned,
    {
        let bytes = std::fs::read(path).map_err(crate::Error::Io)?;
        Self::from_bytes(&bytes)
    }

    pub(crate) fn from_payload(payload: &[u8]) -> Result<Self>
    where
        T: serde::de::DeserializeOwned,
    {
        RankKnotStorage::from_payload(payload).map(Self::from_storage)
    }

    #[cfg(feature = "visualize")]
    pub fn visualize(&mut self) -> Result<()> {
        self.storage.visualize()
    }

    #[cfg(feature = "visualize")]
    pub fn visualize_until(&mut self, stop: &std::sync::atomic::AtomicBool) -> Result<()> {
        self.storage.visualize_until(stop)
    }
}
