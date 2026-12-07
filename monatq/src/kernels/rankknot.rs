use std::sync::Mutex;

use rayon::prelude::*;

use crate::{
    Result, TensorValue,
    block::BlockLayout,
    error::{check_index, check_sample_len},
    kernels::{DigestKernel, RankKnot, RankKnotConfig, sealed},
    tensor_digest::StorageOperations,
};

pub const RANK_KNOT_K: usize = 32;

/// Knot records in the reusable merge buffer. Each record is 16 bytes, so this is 32 KiB.
///
/// One compression reads at most this many knots. [`MERGE_FANIN`] is how many summaries fit,
/// since each summary contributes at most [`RANK_KNOT_K`] knots.
const MERGE_ENTRY_BUDGET: usize = 32 * 1024 / 16;

/// Summaries combined by one compression node.
///
/// Selections wider than this are split into this many chunks. Each chunk is compressed back
/// to [`RANK_KNOT_K`] knots, then those summaries are compressed together. The longest path
/// is `ceil(log_F(M))` compressions for `F = MERGE_FANIN`.
const MERGE_FANIN: usize = MERGE_ENTRY_BUDGET / RANK_KNOT_K;

/// Leading byte of a RankKnot snapshot payload.
///
/// The crate-level [`crate::from_bytes`] loader uses this tag to identify the kernel.
/// Typed loaders also check it so a snapshot cannot be decoded with the wrong kernel.
pub(crate) const RANK_KNOT_KERNEL_TAG: u8 = 0x52;

/// Snapshot format revision. Bump whenever the field layout below changes.
const RANK_KNOT_FORMAT_VERSION: u16 = 8;

/// On-disk form of [`RankKnotStorage`].
///
/// The encoding constants travel with the data. `RANK_KNOT_K` is an unstable internal, so a
/// snapshot written by a future build with a different knot count must be rejected rather
/// than decoded into a state of the wrong width.
///
/// The generic fields let serialization borrow storage directly while deserialization owns
/// the decoded values.
#[derive(serde::Serialize, serde::Deserialize)]
struct RankKnotSnapshot<
    C = Vec<RankKnotCore>,
    K = CountStore,
    L = BlockLayout,
    O = Vec<(usize, u64)>,
> {
    kernel_tag: u8,
    format_version: u16,
    knot_count: u32,
    dtype_tag: u8,
    sample_count: u64,
    cores: C,
    counts: K,
    layout: L,
    overflow_weights: O,
}

/// The leading fields of [`RankKnotSnapshot`], in the same order.
///
/// bincode encodes struct fields sequentially with no framing, so deserializing a prefix
/// struct reads exactly those fields and stops. That lets the crate-level loader identify a
/// snapshot's kernel and element type without decoding megabytes of knots first.
#[derive(serde::Deserialize)]
struct RankKnotHeader {
    kernel_tag: u8,
    format_version: u16,
    #[allow(dead_code)]
    knot_count: u32,
    dtype_tag: u8,
}

/// Identify an uncompressed payload without fully decoding it.
///
/// Returns `None` when the payload is not a RankKnot snapshot at all, so the caller can try
/// another kernel; returns `Some(dtype_tag)` when it is.
pub(crate) fn peek_dtype_tag(payload: &[u8]) -> Option<u8> {
    let header: RankKnotHeader = bincode2::deserialize(payload).ok()?;
    (header.kernel_tag == RANK_KNOT_KERNEL_TAG).then_some(header.dtype_tag)
}

fn invalid_data(message: impl Into<String>) -> crate::Error {
    crate::Error::InvalidSnapshot(message.into())
}

/// Persistent per-block representatives, purity flags, and exact extrema (140 bytes).
///
/// Every field is `f32` for every element type `T`. The crate-wide contract reports
/// quantiles and extrema as `f32` regardless of the input type, and the t-digest kernel
/// likewise keeps `f32` centroids for `i32` tensors, so widening this state would add cost
/// without changing a single observable answer.
#[repr(C)]
#[derive(Clone, Copy, serde::Serialize, serde::Deserialize)]
pub(crate) struct RankKnotCore {
    values: [f32; RANK_KNOT_K],
    pure_mask: u32,
    min: f32,
    max: f32,
}

const _: () = assert!(std::mem::size_of::<RankKnotCore>() == 140);

impl Default for RankKnotCore {
    fn default() -> Self {
        Self {
            values: [0.0; RANK_KNOT_K],
            pure_mask: 0,
            min: f32::INFINITY,
            max: f32::NEG_INFINITY,
        }
    }
}

/// Exact per-knot observation counts for all blocks.
///
/// Starts in `U16` (64 B/block, exact up to 65,535 observations per knot) and losslessly
/// promotes to `U32` (128 B/block) the first time any knot exceeds `u16::MAX`.
#[derive(Clone, serde::Serialize, serde::Deserialize)]
enum CountStore {
    U16(Vec<[u16; RANK_KNOT_K]>),
    U32(Vec<[u32; RANK_KNOT_K]>),
}

impl CountStore {
    fn new_u16(len: usize) -> Self {
        Self::U16(vec![[0; RANK_KNOT_K]; len])
    }

    fn new_u32(len: usize) -> Self {
        Self::U32(vec![[0; RANK_KNOT_K]; len])
    }

    fn len(&self) -> usize {
        match self {
            Self::U16(v) => v.len(),
            Self::U32(v) => v.len(),
        }
    }

    fn promote_to_u32(&mut self) {
        if let Self::U16(counts_u16) = self {
            let widened: Vec<[u32; RANK_KNOT_K]> = counts_u16
                .iter()
                .map(|row| std::array::from_fn(|i| u32::from(row[i])))
                .collect();
            *self = Self::U32(widened);
        }
    }

    fn permute(&mut self, order: &[usize]) {
        match self {
            Self::U16(v) => {
                *v = order.iter().map(|&old| v[old]).collect();
            }
            Self::U32(v) => {
                *v = order.iter().map(|&old| v[old]).collect();
            }
        }
    }

    fn count_total_at(&self, pos: usize) -> u64 {
        match self {
            Self::U16(v) => count_total(&v[pos]),
            Self::U32(v) => count_total(&v[pos]),
        }
    }

    fn get_u32(&self, pos: usize) -> [u32; RANK_KNOT_K] {
        match self {
            Self::U16(v) => std::array::from_fn(|i| u32::from(v[pos][i])),
            Self::U32(v) => v[pos],
        }
    }
}

/// Deferred `u16` -> `u32` promotion record collected during parallel `process_batch`.
struct PromotionRecord {
    pos: usize,
    counts: [u32; RANK_KNOT_K],
    overflow: Option<u64>,
}

/// Complete single-block summary used as a temporary value during tree merges.
#[derive(Clone, Copy, Default)]
struct MergedSummary {
    core: RankKnotCore,
    counts: [u32; RANK_KNOT_K],
    weight: u64,
}

trait KnotCount: Copy + Send + Sync + 'static {
    fn to_u64(self) -> u64;
    fn is_zero(self) -> bool;
}

impl KnotCount for u16 {
    #[inline(always)]
    fn to_u64(self) -> u64 {
        u64::from(self)
    }
    #[inline(always)]
    fn is_zero(self) -> bool {
        self == 0
    }
}

impl KnotCount for u32 {
    #[inline(always)]
    fn to_u64(self) -> u64 {
        u64::from(self)
    }
    #[inline(always)]
    fn is_zero(self) -> bool {
        self == 0
    }
}

#[inline]
fn overflow_weight_for(overflows: &[(usize, u64)], pos: usize) -> Option<u64> {
    if overflows.is_empty() {
        return None;
    }
    overflows
        .binary_search_by_key(&pos, |&(idx, _)| idx)
        .ok()
        .map(|i| overflows[i].1)
}

fn upsert_overflow_weights(overflows: &mut Vec<(usize, u64)>, updates: &[(usize, u64)]) {
    if updates.is_empty() {
        return;
    }
    for &(pos, weight) in updates {
        match overflows.binary_search_by_key(&pos, |&(idx, _)| idx) {
            Ok(i) => overflows[i].1 = weight,
            Err(i) => overflows.insert(i, (pos, weight)),
        }
    }
}

fn remap_overflow_weights(overflows: &mut Vec<(usize, u64)>, new_to_old: &[usize]) {
    if overflows.is_empty() {
        return;
    }
    let mut remapped = Vec::with_capacity(overflows.len());
    for (new_pos, &old_pos) in new_to_old.iter().enumerate() {
        if let Some(weight) = overflow_weight_for(overflows, old_pos) {
            remapped.push((new_pos, weight));
        }
    }
    *overflows = remapped;
}

#[derive(Clone, Copy)]
struct Entry {
    value: f32,
    weight: u64,
    pure: bool,
}

const _: () = assert!(std::mem::size_of::<Entry>() * MERGE_ENTRY_BUDGET == 32 * 1024);
const _: () = assert!(MERGE_FANIN * RANK_KNOT_K == MERGE_ENTRY_BUDGET);

/// Positions per L1-resident transpose tile in elementwise `process_batch`.
const TILE_POSITIONS: usize = 64;

/// Minimum block count before `merge_range` fans out the top level across Rayon workers.
const PARALLEL_MERGE_MIN_BLOCKS: usize = 256;

/// Maximum buffered row count that uses a stack-allocated L1 transpose tile (4 KiB).
const STACK_TILE_MAX_ROWS: usize = 16;

struct RankKnotScratch {
    incoming: Vec<f32>,
    sortable: Vec<u32>,
    tile: Vec<f32>,
    entries: Vec<Entry>,
    boundaries: [usize; RANK_KNOT_K - 1],
}

impl RankKnotScratch {
    fn new_tiled(rows: usize, tile_positions: usize) -> Self {
        Self {
            incoming: Vec::new(),
            sortable: if rows == 16 || rows <= 1 {
                Vec::new()
            } else {
                Vec::with_capacity(rows)
            },
            tile: if rows <= STACK_TILE_MAX_ROWS {
                Vec::new()
            } else {
                vec![0.0; tile_positions * rows]
            },
            entries: Vec::with_capacity(RANK_KNOT_K + rows),
            boundaries: [0; RANK_KNOT_K - 1],
        }
    }

    fn new_strided(values_per_block: usize) -> Self {
        Self {
            incoming: Vec::with_capacity(values_per_block),
            sortable: if values_per_block == 16 || values_per_block <= 1 {
                Vec::new()
            } else {
                Vec::with_capacity(values_per_block)
            },
            tile: Vec::new(),
            entries: Vec::with_capacity(RANK_KNOT_K + values_per_block),
            boundaries: [0; RANK_KNOT_K - 1],
        }
    }
}

/// Per-position RankKnot summaries for one tensor.
///
/// # Element types and precision
///
/// Summary state is `f32` regardless of `T`, so an `i32` stream is summarised at `f32`
/// resolution: magnitudes above 2^24 (16,777,216) are not exactly representable and both
/// knots and extrema round to the nearest `f32`. This is not a RankKnot-specific limit. The
/// crate reports quantiles as `f32` for every element type and the t-digest kernel keeps
/// `f32` centroids for `i32` tensors too, so the ceiling is the same on either kernel.
///
/// `T` survives here only where it is genuinely load-bearing: the input buffer holds raw
/// `T` so ingestion stays a `copy_from_slice`, and the snapshot records `T::DTYPE_TAG` so an
/// `i32` snapshot cannot be loaded as `f32`.
pub(crate) struct RankKnotStorage<T> {
    layout: BlockLayout,
    config: RankKnotConfig,
    /// Allocated lazily on the first buffered `update`, so loaded snapshots, merges, and
    /// filtered digests hold zero row-buffer memory until new samples arrive.
    row_buffer: Vec<T>,
    buffer_rows: usize,
    n_buffered: usize,
    sample_count: u64,
    cores: Vec<RankKnotCore>,
    counts: CountStore,
    /// Sparse exact `u64` observation counts for blocks whose counts were halved to fit `u32`.
    /// Empty (0 heap bytes) unless a knot exceeds `u32::MAX` (~4.29B observations).
    overflow_weights: Vec<(usize, u64)>,
}

impl<T: TensorValue> RankKnotStorage<T> {
    pub(crate) fn with_config(shape: &[usize], config: RankKnotConfig) -> Self {
        Self::with_layout(BlockLayout::default_for(shape), config)
    }

    pub(crate) fn with_layout(layout: BlockLayout, config: RankKnotConfig) -> Self {
        let buffer_rows = layout.buffer_rows(config.buffer_capacity);
        let _ = layout
            .input_numel()
            .checked_mul(buffer_rows)
            .expect("row buffer size overflow");
        let state_count = layout.block_count();
        Self {
            layout,
            config,
            row_buffer: Vec::new(),
            buffer_rows,
            n_buffered: 0,
            sample_count: 0,
            cores: vec![RankKnotCore::default(); state_count],
            counts: CountStore::new_u16(state_count),
            overflow_weights: Vec::new(),
        }
    }

    fn observation_weight(&self, pos: usize) -> u64 {
        overflow_weight_for(&self.overflow_weights, pos)
            .unwrap_or_else(|| self.counts.count_total_at(pos))
    }

    /// Merge row-major samples, borrowing either the input directly or the row buffer.
    fn process_batch(
        layout: &BlockLayout,
        cores: &mut [RankKnotCore],
        counts: &mut CountStore,
        overflow_weights: &mut Vec<(usize, u64)>,
        sample_count: &mut u64,
        data: &[T],
        rows: usize,
    ) {
        match counts {
            CountStore::U16(counts_u16) => {
                let promotions: Mutex<Vec<PromotionRecord>> = Mutex::new(Vec::new());
                Self::process_batch_inner(
                    layout,
                    cores,
                    counts_u16,
                    data,
                    rows,
                    |pos, core, count_slot, incoming, entries, boundaries| {
                        ingest_sorted_incoming_u16(
                            pos,
                            core,
                            count_slot,
                            incoming,
                            entries,
                            boundaries,
                            &promotions,
                        );
                    },
                );
                let promoted = promotions.into_inner().unwrap();
                if !promoted.is_empty() {
                    counts.promote_to_u32();
                    let CountStore::U32(counts_u32) = counts else {
                        unreachable!();
                    };
                    let mut new_overflows = Vec::new();
                    for record in promoted {
                        counts_u32[record.pos] = record.counts;
                        if let Some(ov) = record.overflow {
                            new_overflows.push((record.pos, ov));
                        }
                    }
                    upsert_overflow_weights(overflow_weights, &new_overflows);
                }
            }
            CountStore::U32(counts_u32) => {
                let new_overflows: Mutex<Vec<(usize, u64)>> = Mutex::new(Vec::new());
                let existing_overflows: &[(usize, u64)] = overflow_weights.as_slice();
                Self::process_batch_inner(
                    layout,
                    cores,
                    counts_u32,
                    data,
                    rows,
                    |pos, core, count_slot, incoming, entries, boundaries| {
                        let old_overflow = overflow_weight_for(existing_overflows, pos);
                        if let Some(updated_overflow) = ingest_sorted_incoming_u32(
                            core,
                            count_slot,
                            old_overflow,
                            incoming,
                            entries,
                            boundaries,
                        ) {
                            new_overflows.lock().unwrap().push((pos, updated_overflow));
                        }
                    },
                );
                let updates = new_overflows.into_inner().unwrap();
                upsert_overflow_weights(overflow_weights, &updates);
            }
        }
        *sample_count = sample_count.saturating_add(rows as u64);
    }

    fn process_batch_inner<C: KnotCount>(
        layout: &BlockLayout,
        cores: &mut [RankKnotCore],
        counts: &mut [[C; RANK_KNOT_K]],
        data: &[T],
        rows: usize,
        ingest: impl Fn(
            usize,
            &mut RankKnotCore,
            &mut [C; RANK_KNOT_K],
            &[f32],
            &mut Vec<Entry>,
            &mut [usize; RANK_KNOT_K - 1],
        ) + Sync,
    ) {
        let input_numel = layout.input_numel();
        if layout.each_element_is_a_block() && rows > 1 {
            let tile_positions = cores.len().min(TILE_POSITIONS);
            cores
                .par_chunks_mut(TILE_POSITIONS)
                .zip(counts.par_chunks_mut(TILE_POSITIONS))
                .enumerate()
                .for_each_init(
                    || RankKnotScratch::new_tiled(rows, tile_positions),
                    |scratch, (chunk_index, (core_chunk, count_chunk))| {
                        let base = chunk_index * TILE_POSITIONS;
                        let chunk_len = core_chunk.len();
                        if rows <= STACK_TILE_MAX_ROWS {
                            // Stack-allocated L1 tile avoids any per-worker heap allocation.
                            let mut stack_tile = [[0.0_f32; STACK_TILE_MAX_ROWS]; TILE_POSITIONS];
                            for (row_idx, row) in data.chunks_exact(input_numel).enumerate() {
                                let src = &row[base..base + chunk_len];
                                for (offset, &val) in src.iter().enumerate() {
                                    stack_tile[offset][row_idx] = val.to_f32();
                                }
                            }
                            for (offset, (core, count_slot)) in core_chunk
                                .iter_mut()
                                .zip(count_chunk.iter_mut())
                                .enumerate()
                            {
                                let incoming = &mut stack_tile[offset][..rows];
                                sort_f32_total(incoming, &mut scratch.sortable);
                                ingest(
                                    base + offset,
                                    core,
                                    count_slot,
                                    incoming,
                                    &mut scratch.entries,
                                    &mut scratch.boundaries,
                                );
                            }
                        } else {
                            for (row_idx, row) in data.chunks_exact(input_numel).enumerate() {
                                let src = &row[base..base + chunk_len];
                                for (offset, &val) in src.iter().enumerate() {
                                    scratch.tile[offset * rows + row_idx] = val.to_f32();
                                }
                            }
                            for (offset, (core, count_slot)) in core_chunk
                                .iter_mut()
                                .zip(count_chunk.iter_mut())
                                .enumerate()
                            {
                                let incoming =
                                    &mut scratch.tile[offset * rows..(offset + 1) * rows];
                                sort_f32_total(incoming, &mut scratch.sortable);
                                ingest(
                                    base + offset,
                                    core,
                                    count_slot,
                                    incoming,
                                    &mut scratch.entries,
                                    &mut scratch.boundaries,
                                );
                            }
                        }
                    },
                );
        } else {
            let values_per_block = rows * layout.max_block_len();
            cores
                .par_iter_mut()
                .zip(counts.par_iter_mut())
                .with_min_len(64)
                .enumerate()
                .for_each_init(
                    || RankKnotScratch::new_strided(values_per_block),
                    |scratch, (position, (core, count_slot))| {
                        scratch.incoming.clear();
                        let (start, stride, len) = layout.span(position);
                        if stride == 1 {
                            for row in data.chunks_exact(input_numel) {
                                scratch
                                    .incoming
                                    .extend(row[start..start + len].iter().map(|v| v.to_f32()));
                            }
                        } else {
                            for row in data.chunks_exact(input_numel) {
                                scratch
                                    .incoming
                                    .extend((0..len).map(|k| row[start + k * stride].to_f32()));
                            }
                        }
                        sort_f32_total(&mut scratch.incoming, &mut scratch.sortable);
                        ingest(
                            position,
                            core,
                            count_slot,
                            &scratch.incoming,
                            &mut scratch.entries,
                            &mut scratch.boundaries,
                        );
                    },
                );
        }
    }

    pub(crate) fn sample_count(&self) -> u64 {
        self.sample_count
    }

    pub(crate) fn config(&self) -> &RankKnotConfig {
        &self.config
    }

    pub(crate) fn min(&mut self) -> Vec<f32> {
        self.flush();
        self.cores.iter().map(|core| core.min).collect()
    }

    pub(crate) fn max(&mut self) -> Vec<f32> {
        self.flush();
        self.cores.iter().map(|core| core.max).collect()
    }

    /// Callers reach this through `TensorDigest`, which validates `idx` first.
    pub(crate) fn cell_min(&mut self, idx: usize) -> f32 {
        self.flush();
        self.cores[idx].min
    }

    /// Callers reach this through `TensorDigest`, which validates `idx` first.
    pub(crate) fn cell_max(&mut self, idx: usize) -> f32 {
        self.flush();
        self.cores[idx].max
    }

    /// Number of atomic blocks per channel in compact block geometry.
    fn spatial_size(&self) -> usize {
        let shape = self.layout.shape();
        let ndim = shape.len();
        if ndim < 2 {
            self.layout.block_count()
        } else {
            shape[ndim - 2] * shape[ndim - 1]
        }
    }

    /// Merge selected flat-indexed blocks into a single-block digest.
    ///
    /// Selections of at most [`MERGE_FANIN`] blocks are compressed in one pass. Wider selections
    /// are split into that many chunks, each chunk is compressed back to [`RANK_KNOT_K`] knots,
    /// and those summaries are compressed together. Every compression takes knot counts as
    /// population weights, sorts that support, coalesces equal values, and runs the ingestion
    /// compressor. Relative population weights survive for unequal-sized blocks, and extrema
    /// are exact unions.
    ///
    /// Scratch is one 32 KiB buffer, reused at every node. A selection of `M` blocks keeps one
    /// fan-in of partial summaries per level and recompresses `ceil(log_F(M))` times along the
    /// longest path, with `F = MERGE_FANIN`.
    pub(crate) fn merge_cells(&mut self, indices: &[usize]) -> Result<Self> {
        self.flush();
        self.merge_n(indices.len(), &|offset| indices[offset])
    }

    /// Merge every position of the selected leading-dimension channels into one digest.
    ///
    /// A "channel" is a contiguous block of `H×W` flat positions; for a 4-D tensor
    /// `[B, C, H, W]` the channel flat index is `b * C + c`. The selected blocks go through
    /// the same balanced compression as [`Self::merge_cells`].
    pub(crate) fn merge_channels(&mut self, channel_indices: &[usize]) -> Result<Self> {
        let hw = self.spatial_size();
        let mut cells = Vec::with_capacity(channel_indices.len() * hw);
        for &channel in channel_indices {
            let start = channel
                .checked_mul(hw)
                .ok_or(crate::Error::IndexOutOfBounds {
                    index: usize::MAX,
                    numel: self.layout.block_count(),
                })?;
            let end = start
                .checked_add(hw)
                .and_then(|value| value.checked_sub(1))
                .ok_or(crate::Error::IndexOutOfBounds {
                    index: usize::MAX,
                    numel: self.layout.block_count(),
                })?;
            check_index(end, self.layout.block_count())?;
            cells.extend(start..=end);
        }
        self.merge_cells(&cells)
    }

    /// Merge every tensor position into one single-position digest.
    pub(crate) fn merge_all(&mut self) -> Result<Self> {
        self.flush();
        let count = self.layout.block_count();
        self.merge_n(count, &|offset| offset)
    }

    /// Balanced merge of `len` blocks addressed by `index_of`.
    ///
    /// `index_of` maps a dense offset in `0..len` to a flat block index. `merge_all` uses the
    /// identity so it does not allocate an index vector; `merge_cells` passes the caller's
    /// selection.
    fn merge_n(&self, len: usize, index_of: &(impl Fn(usize) -> usize + Sync)) -> Result<Self> {
        let mut merged = RankKnotStorage::with_config(&[1], self.config);
        if len == 0 {
            return Ok(merged);
        }
        let summary = if len >= PARALLEL_MERGE_MIN_BLOCKS {
            self.merge_range_parallel(0, len, index_of)?
        } else {
            let mut entries = Vec::with_capacity(MERGE_ENTRY_BUDGET);
            let mut boundaries = [0_usize; RANK_KNOT_K - 1];
            self.merge_range(0, len, index_of, &mut entries, &mut boundaries)?
        };
        // A scalar merged digest receives one observation per represented source observation,
        // so future scalar updates continue with the same old/new weighting.
        merged.cores[0] = summary.core;
        let max_count = summary.counts.iter().copied().max().unwrap_or(0);
        if max_count <= u32::from(u16::MAX) {
            let row = std::array::from_fn(|i| summary.counts[i] as u16);
            merged.counts = CountStore::U16(vec![row]);
        } else {
            merged.counts = CountStore::U32(vec![summary.counts]);
        }
        let stored_total = count_total(&summary.counts);
        if summary.weight > stored_total {
            merged.overflow_weights.push((0, summary.weight));
        }
        merged.sample_count = summary.weight;
        Ok(merged)
    }

    /// Parallel top-level fan-out of the `MERGE_FANIN`-way reduction tree.
    ///
    /// Each Rayon worker reuses one 32 KiB support buffer across the subtrees it handles, then
    /// the root combines the `MERGE_FANIN` partial summaries.
    fn merge_range_parallel(
        &self,
        base: usize,
        len: usize,
        index_of: &(impl Fn(usize) -> usize + Sync),
    ) -> Result<MergedSummary> {
        let mut ranges = [(0_usize, 0_usize); MERGE_FANIN];
        let mut cursor = 0;
        for (slot, range) in ranges.iter_mut().enumerate() {
            let slots_left = MERGE_FANIN - slot;
            let take = (len - cursor).div_ceil(slots_left);
            *range = (base + cursor, take);
            cursor += take;
        }
        debug_assert_eq!(cursor, len);

        let parts: Vec<MergedSummary> = ranges
            .par_iter()
            .map_init(
                || (Vec::with_capacity(MERGE_ENTRY_BUDGET), [0_usize; RANK_KNOT_K - 1]),
                |(entries, boundaries), &(chunk_base, chunk_len)| {
                    self.merge_range(chunk_base, chunk_len, index_of, entries, boundaries)
                },
            )
            .collect::<Result<Vec<_>>>()?;

        let mut entries = Vec::with_capacity(MERGE_ENTRY_BUDGET);
        let mut boundaries = [0_usize; RANK_KNOT_K - 1];
        Ok(compress_support(&parts, &mut entries, &mut boundaries))
    }

    fn merge_range(
        &self,
        base: usize,
        len: usize,
        index_of: &impl Fn(usize) -> usize,
        entries: &mut Vec<Entry>,
        boundaries: &mut [usize; RANK_KNOT_K - 1],
    ) -> Result<MergedSummary> {
        let mut parts = [MergedSummary::default(); MERGE_FANIN];
        if len <= MERGE_FANIN {
            for (offset, slot) in parts.iter_mut().enumerate().take(len) {
                let index = index_of(base + offset);
                check_index(index, self.layout.block_count())?;
                *slot = MergedSummary {
                    core: self.cores[index],
                    counts: self.counts.get_u32(index),
                    weight: self.observation_weight(index),
                };
            }
            return Ok(compress_support(&parts[..len], entries, boundaries));
        }

        // As-even chunks, with the extra blocks given to the earlier chunks. Every chunk is
        // shorter than `len`, so the recursion terminates.
        let mut cursor = 0;
        for (slot, part) in parts.iter_mut().enumerate() {
            let slots_left = MERGE_FANIN - slot;
            let take = (len - cursor).div_ceil(slots_left);
            *part = self.merge_range(base + cursor, take, index_of, entries, boundaries)?;
            cursor += take;
        }
        debug_assert_eq!(cursor, len);
        Ok(compress_support(&parts, entries, boundaries))
    }

    /// Return a copy with knots sitting at zero removed.
    ///
    /// Intended for inspecting sparse tensors where exact zeros dominate the density and
    /// hide the shape of everything else.
    ///
    /// The surviving knots keep their counts and are re-run through the shared compressor.
    /// Quantiles of the result are therefore quantiles
    /// *of the nonzero subpopulation*, not of the original stream.
    ///
    /// One consequence is worth stating plainly: `sample_count` is storage-wide in RankKnot,
    /// not per position, so it cannot be reduced to "the number of nonzero observations" —
    /// that count differs per position. It is carried over unchanged and no longer agrees
    /// with the filtered distribution. Treat a filtered digest as a shape to look at, not as
    /// a population to count.
    pub(crate) fn without_zeros(&mut self) -> Self {
        self.flush();
        let mut filtered = RankKnotStorage::with_layout(self.layout.clone(), self.config);
        filtered.sample_count = self.sample_count;
        let state_count = self.layout.block_count();

        match &self.counts {
            CountStore::U16(src_counts) => {
                let CountStore::U16(ref mut dst_counts) = filtered.counts else {
                    unreachable!();
                };
                filtered
                    .cores
                    .par_iter_mut()
                    .zip(dst_counts.par_iter_mut())
                    .zip(self.cores.par_iter().zip(src_counts.par_iter()))
                    .with_min_len(64)
                    .for_each_init(
                        || (Vec::with_capacity(RANK_KNOT_K), [0_usize; RANK_KNOT_K - 1]),
                        |(entries, boundaries), ((target_core, target_counts), (src_core, src_c))| {
                            entries.clear();
                            let mut total = 0_u64;
                            let mut max_pure = 0_u64;
                            for (index, &count) in src_c.iter().enumerate() {
                                if count == 0 {
                                    break;
                                }
                                if !src_core.values[index].is_nonzero() {
                                    continue;
                                }
                                let weight = u64::from(count);
                                let pure = src_core.pure_mask & (1_u32 << index) != 0;
                                total += weight;
                                if pure && weight > max_pure {
                                    max_pure = weight;
                                }
                                entries.push(Entry {
                                    value: src_core.values[index],
                                    weight,
                                    pure,
                                });
                            }
                            if entries.is_empty() {
                                target_core.min = 0.0;
                                target_core.max = 0.0;
                                return;
                            }
                            target_core.min = if src_core.min.is_nonzero() {
                                src_core.min
                            } else {
                                entries[0].value
                            };
                            target_core.max = if src_core.max.is_nonzero() {
                                src_core.max
                            } else {
                                entries[entries.len() - 1].value
                            };
                            // Every surviving entry came from a `u16` count, and removing zeros
                            // cannot increase counts unless coalescing merges knots; use the
                            // exact `u16` path (safe because `entries.len() <= RANK_KNOT_K`).
                            let mut u32_counts = [0_u32; RANK_KNOT_K];
                            compress_and_store_u32(
                                entries,
                                total,
                                max_pure,
                                target_core,
                                &mut u32_counts,
                                boundaries,
                            );
                            for (dst, &src) in target_counts.iter_mut().zip(&u32_counts) {
                                *dst = src as u16;
                            }
                        },
                    );
            }
            CountStore::U32(src_counts) => {
                filtered.counts = CountStore::new_u32(state_count);
                let CountStore::U32(ref mut dst_counts) = filtered.counts else {
                    unreachable!();
                };
                let new_overflows: Mutex<Vec<(usize, u64)>> = Mutex::new(Vec::new());
                let src_overflows: &[(usize, u64)] = self.overflow_weights.as_slice();
                filtered
                    .cores
                    .par_iter_mut()
                    .zip(dst_counts.par_iter_mut())
                    .enumerate()
                    .zip(self.cores.par_iter().zip(src_counts.par_iter()))
                    .with_min_len(64)
                    .for_each_init(
                        || (Vec::with_capacity(RANK_KNOT_K), [0_usize; RANK_KNOT_K - 1]),
                        |(entries, boundaries),
                         ((pos, (target_core, target_counts)), (src_core, src_c))| {
                            entries.clear();
                            let total = count_total(src_c);
                            let obs_weight =
                                overflow_weight_for(src_overflows, pos).unwrap_or(total);
                            let mut surviving_weight = 0_u64;
                            let mut max_pure = 0_u64;
                            for (index, &count) in src_c.iter().enumerate() {
                                if count == 0 {
                                    break;
                                }
                                if !src_core.values[index].is_nonzero() {
                                    continue;
                                }
                                let weight = population_weight(count, obs_weight, total);
                                let pure = src_core.pure_mask & (1_u32 << index) != 0;
                                surviving_weight = surviving_weight.saturating_add(weight);
                                if pure && weight > max_pure {
                                    max_pure = weight;
                                }
                                entries.push(Entry {
                                    value: src_core.values[index],
                                    weight,
                                    pure,
                                });
                            }
                            if entries.is_empty() {
                                target_core.min = 0.0;
                                target_core.max = 0.0;
                                return;
                            }
                            target_core.min = if src_core.min.is_nonzero() {
                                src_core.min
                            } else {
                                entries[0].value
                            };
                            target_core.max = if src_core.max.is_nonzero() {
                                src_core.max
                            } else {
                                entries[entries.len() - 1].value
                            };
                            let halved = compress_and_store_u32(
                                entries,
                                surviving_weight,
                                max_pure,
                                target_core,
                                target_counts,
                                boundaries,
                            );
                            if halved {
                                new_overflows.lock().unwrap().push((pos, surviving_weight));
                            }
                        },
                    );
                let updates = new_overflows.into_inner().unwrap();
                upsert_overflow_weights(&mut filtered.overflow_weights, &updates);
            }
        }
        filtered
    }

    /// Flush pending rows and return a zstd-compressed bincode snapshot.
    ///
    /// Only the compressed summary state is persisted. Buffered rows are folded in by the
    /// flush, and `buffer_capacity` is deliberately *not* stored: it is an ingestion tuning
    /// knob that does not affect the encoded distribution, so a loaded digest starts from
    /// [`RankKnotConfig::default`] and callers who care must reapply their own value.
    #[allow(clippy::wrong_self_convention)]
    pub(crate) fn to_bytes(&mut self) -> Result<Vec<u8>> {
        self.flush();
        let snapshot = RankKnotSnapshot {
            kernel_tag: RANK_KNOT_KERNEL_TAG,
            format_version: RANK_KNOT_FORMAT_VERSION,
            knot_count: RANK_KNOT_K as u32,
            dtype_tag: T::DTYPE_TAG,
            sample_count: self.sample_count,
            cores: self.cores.as_slice(),
            counts: &self.counts,
            layout: &self.layout,
            overflow_weights: self.overflow_weights.as_slice(),
        };
        let payload =
            bincode2::serialize(&snapshot).map_err(|error| invalid_data(error.to_string()))?;
        zstd::encode_all(payload.as_slice(), 3).map_err(crate::Error::Io)
    }

    /// Load and decompress a snapshot from memory.
    pub(crate) fn from_bytes(bytes: &[u8]) -> Result<Self> {
        let payload = zstd::decode_all(bytes).map_err(|error| invalid_data(error.to_string()))?;
        Self::from_payload(&payload)
    }

    /// Decode an uncompressed snapshot payload.
    ///
    /// Every field that the reader relies on is validated before it is used. The kernel and
    /// version header is checked before the full state is decoded. Inconsistent lengths or
    /// counts are rejected before query use.
    pub(crate) fn from_payload(payload: &[u8]) -> Result<Self> {
        let header: RankKnotHeader =
            bincode2::deserialize(payload).map_err(|error| invalid_data(error.to_string()))?;
        if header.kernel_tag != RANK_KNOT_KERNEL_TAG {
            return Err(invalid_data(format!(
                "not a RankKnot snapshot: kernel tag {} but expected {RANK_KNOT_KERNEL_TAG}",
                header.kernel_tag
            )));
        }
        if header.format_version != RANK_KNOT_FORMAT_VERSION {
            return Err(invalid_data(format!(
                "unsupported RankKnot snapshot version {} but expected {RANK_KNOT_FORMAT_VERSION}",
                header.format_version
            )));
        }
        let snapshot: RankKnotSnapshot =
            bincode2::deserialize(payload).map_err(|error| invalid_data(error.to_string()))?;

        if snapshot.knot_count as usize != RANK_KNOT_K {
            return Err(invalid_data(format!(
                "snapshot encoding mismatch: K={} but this build uses K={RANK_KNOT_K}",
                snapshot.knot_count
            )));
        }
        let expected_tag = T::DTYPE_TAG;
        if snapshot.dtype_tag != expected_tag {
            return Err(invalid_data(format!(
                "dtype mismatch: snapshot contains tag {} but expected {expected_tag}",
                snapshot.dtype_tag
            )));
        }

        snapshot.layout.validate()?;
        let state_count = snapshot.layout.block_count();
        if snapshot.cores.len() != state_count || snapshot.counts.len() != state_count {
            return Err(invalid_data(
                "snapshot arrays do not match the stored shape",
            ));
        }

        // Validate sparse overflow_weights: strictly ascending valid block indices, and each
        // stored weight must strictly exceed the corresponding knot count sum.
        let mut prev_pos: Option<usize> = None;
        for &(pos, weight) in &snapshot.overflow_weights {
            if pos >= state_count {
                return Err(invalid_data(format!(
                    "overflow weight index {pos} out of bounds for {state_count} blocks"
                )));
            }
            if prev_pos.is_some_and(|prev| pos <= prev) {
                return Err(invalid_data(
                    "overflow_weights indices must be strictly ascending",
                ));
            }
            let total = snapshot.counts.count_total_at(pos);
            if total > weight {
                return Err(invalid_data(format!(
                    "position {pos}: knot counts sum to {total}, inconsistent with observation weight {weight}"
                )));
            }
            prev_pos = Some(pos);
        }

        match &snapshot.counts {
            CountStore::U16(counts_u16) => {
                for (position, (core, counts)) in
                    snapshot.cores.iter().zip(counts_u16.iter()).enumerate()
                {
                    validate_state(core, counts, position)?;
                }
            }
            CountStore::U32(counts_u32) => {
                for (position, (core, counts)) in
                    snapshot.cores.iter().zip(counts_u32.iter()).enumerate()
                {
                    validate_state(core, counts, position)?;
                }
            }
        }

        let mut storage = Self::with_layout(snapshot.layout, RankKnotConfig::default());
        storage.sample_count = snapshot.sample_count;
        storage.cores = snapshot.cores;
        storage.counts = snapshot.counts;
        storage.overflow_weights = snapshot.overflow_weights;
        Ok(storage)
    }

    /// Move summaries when the compact block order changes. Pending rows stay put: they
    /// are stored in flat element order, and a legal retarget keeps each block's elements.
    fn apply_layout(&mut self, change: crate::block::LayoutChange) {
        if let Some(order) = &change.new_to_old {
            self.cores = order.iter().map(|&old| self.cores[old]).collect();
            self.counts.permute(order);
            remap_overflow_weights(&mut self.overflow_weights, order);
        }
        if let Some(order) = &change.element_order
            && self.n_buffered > 0
        {
            crate::block::permute_rows(&mut self.row_buffer, self.n_buffered, order);
        }
        debug_assert_eq!(
            change.layout.buffer_rows(self.config.buffer_capacity),
            self.buffer_rows
        );
        self.layout = change.layout;
    }
}

/// Reject a decoded state that violates an invariant the query path assumes.
///
/// Queries stay memory-safe on any input, so these checks exist to prevent a corrupt or
/// hand-edited snapshot from silently producing wrong quantiles.
fn validate_state<C: KnotCount>(
    core: &RankKnotCore,
    counts: &[C; RANK_KNOT_K],
    position: usize,
) -> Result<()> {
    if core.min.is_nan() || core.max.is_nan() {
        return Err(invalid_data(format!(
            "position {position}: extrema contain NaN, which RankKnot does not support"
        )));
    }

    let mut first: Option<f32> = None;
    let mut previous: Option<f32> = None;
    let mut seen_zero = false;
    for (index, &count) in counts.iter().enumerate() {
        let is_pure = core.pure_mask & (1_u32 << index) != 0;
        if count.is_zero() {
            seen_zero = true;
            if is_pure {
                return Err(invalid_data(format!(
                    "position {position}: inactive knot {index} has purity bit set"
                )));
            }
            continue;
        }
        if seen_zero {
            return Err(invalid_data(format!(
                "position {position}: active knots are not contiguous at index {index}"
            )));
        }
        let value = core.values[index];
        if value.is_nan() {
            return Err(invalid_data(format!(
                "position {position}: knot {index} is NaN, which RankKnot does not support"
            )));
        }
        if !value.is_finite() && !is_pure {
            return Err(invalid_data(format!(
                "position {position}: non-finite knot {index} must be marked pure"
            )));
        }
        if previous.is_some_and(|previous| previous.total_cmp(&value).is_gt()) {
            return Err(invalid_data(format!(
                "position {position}: knot values are not in ascending order at index {index}"
            )));
        }
        if first.is_none() {
            first = Some(value);
        }
        previous = Some(value);
    }
    if let (Some(first_value), Some(last_value)) = (first, previous)
        && (core.min > first_value || last_value > core.max)
    {
        return Err(invalid_data(format!(
            "position {position}: extrema [{}, {}] do not bound active knots [{first_value}, {last_value}]",
            core.min, core.max
        )));
    }
    Ok(())
}

#[inline]
fn count_total<C: KnotCount>(counts: &[C; RANK_KNOT_K]) -> u64 {
    counts.iter().map(|&count| count.to_u64()).sum()
}

/// The population weight a knot represents when merged with new support.
///
/// Exactly `count` unless the state was halved to fit `u32`; then the count is scaled back up
/// by `observation_weight / count_total` so old knots are not underweighted against new data.
/// Floor division keeps the rescaled sum at or below `observation_weight`, and since
/// `observation_weight >= count_total` the result is never below `count`.
fn population_weight(count: u32, observation_weight: u64, count_total: u64) -> u64 {
    if observation_weight <= count_total {
        return u64::from(count);
    }
    (u128::from(count) * u128::from(observation_weight) / u128::from(count_total)) as u64
}

impl<T: TensorValue> sealed::Kernel<T> for RankKnot {
    type Storage = RankKnotStorage<T>;

    fn create_storage(shape: &[usize], config: <Self as DigestKernel<T>>::Config) -> Self::Storage {
        RankKnotStorage::with_config(shape, config)
    }

    fn create_storage_with_layout(
        layout: BlockLayout,
        config: <Self as DigestKernel<T>>::Config,
    ) -> Self::Storage {
        RankKnotStorage::with_layout(layout, config)
    }
}

impl<T: TensorValue> DigestKernel<T> for RankKnot {
    type Config = RankKnotConfig;
}

impl<T: TensorValue> StorageOperations<T> for RankKnotStorage<T> {
    fn shape(&self) -> &[usize] {
        self.layout.input_shape()
    }
    fn numel(&self) -> usize {
        self.layout.input_numel()
    }
    fn block_shape(&self) -> &[usize] {
        self.layout.shape()
    }
    fn block_count(&self) -> usize {
        self.layout.block_count()
    }
    fn block_config(&self) -> crate::BlockConfig {
        self.layout.config()
    }

    fn reshape(&mut self, shape: &[usize]) -> Result<()> {
        let change = self
            .layout
            .retarget(shape, self.layout.config(), "reshape")?;
        self.apply_layout(change);
        Ok(())
    }

    fn remap(&mut self, shape: &[usize], blocks: crate::BlockConfig) -> Result<()> {
        let change = self.layout.retarget(shape, blocks, "remap")?;
        self.apply_layout(change);
        Ok(())
    }

    fn permute(&mut self, axes: &[isize]) -> Result<()> {
        let change = self.layout.permute(axes)?;
        self.apply_layout(change);
        Ok(())
    }

    fn total_weight(&self, idx: usize) -> Result<u32> {
        check_index(idx, self.layout.block_count())?;
        Ok(self.observation_weight(idx).min(u64::from(u32::MAX)) as u32)
    }

    fn update(&mut self, data: &[T]) -> Result<()> {
        let input_numel = self.layout.input_numel();
        check_sample_len(data.len(), input_numel)?;
        if T::contains_nan(data) {
            return Err(crate::Error::InvalidInput {
                reason: "NaN values are not supported by RankKnot",
            });
        }
        if self.buffer_rows == 0 {
            Self::process_batch(
                &self.layout,
                &mut self.cores,
                &mut self.counts,
                &mut self.overflow_weights,
                &mut self.sample_count,
                data,
                1,
            );
            return Ok(());
        }
        if self.row_buffer.is_empty() {
            self.row_buffer = vec![T::from_f32(0.0); input_numel * self.buffer_rows];
        }
        let start = self.n_buffered * input_numel;
        self.row_buffer[start..start + input_numel].copy_from_slice(data);
        self.n_buffered += 1;
        if self.n_buffered == self.buffer_rows {
            self.flush();
        }
        Ok(())
    }

    fn flush(&mut self) {
        if self.n_buffered == 0 {
            return;
        }
        Self::process_batch(
            &self.layout,
            &mut self.cores,
            &mut self.counts,
            &mut self.overflow_weights,
            &mut self.sample_count,
            &self.row_buffer[..self.n_buffered * self.layout.input_numel()],
            self.n_buffered,
        );
        self.n_buffered = 0;
    }

    fn quantile(&mut self, q: f32) -> Vec<f32> {
        self.flush();
        match &self.counts {
            CountStore::U16(counts) => self
                .cores
                .par_iter()
                .zip(counts.par_iter())
                .with_min_len(64)
                .map(|(core, c)| query(core, c, q))
                .collect(),
            CountStore::U32(counts) => self
                .cores
                .par_iter()
                .zip(counts.par_iter())
                .with_min_len(64)
                .map(|(core, c)| query(core, c, q))
                .collect(),
        }
    }

    fn quantiles(&mut self, qs: &[f32]) -> Vec<Vec<f32>> {
        self.flush();
        if qs.is_empty() {
            return Vec::new();
        }
        if qs.len() == 1 {
            return vec![self.quantile(qs[0])];
        }
        let n_states = self.cores.len();
        let n_qs = qs.len();
        // Evaluate all requested probabilities for each state in a single parallel pass so
        // each state is streamed from memory once and `count_total` is computed once.
        let mut per_state = vec![0.0_f32; n_states * n_qs];
        match &self.counts {
            CountStore::U16(counts) => {
                per_state
                    .par_chunks_mut(n_qs)
                    .zip(self.cores.par_iter().zip(counts.par_iter()))
                    .with_min_len(64)
                    .for_each(|(dst, (core, c))| {
                        query_many(core, c, qs, dst);
                    });
            }
            CountStore::U32(counts) => {
                per_state
                    .par_chunks_mut(n_qs)
                    .zip(self.cores.par_iter().zip(counts.par_iter()))
                    .with_min_len(64)
                    .for_each(|(dst, (core, c))| {
                        query_many(core, c, qs, dst);
                    });
            }
        }

        let mut results = vec![vec![0.0_f32; n_states]; n_qs];
        for (state_idx, row) in per_state.chunks_exact(n_qs).enumerate() {
            for (q_idx, &val) in row.iter().enumerate() {
                results[q_idx][state_idx] = val;
            }
        }
        results
    }

    fn cell_quantiles(&mut self, idx: usize, qs: &[f32]) -> Result<Vec<f32>> {
        check_index(idx, self.layout.block_count())?;
        self.flush();
        let mut out = vec![0.0_f32; qs.len()];
        match &self.counts {
            CountStore::U16(counts) => query_many(&self.cores[idx], &counts[idx], qs, &mut out),
            CountStore::U32(counts) => query_many(&self.cores[idx], &counts[idx], qs, &mut out),
        }
        Ok(out)
    }

    fn merge_cells(&mut self, indices: &[usize]) -> Result<Self> {
        RankKnotStorage::merge_cells(self, indices)
    }

    fn merge_channels(&mut self, channel_indices: &[usize]) -> Result<Self> {
        RankKnotStorage::merge_channels(self, channel_indices)
    }

    fn merge_all(&mut self) -> Result<Self> {
        RankKnotStorage::merge_all(self)
    }

    fn analyze(&mut self) -> Result<Vec<crate::Distribution>> {
        self.flush();
        Ok(match &self.counts {
            CountStore::U16(counts) => self
                .cores
                .par_iter()
                .zip(counts.par_iter())
                .with_min_len(64)
                .map(|(core, c)| {
                    if c[0] == 0 {
                        return crate::Distribution::Unknown;
                    }
                    let total = count_total(c) as f64;
                    crate::distribution::classify(|q| query_with_total(core, c, total, q))
                })
                .collect(),
            CountStore::U32(counts) => self
                .cores
                .par_iter()
                .zip(counts.par_iter())
                .with_min_len(64)
                .map(|(core, c)| {
                    if c[0] == 0 {
                        return crate::Distribution::Unknown;
                    }
                    let total = count_total(c) as f64;
                    crate::distribution::classify(|q| query_with_total(core, c, total, q))
                })
                .collect(),
        })
    }

    fn without_zeros(&mut self) -> Result<Self> {
        Ok(RankKnotStorage::without_zeros(self))
    }

    fn to_bytes(&mut self) -> Result<Vec<u8>>
    where
        T: serde::Serialize,
    {
        RankKnotStorage::to_bytes(self)
    }

    fn from_bytes(bytes: &[u8]) -> Result<Self>
    where
        T: serde::de::DeserializeOwned,
    {
        RankKnotStorage::from_bytes(bytes)
    }

    fn from_payload(payload: &[u8]) -> Result<Self>
    where
        T: serde::de::DeserializeOwned,
    {
        RankKnotStorage::from_payload(payload)
    }

    #[cfg(feature = "visualize")]
    fn visualize(&mut self) -> Result<()> {
        crate::server::serve(self)
    }

    #[cfg(feature = "visualize")]
    fn visualize_until(&mut self, stop: &std::sync::atomic::AtomicBool) -> Result<()> {
        crate::server::serve_until(self, stop)
    }
}

fn ingest_sorted_incoming_u16(
    pos: usize,
    core: &mut RankKnotCore,
    counts: &mut [u16; RANK_KNOT_K],
    incoming: &[f32],
    entries: &mut Vec<Entry>,
    boundaries: &mut [usize; RANK_KNOT_K - 1],
    promotions: &Mutex<Vec<PromotionRecord>>,
) {
    let minimum = incoming[0];
    let maximum = incoming[incoming.len() - 1];
    let old_count = count_total(counts);
    let (total, max_pure) = merge_old_and_incoming(core, counts, old_count, old_count, incoming, entries);
    if old_count == 0 {
        core.min = minimum;
        core.max = maximum;
    } else {
        update_min(&mut core.min, minimum);
        update_max(&mut core.max, maximum);
    }
    if let Some((u32_counts, halved)) =
        compress_and_store_u16(entries, total, max_pure, core, counts, boundaries)
    {
        let overflow = halved.then_some(total);
        promotions.lock().unwrap().push(PromotionRecord {
            pos,
            counts: u32_counts,
            overflow,
        });
    }
}

fn ingest_sorted_incoming_u32(
    core: &mut RankKnotCore,
    counts: &mut [u32; RANK_KNOT_K],
    old_overflow: Option<u64>,
    incoming: &[f32],
    entries: &mut Vec<Entry>,
    boundaries: &mut [usize; RANK_KNOT_K - 1],
) -> Option<u64> {
    let minimum = incoming[0];
    let maximum = incoming[incoming.len() - 1];
    let stored_total = count_total(counts);
    let old_count = old_overflow.unwrap_or(stored_total);
    let (total, max_pure) =
        merge_old_and_incoming(core, counts, stored_total, old_count, incoming, entries);
    if old_count == 0 {
        core.min = minimum;
        core.max = maximum;
    } else {
        update_min(&mut core.min, minimum);
        update_max(&mut core.max, maximum);
    }
    let new_obs_weight = old_count.saturating_add(incoming.len() as u64);
    let halved = compress_and_store_u32(entries, total, max_pure, core, counts, boundaries);
    let final_total = count_total(counts);
    if halved || new_obs_weight > final_total {
        Some(new_obs_weight)
    } else {
        None
    }
}

/// Order-preserving bijection from `f32` to `u32` matching `f32::total_cmp`.
/// Maps `-0.0` (`0x7fff_ffff`) strictly below `+0.0` (`0x8000_0000`).
#[inline(always)]
fn f32_to_sortable_u32(v: f32) -> u32 {
    let bits = v.to_bits();
    let mask = ((bits as i32) >> 31) as u32 | 0x8000_0000;
    bits ^ mask
}

#[inline(always)]
fn sortable_u32_to_f32(u: u32) -> f32 {
    let mask = (u >> 31).wrapping_sub(1) | 0x8000_0000;
    f32::from_bits(u ^ mask)
}

/// Sort `values` in ascending `f32::total_cmp` order.
///
/// Uses Green's 60-comparator branchless sorting network for the default 16-element batch
/// and integer-key sorting for other lengths.
fn sort_f32_total(values: &mut [f32], sortable: &mut Vec<u32>) {
    let len = values.len();
    if len <= 1 {
        return;
    }
    if len == 16 {
        let mut keys = [0_u32; 16];
        for (dst, &v) in keys.iter_mut().zip(values.iter()) {
            *dst = f32_to_sortable_u32(v);
        }
        sort_network_16(&mut keys);
        for (dst, &k) in values.iter_mut().zip(keys.iter()) {
            *dst = sortable_u32_to_f32(k);
        }
        return;
    }
    sortable.clear();
    sortable.extend(values.iter().map(|&v| f32_to_sortable_u32(v)));
    sortable.sort_unstable();
    for (dst, &k) in values.iter_mut().zip(sortable.iter()) {
        *dst = sortable_u32_to_f32(k);
    }
}

#[inline(always)]
fn cmp_swap(a: &mut [u32; 16], i: usize, j: usize) {
    let x = a[i];
    let y = a[j];
    a[i] = x.min(y);
    a[j] = x.max(y);
}

/// Green's 60-comparator branchless sorting network for 16 elements.
#[inline]
fn sort_network_16(a: &mut [u32; 16]) {
    cmp_swap(a, 0, 1);
    cmp_swap(a, 2, 3);
    cmp_swap(a, 4, 5);
    cmp_swap(a, 6, 7);
    cmp_swap(a, 8, 9);
    cmp_swap(a, 10, 11);
    cmp_swap(a, 12, 13);
    cmp_swap(a, 14, 15);

    cmp_swap(a, 0, 2);
    cmp_swap(a, 4, 6);
    cmp_swap(a, 8, 10);
    cmp_swap(a, 12, 14);
    cmp_swap(a, 1, 3);
    cmp_swap(a, 5, 7);
    cmp_swap(a, 9, 11);
    cmp_swap(a, 13, 15);

    cmp_swap(a, 0, 4);
    cmp_swap(a, 8, 12);
    cmp_swap(a, 1, 5);
    cmp_swap(a, 9, 13);
    cmp_swap(a, 2, 6);
    cmp_swap(a, 10, 14);
    cmp_swap(a, 3, 7);
    cmp_swap(a, 11, 15);

    cmp_swap(a, 0, 8);
    cmp_swap(a, 1, 9);
    cmp_swap(a, 2, 10);
    cmp_swap(a, 3, 11);
    cmp_swap(a, 4, 12);
    cmp_swap(a, 5, 13);
    cmp_swap(a, 6, 14);
    cmp_swap(a, 7, 15);

    cmp_swap(a, 5, 10);
    cmp_swap(a, 6, 9);
    cmp_swap(a, 3, 12);
    cmp_swap(a, 13, 14);
    cmp_swap(a, 7, 11);
    cmp_swap(a, 1, 2);
    cmp_swap(a, 4, 8);

    cmp_swap(a, 1, 4);
    cmp_swap(a, 7, 13);
    cmp_swap(a, 2, 8);
    cmp_swap(a, 11, 14);

    cmp_swap(a, 2, 4);
    cmp_swap(a, 5, 6);
    cmp_swap(a, 9, 10);
    cmp_swap(a, 11, 13);
    cmp_swap(a, 3, 8);
    cmp_swap(a, 7, 12);

    cmp_swap(a, 6, 8);
    cmp_swap(a, 10, 12);
    cmp_swap(a, 3, 5);
    cmp_swap(a, 7, 9);

    cmp_swap(a, 3, 4);
    cmp_swap(a, 5, 6);
    cmp_swap(a, 7, 8);
    cmp_swap(a, 9, 10);
    cmp_swap(a, 11, 12);

    cmp_swap(a, 6, 7);
    cmp_swap(a, 8, 9);
}

fn merge_old_and_incoming<C: KnotCount>(
    core: &RankKnotCore,
    counts: &[C; RANK_KNOT_K],
    stored_total: u64,
    old_count: u64,
    incoming: &[f32],
    output: &mut Vec<Entry>,
) -> (u64, u64) {
    output.clear();
    if old_count == 0 {
        let mut max_pure = 0_u64;
        for &value in incoming {
            push_coalesced(
                output,
                Entry {
                    value,
                    weight: 1,
                    pure: true,
                },
            );
            let w = output.last().unwrap().weight;
            if w > max_pure {
                max_pure = w;
            }
        }
        return (incoming.len() as u64, max_pure);
    }
    let scaled = old_count > stored_total;
    let mut old_index = 0;
    let mut new_index = 0;
    let incoming_len = incoming.len();
    let mut total = 0_u64;
    let mut max_pure = 0_u64;
    // Fast two-way merge while both streams have remaining elements.
    while old_index < RANK_KNOT_K && !counts[old_index].is_zero() && new_index < incoming_len {
        let old_val = core.values[old_index];
        let new_val = incoming[new_index];
        let entry = if old_val <= new_val {
            let count = counts[old_index].to_u64();
            let weight = if scaled {
                population_weight(count as u32, old_count, stored_total)
            } else {
                count
            };
            let pure = core.pure_mask & (1_u32 << old_index) != 0;
            old_index += 1;
            Entry {
                value: old_val,
                weight,
                pure,
            }
        } else {
            new_index += 1;
            Entry {
                value: new_val,
                weight: 1,
                pure: true,
            }
        };
        total = total.saturating_add(entry.weight);
        push_coalesced(output, entry);
        let last = output.last().unwrap();
        if last.pure && last.weight > max_pure {
            max_pure = last.weight;
        }
    }
    while old_index < RANK_KNOT_K && !counts[old_index].is_zero() {
        let count = counts[old_index].to_u64();
        let weight = if scaled {
            population_weight(count as u32, old_count, stored_total)
        } else {
            count
        };
        let entry = Entry {
            value: core.values[old_index],
            weight,
            pure: core.pure_mask & (1_u32 << old_index) != 0,
        };
        old_index += 1;
        total = total.saturating_add(entry.weight);
        push_coalesced(output, entry);
        let last = output.last().unwrap();
        if last.pure && last.weight > max_pure {
            max_pure = last.weight;
        }
    }
    while new_index < incoming_len {
        let entry = Entry {
            value: incoming[new_index],
            weight: 1,
            pure: true,
        };
        new_index += 1;
        total = total.saturating_add(1);
        push_coalesced(output, entry);
        let last = output.last().unwrap();
        if last.pure && last.weight > max_pure {
            max_pure = last.weight;
        }
    }
    (total, max_pure)
}

fn push_coalesced(entries: &mut Vec<Entry>, entry: Entry) {
    if let Some(last) = entries.last_mut()
        && last.value == entry.value
    {
        last.weight = last.weight.saturating_add(entry.weight);
        last.pure &= entry.pure;
    } else {
        entries.push(entry);
    }
}

/// Union `parts` into one summary.
///
/// `entries` and `boundaries` are caller-owned scratch reused by every node in the tree.
/// Each part contributes its knots at population weight, so a partial that was halved to
/// fit `u32` is scaled back up by its observation count before the next compression.
fn compress_support(
    parts: &[MergedSummary],
    entries: &mut Vec<Entry>,
    boundaries: &mut [usize; RANK_KNOT_K - 1],
) -> MergedSummary {
    entries.clear();
    let mut min = f32::INFINITY;
    let mut max = f32::NEG_INFINITY;
    let mut weight = 0_u64;
    for part in parts {
        update_min(&mut min, part.core.min);
        update_max(&mut max, part.core.max);
        weight = weight.saturating_add(part.weight);
        let total = count_total(&part.counts);
        for index in 0..RANK_KNOT_K {
            let count = part.counts[index];
            if count == 0 {
                break;
            }
            entries.push(Entry {
                value: part.core.values[index],
                weight: population_weight(count, part.weight, total),
                pure: part.core.pure_mask & (1_u32 << index) != 0,
            });
        }
    }

    let mut summary = MergedSummary {
        core: RankKnotCore {
            min,
            max,
            ..RankKnotCore::default()
        },
        counts: [0; RANK_KNOT_K],
        weight,
    };
    if entries.is_empty() {
        return summary;
    }

    // Sort once, then coalesce equal values in place. `dedup_by` hands out the kept
    // predecessor by mutable reference, so the union needs no second buffer.
    entries.sort_unstable_by(|left, right| left.value.total_cmp(&right.value));
    entries.dedup_by(|entry, kept| {
        if kept.value == entry.value {
            kept.weight = kept.weight.saturating_add(entry.weight);
            kept.pure &= entry.pure;
            true
        } else {
            false
        }
    });
    let mut total = 0_u64;
    let mut max_pure = 0_u64;
    for entry in entries.iter() {
        total = total.saturating_add(entry.weight);
        if entry.pure && entry.weight > max_pure {
            max_pure = entry.weight;
        }
    }
    compress_and_store_u32(
        entries,
        total,
        max_pure,
        &mut summary.core,
        &mut summary.counts,
        boundaries,
    );
    summary
}

/// Compress `entries` directly into `u16` counts when every knot fits in `u16::MAX`.
///
/// Returns `None` on success, or `Some((u32_counts, halved))` when any knot count exceeds
/// `u16::MAX` and the storage must promote to `CountStore::U32`.
fn compress_and_store_u16(
    entries: &[Entry],
    total: u64,
    max_pure: u64,
    core: &mut RankKnotCore,
    counts: &mut [u16; RANK_KNOT_K],
    boundaries: &mut [usize; RANK_KNOT_K - 1],
) -> Option<([u32; RANK_KNOT_K], bool)> {
    let boundary_count = make_boundaries(entries, total, max_pure, boundaries);
    core.pure_mask = 0;
    if total == 0 {
        core.values = [0.0; RANK_KNOT_K];
        *counts = [0; RANK_KNOT_K];
        return None;
    }

    let mut start = 0;
    let mut pending: Option<Entry> = None;
    let mut output_index = 0;

    if total <= u64::from(u16::MAX) {
        // Fast path: total mass fits in `u16`, so no knot count can overflow `u16::MAX`.
        for end in boundaries[..boundary_count]
            .iter()
            .copied()
            .chain(std::iter::once(entries.len()))
        {
            let representative = build_representative(entries, start, end);
            if let Some(previous) = pending.as_mut()
                && previous.value == representative.value
            {
                previous.weight = previous.weight.saturating_add(representative.weight);
                previous.pure &= representative.pure;
            } else if let Some(previous) = pending.replace(representative) {
                store_representative_u16(core, counts, previous, &mut output_index);
            }
            start = end;
        }
        if let Some(previous) = pending {
            store_representative_u16(core, counts, previous, &mut output_index);
        }
        core.values[output_index..].fill(0.0);
        counts[output_index..].fill(0);
        return None;
    }

    // Total exceeds `u16::MAX`, but individual knot counts may still all fit in `u16::MAX`
    // (e.g. a continuous distribution up to ~1.3M samples). Collect into `u64` and stay in
    // `u16` unless a knot actually exceeds `u16::MAX`.
    let mut wide = [0_u64; RANK_KNOT_K];
    for end in boundaries[..boundary_count]
        .iter()
        .copied()
        .chain(std::iter::once(entries.len()))
    {
        let representative = build_representative(entries, start, end);
        if let Some(previous) = pending.as_mut()
            && previous.value == representative.value
        {
            previous.weight = previous.weight.saturating_add(representative.weight);
            previous.pure &= representative.pure;
        } else if let Some(previous) = pending.replace(representative) {
            store_representative_u64(core, &mut wide, previous, &mut output_index);
        }
        start = end;
    }
    if let Some(previous) = pending {
        store_representative_u64(core, &mut wide, previous, &mut output_index);
    }
    core.values[output_index..].fill(0.0);

    let largest = wide[..output_index].iter().copied().max().unwrap_or(0);
    if largest <= u64::from(u16::MAX) {
        for (slot, &count) in counts[..output_index]
            .iter_mut()
            .zip(&wide[..output_index])
        {
            *slot = count as u16;
        }
        counts[output_index..].fill(0);
        return None;
    }

    // Promote this position to `u32` (halving if needed for > u32::MAX).
    let mut shift = 0;
    while largest.div_ceil(1_u64 << shift) > u64::from(u32::MAX) {
        shift += 1;
    }
    let mut u32_counts = [0_u32; RANK_KNOT_K];
    for (slot, &count) in u32_counts[..output_index]
        .iter_mut()
        .zip(&wide[..output_index])
    {
        *slot = count.div_ceil(1_u64 << shift) as u32;
    }
    Some((u32_counts, shift > 0))
}

/// Compress `entries` into `u32` counts, halving if any knot exceeds `u32::MAX`.
/// Returns `true` if halving occurred.
fn compress_and_store_u32(
    entries: &[Entry],
    total: u64,
    max_pure: u64,
    core: &mut RankKnotCore,
    counts: &mut [u32; RANK_KNOT_K],
    boundaries: &mut [usize; RANK_KNOT_K - 1],
) -> bool {
    let boundary_count = make_boundaries(entries, total, max_pure, boundaries);
    core.pure_mask = 0;
    if total == 0 {
        core.values = [0.0; RANK_KNOT_K];
        *counts = [0; RANK_KNOT_K];
        return false;
    }

    let mut start = 0;
    let mut pending: Option<Entry> = None;
    let mut output_index = 0;

    if total <= u64::from(u32::MAX) {
        // Common fast path: total mass fits in `u32`, so no knot count can overflow and no
        // halving pass is needed.
        for end in boundaries[..boundary_count]
            .iter()
            .copied()
            .chain(std::iter::once(entries.len()))
        {
            let representative = build_representative(entries, start, end);
            if let Some(previous) = pending.as_mut()
                && previous.value == representative.value
            {
                previous.weight = previous.weight.saturating_add(representative.weight);
                previous.pure &= representative.pure;
            } else if let Some(previous) = pending.replace(representative) {
                store_representative_u32(core, counts, previous, &mut output_index);
            }
            start = end;
        }
        if let Some(previous) = pending {
            store_representative_u32(core, counts, previous, &mut output_index);
        }
        core.values[output_index..].fill(0.0);
        counts[output_index..].fill(0);
        return false;
    }

    let mut wide = [0_u64; RANK_KNOT_K];
    for end in boundaries[..boundary_count]
        .iter()
        .copied()
        .chain(std::iter::once(entries.len()))
    {
        let representative = build_representative(entries, start, end);
        if let Some(previous) = pending.as_mut()
            && previous.value == representative.value
        {
            previous.weight = previous.weight.saturating_add(representative.weight);
            previous.pure &= representative.pure;
        } else if let Some(previous) = pending.replace(representative) {
            store_representative_u64(core, &mut wide, previous, &mut output_index);
        }
        start = end;
    }
    if let Some(previous) = pending {
        store_representative_u64(core, &mut wide, previous, &mut output_index);
    }
    core.values[output_index..].fill(0.0);

    // Halve every count, rounding up so no active knot reaches zero, until the largest fits.
    let largest = wide[..output_index].iter().copied().max().unwrap_or(0);
    let mut shift = 0;
    while largest.div_ceil(1_u64 << shift) > u64::from(u32::MAX) {
        shift += 1;
    }
    for (slot, &count) in counts[..output_index]
        .iter_mut()
        .zip(&wide[..output_index])
    {
        *slot = count.div_ceil(1_u64 << shift) as u32;
    }
    counts[output_index..].fill(0);
    shift > 0
}

#[inline(always)]
fn build_representative(entries: &[Entry], start: usize, end: usize) -> Entry {
    if end == start + 1 {
        let entry = entries[start];
        debug_assert!(entry.value.is_finite() || entry.pure);
        return entry;
    }
    let (mass, moment) =
        entries[start..end]
            .iter()
            .fold((0_u64, 0.0_f64), |(mass, moment), entry| {
                (
                    mass.saturating_add(entry.weight),
                    moment + entry.value as f64 * entry.weight as f64,
                )
            });
    let value = if entries[start].value.is_finite() {
        (moment / mass as f64) as f32
    } else {
        entries[start].value
    };
    debug_assert!(value.is_finite());
    Entry {
        value,
        weight: mass,
        pure: false,
    }
}

#[inline]
fn store_representative_u16(
    core: &mut RankKnotCore,
    counts: &mut [u16; RANK_KNOT_K],
    representative: Entry,
    output_index: &mut usize,
) {
    debug_assert!(representative.weight != 0);
    core.values[*output_index] = representative.value;
    counts[*output_index] = representative.weight as u16;
    if representative.pure {
        core.pure_mask |= 1_u32 << *output_index;
    }
    *output_index += 1;
}

#[inline]
fn store_representative_u32(
    core: &mut RankKnotCore,
    counts: &mut [u32; RANK_KNOT_K],
    representative: Entry,
    output_index: &mut usize,
) {
    debug_assert!(representative.weight != 0);
    core.values[*output_index] = representative.value;
    counts[*output_index] = representative.weight as u32;
    if representative.pure {
        core.pure_mask |= 1_u32 << *output_index;
    }
    *output_index += 1;
}

fn store_representative_u64(
    core: &mut RankKnotCore,
    counts: &mut [u64; RANK_KNOT_K],
    representative: Entry,
    output_index: &mut usize,
) {
    debug_assert!(representative.weight != 0);
    core.values[*output_index] = representative.value;
    counts[*output_index] = representative.weight;
    if representative.pure {
        core.pure_mask |= 1_u32 << *output_index;
    }
    *output_index += 1;
}

/// Precomputed `sin²(π * cut / (2 * RANK_KNOT_K))` for `cut = 1..RANK_KNOT_K`.
#[allow(clippy::excessive_precision)]
const ARCSINE_TARGETS: [f64; RANK_KNOT_K - 1] = [
    2.40763666390155688e-03,
    9.60735979838477604e-03,
    2.15298321338955670e-02,
    3.80602337443566169e-02,
    5.90393678258224752e-02,
    8.42651938487273544e-02,
    1.13494773318631517e-01,
    1.46446609406726241e-01,
    1.82803357918177256e-01,
    2.22214883490198883e-01,
    2.64301631587001096e-01,
    3.08658283817455081e-01,
    3.54857661372768807e-01,
    4.02454838991935848e-01,
    4.50991429835219615e-01,
    4.99999999999999889e-01,
    5.49008570164780330e-01,
    5.97545161008064207e-01,
    6.45142338627231027e-01,
    6.91341716182544919e-01,
    7.35698368412998960e-01,
    7.77785116509800978e-01,
    8.17196642081822744e-01,
    8.53553390593273731e-01,
    8.86505226681368552e-01,
    9.15734806151272562e-01,
    9.40960632174177469e-01,
    9.61939766255643369e-01,
    9.78470167866104523e-01,
    9.90392640201615104e-01,
    9.97592363336098464e-01,
];

fn make_boundaries(
    entries: &[Entry],
    total: u64,
    max_pure: u64,
    boundaries: &mut [usize; RANK_KNOT_K - 1],
) -> usize {
    if entries.len() <= RANK_KNOT_K {
        for (slot, boundary) in boundaries.iter_mut().zip(1..entries.len()) {
            *slot = boundary;
        }
        return entries.len() - 1;
    }

    // Infinities are indivisible singleton groups and must never enter a mean.
    let has_neg_inf = entries
        .first()
        .is_some_and(|entry| entry.value == f32::NEG_INFINITY);
    let has_pos_inf = entries
        .last()
        .is_some_and(|entry| entry.value == f32::INFINITY);
    let lo = usize::from(has_neg_inf);
    let hi = entries.len() - usize::from(has_pos_inf);
    let budget = RANK_KNOT_K - lo - usize::from(has_pos_inf);

    let mut finite_total = total;
    if has_neg_inf {
        finite_total = finite_total.saturating_sub(entries[0].weight);
    }
    if has_pos_inf {
        finite_total = finite_total.saturating_sub(entries[entries.len() - 1].weight);
    }

    // Fast-reject heavy-atom scan in O(1) using `max_pure`. On continuous distributions
    // `max_pure <= finite_total / budget`, so we skip the scan completely.
    let threshold = finite_total / budget as u64;
    if finite_total > 0 && max_pure > threshold {
        let mut candidates = [0_usize; RANK_KNOT_K];
        let mut cand_len = 0;
        for (idx, entry) in entries.iter().enumerate().take(hi).skip(lo) {
            if entry.pure && entry.weight > threshold {
                candidates[cand_len] = idx;
                cand_len += 1;
            }
        }
        if cand_len > 0 {
            return make_boundaries_with_heavy_atoms(
                entries,
                lo,
                hi,
                has_neg_inf,
                has_pos_inf,
                budget,
                &mut candidates[..cand_len],
                boundaries,
            );
        }
    }

    let mut boundary_count = 0;
    if has_neg_inf {
        boundaries[boundary_count] = 1;
        boundary_count += 1;
    }
    let target_limit = RANK_KNOT_K - 1 - usize::from(has_pos_inf);
    let mut index = 0;
    let mut before = 0_u64;
    let mut after = entries[0].weight;
    let total_f = total as f64;
    for &q in &ARCSINE_TARGETS {
        let target = q * total_f;
        while index + 1 < entries.len() && (after as f64) < target {
            before = after;
            index += 1;
            after = after.saturating_add(entries[index].weight);
        }
        let before_f = before as f64;
        let after_f = after as f64;
        let boundary = if target - before_f <= after_f - target {
            index
        } else {
            index + 1
        };
        if boundary > 0
            && boundary < entries.len()
            && (boundary_count == 0 || boundaries[boundary_count - 1] != boundary)
            && boundary_count < target_limit
        {
            boundaries[boundary_count] = boundary;
            boundary_count += 1;
        }
    }
    if has_pos_inf
        && (boundary_count == 0 || boundaries[boundary_count - 1] != entries.len() - 1)
    {
        boundaries[boundary_count] = entries.len() - 1;
        boundary_count += 1;
    }
    boundary_count
}

#[inline]
fn push_boundary(boundaries: &mut [usize; RANK_KNOT_K - 1], count: &mut usize, pos: usize) {
    if *count == 0 || boundaries[*count - 1] != pos {
        debug_assert!(*count < RANK_KNOT_K - 1);
        boundaries[*count] = pos;
        *count += 1;
    }
}

/// Allocate dedicated singleton knots to heavy pure atoms and redistribute the remaining
/// knot budget across the non-heavy segments proportionally to their mass.
#[allow(clippy::too_many_arguments)]
fn make_boundaries_with_heavy_atoms(
    entries: &[Entry],
    lo: usize,
    hi: usize,
    has_neg_inf: bool,
    has_pos_inf: bool,
    budget: usize,
    candidates: &mut [usize],
    boundaries: &mut [usize; RANK_KNOT_K - 1],
) -> usize {
    // Prioritize the heaviest pure atoms first.
    candidates.sort_unstable_by(|&a, &b| {
        entries[b]
            .weight
            .cmp(&entries[a].weight)
            .then_with(|| a.cmp(&b))
    });

    // Greedily accept heavy atoms while keeping `heavy_atoms + non_empty_segments <= budget`.
    let mut accepted = [0_usize; RANK_KNOT_K];
    let mut acc_len = 0;
    for &cand in candidates.iter() {
        let insert_at = accepted[..acc_len].partition_point(|&p| p < cand);
        let mut trial = [0_usize; RANK_KNOT_K];
        trial[..insert_at].copy_from_slice(&accepted[..insert_at]);
        trial[insert_at] = cand;
        trial[insert_at + 1..acc_len + 1].copy_from_slice(&accepted[insert_at..acc_len]);
        let trial_len = acc_len + 1;

        let mut seg_count = 0;
        let mut cursor = lo;
        for &h in &trial[..trial_len] {
            if h > cursor {
                seg_count += 1;
            }
            cursor = h + 1;
        }
        if cursor < hi {
            seg_count += 1;
        }
        if trial_len + seg_count <= budget {
            accepted[..trial_len].copy_from_slice(&trial[..trial_len]);
            acc_len = trial_len;
        }
    }

    // Collect non-heavy segments between the accepted heavy atoms.
    #[derive(Clone, Copy, Default)]
    struct Segment {
        start: usize,
        end: usize,
        mass: u64,
    }
    let mut segments = [Segment::default(); RANK_KNOT_K];
    let mut seg_len = 0;
    let mut cursor = lo;
    for &h in &accepted[..acc_len] {
        if h > cursor {
            let mass = entries[cursor..h]
                .iter()
                .fold(0_u64, |acc, e| acc.saturating_add(e.weight));
            segments[seg_len] = Segment {
                start: cursor,
                end: h,
                mass,
            };
            seg_len += 1;
        }
        cursor = h + 1;
    }
    if cursor < hi {
        let mass = entries[cursor..hi]
            .iter()
            .fold(0_u64, |acc, e| acc.saturating_add(e.weight));
        segments[seg_len] = Segment {
            start: cursor,
            end: hi,
            mass,
        };
        seg_len += 1;
    }

    // Apportion `budget - acc_len` knots across the non-heavy segments (at least 1 each,
    // capped by segment length, proportional to segment mass).
    let mut alloc = [0_usize; RANK_KNOT_K];
    for slot in alloc.iter_mut().take(seg_len) {
        *slot = 1;
    }
    let mut extra = (budget - acc_len).saturating_sub(seg_len);
    while extra > 0 {
        let mut uncapped_mass = 0_u128;
        for s in 0..seg_len {
            if alloc[s] < segments[s].end - segments[s].start {
                uncapped_mass += u128::from(segments[s].mass);
            }
        }
        if uncapped_mass == 0 {
            break;
        }
        let mut remainders = [0_u128; RANK_KNOT_K];
        let mut assigned = 0_usize;
        for s in 0..seg_len {
            let cap = (segments[s].end - segments[s].start) - alloc[s];
            if cap == 0 {
                continue;
            }
            let num = (extra as u128) * u128::from(segments[s].mass);
            let share = (num / uncapped_mass) as usize;
            let give = share.min(cap);
            alloc[s] += give;
            assigned += give;
            if alloc[s] < segments[s].end - segments[s].start {
                remainders[s] = num % uncapped_mass;
            }
        }
        extra -= assigned;
        if extra > 0 {
            let mut order = [0_usize; RANK_KNOT_K];
            let mut order_len = 0;
            for s in 0..seg_len {
                if alloc[s] < segments[s].end - segments[s].start {
                    order[order_len] = s;
                    order_len += 1;
                }
            }
            if order_len == 0 {
                break;
            }
            order[..order_len].sort_unstable_by(|&a, &b| {
                remainders[b]
                    .cmp(&remainders[a])
                    .then_with(|| segments[b].mass.cmp(&segments[a].mass))
                    .then_with(|| a.cmp(&b))
            });
            let mut gave_any = false;
            for &s in &order[..order_len] {
                if extra == 0 {
                    break;
                }
                alloc[s] += 1;
                extra -= 1;
                gave_any = true;
            }
            if !gave_any {
                break;
            }
        }
    }

    // Emit boundaries in ascending order.
    let mut boundary_count = 0;
    if has_neg_inf {
        push_boundary(boundaries, &mut boundary_count, 1);
    }

    let emit_segment = |seg: Segment,
                        k: usize,
                        boundaries: &mut [usize; RANK_KNOT_K - 1],
                        boundary_count: &mut usize| {
        let len = seg.end - seg.start;
        if len <= k {
            for pos in (seg.start + 1)..seg.end {
                push_boundary(boundaries, boundary_count, pos);
            }
            return;
        }
        if k <= 1 || seg.mass == 0 {
            return;
        }
        let touches_left_tail = seg.start == lo;
        let touches_right_tail = seg.end == hi;
        let mut index = seg.start;
        let mut before = 0_u64;
        let mut after = entries[seg.start].weight;
        let k_f = k as f64;
        for cut in 1..k {
            let s = cut as f64 / k_f;
            let q = match (touches_left_tail, touches_right_tail) {
                (true, true) => (std::f64::consts::FRAC_PI_2 * s).sin().powi(2),
                (true, false) => 1.0 - (std::f64::consts::FRAC_PI_2 * s).cos(),
                (false, true) => (std::f64::consts::FRAC_PI_2 * s).sin(),
                (false, false) => s,
            };
            let target = q * seg.mass as f64;
            while index + 1 < seg.end && (after as f64) < target {
                before = after;
                index += 1;
                after = after.saturating_add(entries[index].weight);
            }
            let boundary = if target - before as f64 <= after as f64 - target {
                index
            } else {
                index + 1
            };
            if boundary > seg.start && boundary < seg.end {
                push_boundary(boundaries, boundary_count, boundary);
            }
        }
    };

    let mut seg_idx = 0;
    let mut pos_cursor = lo;
    for &h in &accepted[..acc_len] {
        if h > pos_cursor {
            if pos_cursor > lo {
                push_boundary(boundaries, &mut boundary_count, pos_cursor);
            }
            emit_segment(
                segments[seg_idx],
                alloc[seg_idx],
                boundaries,
                &mut boundary_count,
            );
            seg_idx += 1;
        }
        if h > lo {
            push_boundary(boundaries, &mut boundary_count, h);
        }
        pos_cursor = h + 1;
    }
    if pos_cursor < hi {
        if pos_cursor > lo {
            push_boundary(boundaries, &mut boundary_count, pos_cursor);
        }
        emit_segment(
            segments[seg_idx],
            alloc[seg_idx],
            boundaries,
            &mut boundary_count,
        );
    }
    if has_pos_inf {
        push_boundary(boundaries, &mut boundary_count, entries.len() - 1);
    }
    boundary_count
}

fn query<C: KnotCount>(core: &RankKnotCore, counts: &[C; RANK_KNOT_K], q: f32) -> f32 {
    if counts[0].is_zero() {
        return 0.0;
    }
    let total = count_total(counts) as f64;
    query_with_total(core, counts, total, q)
}

fn query_many<C: KnotCount>(
    core: &RankKnotCore,
    counts: &[C; RANK_KNOT_K],
    qs: &[f32],
    out: &mut [f32],
) {
    if counts[0].is_zero() {
        out.fill(0.0);
        return;
    }
    let total = count_total(counts) as f64;
    for (dst, &q) in out.iter_mut().zip(qs.iter()) {
        *dst = query_with_total(core, counts, total, q);
    }
}

#[inline]
fn query_with_total<C: KnotCount>(
    core: &RankKnotCore,
    counts: &[C; RANK_KNOT_K],
    total: f64,
    q: f32,
) -> f32 {
    if q.is_nan() {
        return f32::NAN;
    }
    if q <= 0.0 {
        return core.min;
    }
    if q >= 1.0 {
        return core.max;
    }
    let target = q as f64 * total;
    let mut previous_rank = 0.0_f64;
    let mut previous_value = core.min;
    let mut cumulative = 0_u64;
    for (index, &raw_count) in counts.iter().enumerate() {
        let count = raw_count.to_u64();
        if count == 0 {
            break;
        }
        let left = cumulative as f64;
        cumulative += count;
        let right = cumulative as f64;
        let value = core.values[index];
        if core.pure_mask & (1_u32 << index) != 0 {
            if target >= left && target <= right {
                return value;
            }
            if target <= left {
                return interpolate(previous_rank, previous_value, left, value, target);
            }
            previous_rank = right;
            previous_value = value;
        } else {
            let rank = (left + right) * 0.5;
            if target <= rank {
                return interpolate(previous_rank, previous_value, rank, value, target);
            }
            previous_rank = rank;
            previous_value = value;
        }
    }
    interpolate(previous_rank, previous_value, total, core.max, target)
}

fn interpolate(left_q: f64, left: f32, right_q: f64, right: f32, q: f64) -> f32 {
    if left == right || right_q <= left_q {
        return left;
    }
    if !left.is_finite() {
        return left;
    }
    if !right.is_finite() {
        return right;
    }
    let fraction = ((q - left_q) / (right_q - left_q)).clamp(0.0, 1.0);
    (left as f64 + (right as f64 - left as f64) * fraction) as f32
}

#[inline]
fn update_min<T: PartialOrd + Copy>(current: &mut T, candidate: T) {
    if candidate < *current {
        *current = candidate;
    }
}

#[inline]
fn update_max<T: PartialOrd + Copy>(current: &mut T, candidate: T) {
    if candidate > *current {
        *current = candidate;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blocked_mode_never_allocates_or_uses_tensor_row_buffer() {
        let layout =
            BlockLayout::new(&[4, 1024], crate::BlockConfig::blocks_per_axis(4, 1)).unwrap();
        let mut storage = RankKnotStorage::<f32>::with_layout(
            layout,
            RankKnotConfig {
                buffer_capacity: 256,
            },
        );
        assert!(storage.row_buffer.is_empty());
        storage.update(&vec![1.0; 4096]).unwrap();
        assert!(storage.row_buffer.is_empty());
        assert_eq!(storage.n_buffered, 0);
    }

    #[test]
    fn small_blocks_buffer_enough_rows_to_fill_capacity() {
        let layout = BlockLayout::new(&[2, 8], crate::BlockConfig::block_size(4, 1)).unwrap();
        let mut storage =
            RankKnotStorage::<f32>::with_layout(layout, RankKnotConfig { buffer_capacity: 8 });
        assert_eq!(storage.buffer_rows, 2);
        // Row buffer is lazily allocated on the first buffered update.
        assert!(storage.row_buffer.is_empty());
        storage.update(&[1.0; 16]).unwrap();
        assert_eq!(storage.row_buffer.len(), 32);
        assert_eq!(storage.n_buffered, 1);
        assert_eq!(
            (0..4).map(|i| storage.observation_weight(i)).collect::<Vec<_>>(),
            vec![0; 4]
        );
        storage.update(&[2.0; 16]).unwrap();
        assert_eq!(storage.n_buffered, 0);
        assert_eq!(
            (0..4).map(|i| storage.observation_weight(i)).collect::<Vec<_>>(),
            vec![8; 4]
        );
    }

    #[test]
    fn zero_capacity_disables_buffer_for_blocks() {
        let layout = BlockLayout::new(&[2, 8], crate::BlockConfig::block_size(4, 1)).unwrap();
        let mut storage =
            RankKnotStorage::<f32>::with_layout(layout, RankKnotConfig { buffer_capacity: 0 });
        assert!(storage.row_buffer.is_empty());
        storage.update(&[1.0; 16]).unwrap();
        assert_eq!(
            (0..4).map(|i| storage.observation_weight(i)).collect::<Vec<_>>(),
            vec![4; 4]
        );
    }

    #[test]
    fn zero_capacity_updates_immediately_without_buffering() {
        let mut direct =
            RankKnotStorage::<f32>::with_config(&[2], RankKnotConfig { buffer_capacity: 0 });
        let mut single =
            RankKnotStorage::<f32>::with_config(&[2], RankKnotConfig { buffer_capacity: 1 });
        for i in 0..100 {
            let sample = [i as f32, -(i as f32)];
            direct.update(&sample).unwrap();
            single.update(&sample).unwrap();
            assert_eq!(direct.sample_count, i as u64 + 1);
            assert_eq!(direct.n_buffered, 0);
            assert!(direct.row_buffer.is_empty());
            for q in [0.0, 0.25, 0.5, 0.75, 1.0] {
                assert_eq!(direct.quantile(q), single.quantile(q));
            }
        }
        assert!(direct.update(&[1.0]).is_err());
        assert_eq!(direct.sample_count, 100);
        direct.flush();
        assert_eq!(direct.sample_count, 100);
    }

    /// Build a valid snapshot payload, let `tamper` corrupt it, and assert the loader
    /// refuses it. Snapshots are untrusted input, so every guard needs direct coverage.
    fn assert_rejected(tamper: impl FnOnce(&mut RankKnotSnapshot), expected_fragment: &str) {
        let mut storage = RankKnotStorage::with_config(&[2], RankKnotConfig::default());
        for index in 0..1_000 {
            storage.update(&[index as f32, -(index as f32)]).unwrap();
        }
        let bytes = storage.to_bytes().expect("serialization failed");
        let payload = zstd::decode_all(bytes.as_slice()).expect("decode failed");
        let mut snapshot: RankKnotSnapshot =
            bincode2::deserialize(&payload).expect("valid snapshot must parse");

        tamper(&mut snapshot);

        let tampered = bincode2::serialize(&snapshot).expect("reserialization failed");
        let Err(error) = RankKnotStorage::<f32>::from_payload(&tampered) else {
            panic!("tampered snapshot must be rejected");
        };
        assert!(error.is_invalid_snapshot(), "unexpected error: {error}");
        assert!(
            error.to_string().contains(expected_fragment),
            "error {error:?} does not mention {expected_fragment:?}"
        );
    }

    #[test]
    fn snapshot_guards_reject_corrupt_state() {
        assert_rejected(
            |snapshot| snapshot.kernel_tag ^= 0xff,
            "not a RankKnot snapshot",
        );
        assert_rejected(
            |snapshot| snapshot.format_version += 1,
            "unsupported RankKnot snapshot version",
        );
        assert_rejected(|snapshot| snapshot.knot_count = 64, "encoding mismatch");
        assert_rejected(|snapshot| snapshot.dtype_tag = 1, "dtype mismatch");
        assert_rejected(
            |snapshot| snapshot.cores.pop().map(|_| ()).unwrap(),
            "do not match the stored shape",
        );
        assert_rejected(
            |snapshot| match &mut snapshot.counts {
                CountStore::U16(v) => {
                    v.pop();
                }
                CountStore::U32(v) => {
                    v.pop();
                }
            },
            "do not match the stored shape",
        );
        // Overflow weight below the knot count sum or out of bounds must be rejected.
        assert_rejected(
            |snapshot| snapshot.overflow_weights.push((0, 0)),
            "inconsistent with observation weight",
        );
        assert_rejected(
            |snapshot| snapshot.overflow_weights.push((99, 1_000_000)),
            "out of bounds",
        );
        // Out-of-order or NaN knots would break the monotone decode.
        assert_rejected(
            |snapshot| {
                let active = (0..RANK_KNOT_K)
                    .filter(|&index| snapshot.counts.get_u32(0)[index] != 0)
                    .collect::<Vec<_>>();
                snapshot.cores[0]
                    .values
                    .swap(active[0], active[active.len() - 1]);
            },
            "not in ascending order",
        );
        assert_rejected(
            |snapshot| {
                let index = (0..RANK_KNOT_K)
                    .find(|&index| snapshot.counts.get_u32(0)[index] != 0)
                    .unwrap();
                snapshot.cores[0].values[index] = f32::NAN;
            },
            "NaN",
        );
        // NaN extrema, non-contiguous knots, unbound extrema, and stray purity bits.
        assert_rejected(
            |snapshot| snapshot.cores[0].min = f32::NAN,
            "extrema contain NaN",
        );
        assert_rejected(
            |snapshot| snapshot.cores[0].max = f32::NAN,
            "extrema contain NaN",
        );
        assert_rejected(
            |snapshot| {
                match &mut snapshot.counts {
                    CountStore::U16(v) => v[0][0] = 0,
                    CountStore::U32(v) => v[0][0] = 0,
                }
                snapshot.cores[0].pure_mask &= !1_u32;
            },
            "not contiguous",
        );
        assert_rejected(
            |snapshot| snapshot.cores[0].min = snapshot.cores[0].values[0] + 1.0,
            "do not bound active knots",
        );
        assert_rejected(
            |snapshot| snapshot.cores[0].max = snapshot.cores[0].values[0] - 1.0,
            "do not bound active knots",
        );
        assert_rejected(
            |snapshot| {
                snapshot.cores[0].values[0] = f32::NEG_INFINITY;
                snapshot.cores[0].min = f32::NEG_INFINITY;
                snapshot.cores[0].pure_mask &= !1_u32;
            },
            "must be marked pure",
        );
    }

    #[test]
    fn arcsine_targets_match_formula() {
        for (index, &actual) in ARCSINE_TARGETS.iter().enumerate() {
            let cut = index + 1;
            let expected = (std::f64::consts::PI * cut as f64 / (2.0 * RANK_KNOT_K as f64))
                .sin()
                .powi(2);
            assert!(
                (actual - expected).abs() < 1e-15,
                "cut {cut}: {actual} vs {expected}"
            );
        }
    }

    #[test]
    fn heavy_atom_reallocates_remaining_knots_to_sparse_tail() {
        let mut storage = RankKnotStorage::<f32>::with_config(&[1], RankKnotConfig::default());
        for i in 0..10_000 {
            let v = if i % 20 == 0 {
                (i / 20) as f32 + 1.0
            } else {
                0.0
            };
            storage.update(&[v]).unwrap();
        }
        storage.flush();
        let core = &storage.cores[0];
        let counts = storage.counts.get_u32(0);
        let active_knots = counts.iter().filter(|&&c| c != 0).count();
        assert!(
            active_knots >= 24,
            "expected heavy-atom reallocation to use most of the 32-knot budget, got {active_knots}"
        );
        assert_eq!(core.values[0], 0.0);
        assert_ne!(core.pure_mask & 1, 0);
    }

    #[test]
    fn outer_mixed_knot_interpolates_toward_exact_extrema() {
        let mut storage = RankKnotStorage::<f32>::with_config(&[1], RankKnotConfig::default());
        for i in 1..=2_000 {
            storage.update(&[i as f32]).unwrap();
        }
        storage.flush();
        let core = &storage.cores[0];
        let counts = storage.counts.get_u32(0);
        // The first knot is mixed and its mean is above core.min (1.0).
        assert_eq!(core.pure_mask & 1, 0);
        let q_tiny = query(core, &counts, 1e-5);
        assert!(
            q_tiny >= core.min && q_tiny < core.values[0],
            "expected tiny quantile {q_tiny} to interpolate between min {} and first knot {}",
            core.min,
            core.values[0]
        );
        let q_near_one = query(core, &counts, 1.0 - 1e-5);
        let last = counts.iter().rposition(|&c| c != 0).unwrap();
        assert!(
            q_near_one > core.values[last] && q_near_one <= core.max,
            "expected near-1 quantile {q_near_one} to interpolate between last knot {} and max {}",
            core.values[last],
            core.max
        );
    }

    #[test]
    fn u16_counts_promote_losslessly_to_u32_when_exceeding_u16_max() {
        let mut storage = RankKnotStorage::<f32>::with_config(&[2], RankKnotConfig::default());
        assert!(matches!(storage.counts, CountStore::U16(_)));
        // 70,000 samples of a constant on pos 0 exceeds u16::MAX (65,535) and forces promotion.
        for i in 0..70_000 {
            storage.update(&[5.0, (i % 100) as f32]).unwrap();
        }
        storage.flush();
        assert!(matches!(storage.counts, CountStore::U32(_)));
        assert!(storage.overflow_weights.is_empty());
        assert_eq!(storage.observation_weight(0), 70_000);
        assert_eq!(storage.observation_weight(1), 70_000);
        assert_eq!(storage.quantile(0.5)[0], 5.0);
        let bytes = storage.to_bytes().unwrap();
        let restored = RankKnotStorage::<f32>::from_bytes(&bytes).unwrap();
        assert!(restored.row_buffer.is_empty());
        assert_eq!(restored.observation_weight(0), 70_000);
    }

    #[test]
    fn merged_state_keeps_the_encoding_invariants() {
        let mut storage = RankKnotStorage::with_config(&[4], RankKnotConfig::default());
        for index in 0..5_000 {
            let value = (index % 331) as f32;
            storage
                .update(&[value, -value, 3.0, f32::INFINITY])
                .unwrap();
        }
        let merged = storage.merge_all().unwrap();
        assert!(merged.row_buffer.is_empty());
        let core = &merged.cores[0];
        let counts = merged.counts.get_u32(0);
        assert_eq!(merged.sample_count(), 20_000);
        assert_eq!(count_total(&counts), 20_000);
        assert_eq!(merged.observation_weight(0), 20_000);
        let active = (0..RANK_KNOT_K)
            .filter(|&index| counts[index] != 0)
            .collect::<Vec<_>>();
        assert!(active.windows(2).all(|pair| {
            core.values[pair[0]]
                .total_cmp(&core.values[pair[1]])
                .is_le()
        }));
        for &index in &active {
            if !core.values[index].is_finite() {
                assert_ne!(core.pure_mask & (1_u32 << index), 0);
            }
        }
        assert_eq!(core.min, -330.0);
        assert_eq!(core.max, f32::INFINITY);
    }

    #[test]
    fn reshape_keeps_pending_rows_until_a_later_flush() {
        let mut storage =
            RankKnotStorage::<f32>::with_config(&[2, 3], RankKnotConfig { buffer_capacity: 8 });
        let sample = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        storage.update(&sample).unwrap();
        assert_eq!(storage.n_buffered, 1);
        assert!((0..6).all(|i| storage.observation_weight(i) == 0));
        let pending = storage.row_buffer.clone();

        StorageOperations::reshape(&mut storage, &[3, 2]).unwrap();
        assert_eq!(storage.layout.input_shape(), &[3, 2]);
        assert_eq!(storage.n_buffered, 1);
        assert_eq!(storage.row_buffer, pending);
        assert!((0..6).all(|i| storage.observation_weight(i) == 0));

        let mut blocked = RankKnotStorage::<f32>::with_layout(
            BlockLayout::new(&[2, 8], crate::BlockConfig::block_size(4, -1)).unwrap(),
            RankKnotConfig { buffer_capacity: 8 },
        );
        let pooled: Vec<f32> = (0..16).map(|value| value as f32).collect();
        blocked.update(&pooled).unwrap();
        assert_eq!(blocked.n_buffered, 1);
        let pooled_pending = blocked.row_buffer.clone();
        let weights: Vec<u64> = (0..4).map(|i| blocked.observation_weight(i)).collect();
        StorageOperations::reshape(&mut blocked, &[4, 4]).unwrap();
        assert_eq!(blocked.layout.input_shape(), &[4, 4]);
        assert_eq!(blocked.layout.shape(), &[4, 1]);
        assert_eq!(blocked.n_buffered, 1);
        assert_eq!(blocked.row_buffer, pooled_pending);
        assert_eq!(
            (0..4).map(|i| blocked.observation_weight(i)).collect::<Vec<_>>(),
            weights
        );

        let error = StorageOperations::reshape(&mut blocked, &[8, 2]).unwrap_err();
        assert!(error.is_incompatible_layout());
        assert_eq!(blocked.layout.input_shape(), &[4, 4]);
        assert_eq!(blocked.n_buffered, 1);
        assert_eq!(blocked.row_buffer, pooled_pending);
        assert_eq!(
            (0..4).map(|i| blocked.observation_weight(i)).collect::<Vec<_>>(),
            weights
        );
    }

    #[test]
    fn apply_layout_permutes_summaries_without_moving_pending_rows() {
        let mut storage =
            RankKnotStorage::<f32>::with_config(&[4], RankKnotConfig { buffer_capacity: 4 });
        storage.update(&[1.0, 2.0, 3.0, 4.0]).unwrap();
        let pending = storage.row_buffer.clone();
        let buffered = storage.n_buffered;
        for block in 0..4 {
            if let CountStore::U16(ref mut counts) = storage.counts {
                counts[block][0] = block as u16 + 1;
            }
            storage.cores[block].min = block as f32;
            storage.cores[block].max = block as f32 + 10.0;
        }
        // Current one-axis layouts keep identity order. This installs a swapped order directly
        // so a future retarget that does permute still leaves the flat row buffer alone.
        storage.apply_layout(crate::block::LayoutChange {
            layout: BlockLayout::default_for(&[2, 2]),
            new_to_old: Some(vec![3, 1, 2, 0]),
            element_order: None,
        });
        assert_eq!(storage.n_buffered, buffered);
        assert_eq!(storage.row_buffer, pending);
        assert_eq!(
            (0..4).map(|i| storage.observation_weight(i)).collect::<Vec<_>>(),
            vec![4, 2, 3, 1]
        );
        assert_eq!(
            storage
                .cores
                .iter()
                .map(|core| core.min)
                .collect::<Vec<_>>(),
            vec![3.0, 1.0, 2.0, 0.0]
        );
        assert_eq!(
            storage
                .cores
                .iter()
                .map(|core| core.max)
                .collect::<Vec<_>>(),
            vec![13.0, 11.0, 12.0, 10.0]
        );
        assert_eq!(storage.layout.input_shape(), &[2, 2]);
    }

    #[test]
    fn overflowing_counts_are_halved_without_dropping_knots() {
        let mut storage =
            RankKnotStorage::<f32>::with_config(&[1], RankKnotConfig { buffer_capacity: 0 });
        storage.counts.promote_to_u32();
        let core = &mut storage.cores[0];
        core.values[0] = 1.0;
        core.values[1] = 2.0;
        core.pure_mask = 0b11;
        core.min = 1.0;
        core.max = 2.0;
        if let CountStore::U32(ref mut counts) = storage.counts {
            counts[0][0] = u32::MAX;
            counts[0][1] = 1;
        }
        storage.update(&[1.0]).unwrap();

        let counts = storage.counts.get_u32(0);
        assert_eq!(counts[0], (u32::MAX / 2) + 1);
        assert_eq!(counts[1], 1);
        assert_eq!(storage.observation_weight(0), u64::from(u32::MAX) + 2);
        assert!(count_total(&counts) <= storage.observation_weight(0));

        // The halved state is rescaled on the next merge, so new data is not overweighted.
        storage.update(&[2.0]).unwrap();
        let counts = storage.counts.get_u32(0);
        assert_eq!(counts[0], u32::MAX);
        assert_eq!(counts[1], 2);
        assert!(count_total(&counts) <= storage.observation_weight(0));
        let bytes = storage.to_bytes().unwrap();
        RankKnotStorage::<f32>::from_bytes(&bytes).unwrap();
    }

    #[test]
    fn encoded_state_invariants_hold() {
        let mut storage = RankKnotStorage::with_config(
            &[1],
            RankKnotConfig {
                buffer_capacity: 17,
            },
        );
        for index in 0..2_003 {
            let value = match index {
                0 => f32::NEG_INFINITY,
                1 => f32::INFINITY,
                _ if index % 11 == 0 => 3.0,
                _ => ((index * 7919 % 1009) as f32 - 500.0) / 7.0,
            };
            storage.update(&[value]).unwrap();
        }
        storage.flush();
        let core = &storage.cores[0];
        let counts = storage.counts.get_u32(0);
        assert_eq!(count_total(&counts), 2_003);
        assert_eq!(storage.observation_weight(0), 2_003);
        let active = (0..RANK_KNOT_K)
            .filter(|&index| counts[index] != 0)
            .collect::<Vec<_>>();
        assert!(active.windows(2).all(|pair| {
            core.values[pair[0]]
                .total_cmp(&core.values[pair[1]])
                .is_le()
        }));
        for &index in &active {
            if !core.values[index].is_finite() {
                assert_ne!(core.pure_mask & (1_u32 << index), 0);
            }
        }
    }
}
