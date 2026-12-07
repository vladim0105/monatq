use std::sync::Mutex;

use rayon::prelude::*;

use crate::{
    BlockConfig, Result, TensorValue,
    block::{BlockLayout, CoarsenMap},
    error::{check_index, check_sample_len},
};

/// One weighted support location in a [`TensorDigest`] summary.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Knot {
    /// Representative value (exact for pure knots, weighted mean for mixed knots).
    pub value: f32,
    /// Stored observation count for this knot.
    pub count: u32,
    /// `true` when this knot represents one exact repeated value rather than a merged group.
    pub pure: bool,
}

/// Configuration for [`TensorDigest`].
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

/// On-disk form of [`TensorDigest`].
///
/// The encoding constants travel with the data. `RANK_KNOT_K` is an unstable internal, so a
/// snapshot written by a future build with a different knot count must be rejected rather
/// than decoded into a state of the wrong width.
///
/// The generic state, layout, and overflow fields let serialization borrow storage directly
/// while deserialization owns the decoded values.
#[derive(serde::Serialize, serde::Deserialize)]
struct RankKnotSnapshot<S = Vec<RankKnotState>, L = BlockLayout, O = Vec<(usize, u64)>> {
    kernel_tag: u8,
    format_version: u16,
    knot_count: u32,
    dtype_tag: u8,
    sample_count: u64,
    states: S,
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

/// The complete persistent summary for one tensor position.
///
/// Every field is `f32` for every element type `T`, since quantiles and extrema are always
/// reported as `f32`.
#[repr(C)]
#[derive(Clone, Copy, serde::Serialize, serde::Deserialize)]
pub(crate) struct RankKnotState {
    values: [f32; RANK_KNOT_K],
    /// Raw observation counts per knot. They sum to the block's observation count unless the
    /// state was halved to fit `u32`, in which case they sum to less.
    counts: [u32; RANK_KNOT_K],
    pure_mask: u32,
    min: f32,
    max: f32,
}

/// Borrowed or materialized flushed summary state for read-only (`&self`) queries.
///
/// When `n_buffered == 0` (the normal post-calibration state), this borrows `&self.states`
/// directly with zero allocation and zero synchronization. When buffered rows are pending,
/// it materializes a temporary flushed view without mutating `self`.
enum FlushedStates<'a> {
    Borrowed {
        states: &'a [RankKnotState],
        overflow_weights: &'a [(usize, u64)],
        sample_count: u64,
    },
    Owned {
        states: Vec<RankKnotState>,
        overflow_weights: Vec<(usize, u64)>,
        sample_count: u64,
    },
}

impl<'a> FlushedStates<'a> {
    #[inline]
    fn states(&self) -> &[RankKnotState] {
        match self {
            Self::Borrowed { states, .. } => states,
            Self::Owned { states, .. } => states,
        }
    }

    #[inline]
    fn overflow_weights(&self) -> &[(usize, u64)] {
        match self {
            Self::Borrowed {
                overflow_weights, ..
            } => overflow_weights,
            Self::Owned {
                overflow_weights, ..
            } => overflow_weights,
        }
    }

    #[inline]
    fn sample_count(&self) -> u64 {
        match self {
            Self::Borrowed { sample_count, .. } => *sample_count,
            Self::Owned { sample_count, .. } => *sample_count,
        }
    }

    #[inline]
    fn observation_weight(&self, pos: usize) -> u64 {
        overflow_weight_for(self.overflow_weights(), pos)
            .unwrap_or_else(|| count_total(&self.states()[pos]))
    }

    fn merge_range_parallel(
        &self,
        base: usize,
        len: usize,
        index_of: &(impl Fn(usize) -> usize + Sync),
    ) -> Result<(RankKnotState, u64)> {
        let mut ranges = [(0_usize, 0_usize); MERGE_FANIN];
        let mut cursor = 0;
        for (slot, range) in ranges.iter_mut().enumerate() {
            let slots_left = MERGE_FANIN - slot;
            let take = (len - cursor).div_ceil(slots_left);
            *range = (base + cursor, take);
            cursor += take;
        }
        debug_assert_eq!(cursor, len);

        let parts: Vec<(RankKnotState, u64)> = ranges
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
    ) -> Result<(RankKnotState, u64)> {
        let states = self.states();
        let mut parts = [(RankKnotState::default(), 0_u64); MERGE_FANIN];
        if len <= MERGE_FANIN {
            for (offset, slot) in parts.iter_mut().enumerate().take(len) {
                let index = index_of(base + offset);
                check_index(index, states.len())?;
                *slot = (states[index], self.observation_weight(index));
            }
            return Ok(compress_support(&parts[..len], entries, boundaries));
        }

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

    fn merge_group_into(
        &self,
        dst: RankKnotState,
        w_dst: u64,
        len: usize,
        index_of: &impl Fn(usize) -> usize,
        entries: &mut Vec<Entry>,
        boundaries: &mut [usize; RANK_KNOT_K - 1],
    ) -> (RankKnotState, u64) {
        if w_dst == 0 {
            return self
                .merge_range(0, len, index_of, entries, boundaries)
                .expect("validated coarsen map");
        }
        if len < MERGE_FANIN {
            let states = self.states();
            let mut parts = [(RankKnotState::default(), 0_u64); MERGE_FANIN];
            parts[0] = (dst, w_dst);
            for (offset, slot) in parts[1..1 + len].iter_mut().enumerate() {
                let idx = index_of(offset);
                *slot = (states[idx], self.observation_weight(idx));
            }
            return compress_support(&parts[..1 + len], entries, boundaries);
        }
        let (other_state, other_w) = self
            .merge_range(0, len, index_of, entries, boundaries)
            .expect("validated coarsen map");
        compress_support(&[(dst, w_dst), (other_state, other_w)], entries, boundaries)
    }
}

/// Number of accepted samples, including any still-buffered samples.
#[inline]
fn extract_knots(state: &RankKnotState) -> Vec<Knot> {
    let mut knots = Vec::new();
    for (i, &count) in state.counts.iter().enumerate() {
        if count == 0 {
            break;
        }
        knots.push(Knot {
            value: state.values[i],
            count,
            pure: state.pure_mask & (1_u32 << i) != 0,
        });
    }
    knots
}

const _: () = assert!(std::mem::size_of::<RankKnotState>() == 268);

impl Default for RankKnotState {
    fn default() -> Self {
        Self {
            values: [0.0; RANK_KNOT_K],
            counts: [0; RANK_KNOT_K],
            pure_mask: 0,
            min: f32::INFINITY,
            max: f32::NEG_INFINITY,
        }
    }
}

#[inline(always)]
fn is_nonzero(value: f32) -> bool {
    value.abs() > 1e-12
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

impl Entry {
    const ZERO: Self = Self {
        value: 0.0,
        weight: 0,
        pure: false,
    };
}

const _: () = assert!(std::mem::size_of::<Entry>() * MERGE_ENTRY_BUDGET == 32 * 1024);
const _: () = assert!(MERGE_FANIN * RANK_KNOT_K == MERGE_ENTRY_BUDGET);

/// Positions per L1-resident transpose tile in elementwise `process_batch`.
const TILE_POSITIONS: usize = 64;

/// Minimum block count before `merge_range` fans out the top level across Rayon workers.
const PARALLEL_MERGE_MIN_BLOCKS: usize = 256;

/// Maximum buffered row count that uses stack-allocated L1 scratch (0 heap allocations).
const STACK_TILE_MAX_ROWS: usize = 16;

/// Stack entry buffer capacity for `rows <= STACK_TILE_MAX_ROWS` (48 entries = 768 bytes).
const STACK_ENTRY_CAP: usize = RANK_KNOT_K + STACK_TILE_MAX_ROWS;

struct RankKnotScratch {
    incoming: Vec<f32>,
    sortable: Vec<u32>,
    tile: Vec<f32>,
    entries: Vec<Entry>,
    boundaries: [usize; RANK_KNOT_K - 1],
}

impl RankKnotScratch {
    fn new(incoming_cap: usize, tile_len: usize, entry_cap: usize, sort_cap: usize) -> Self {
        Self {
            incoming: if incoming_cap <= STACK_TILE_MAX_ROWS {
                Vec::new()
            } else {
                vec![0.0; incoming_cap]
            },
            sortable: if sort_cap == 16 || sort_cap <= 1 {
                Vec::new()
            } else {
                Vec::with_capacity(sort_cap)
            },
            tile: if tile_len == 0 {
                Vec::new()
            } else {
                vec![0.0; tile_len]
            },
            entries: if entry_cap <= STACK_ENTRY_CAP {
                Vec::new()
            } else {
                vec![Entry::ZERO; entry_cap]
            },
            boundaries: [0; RANK_KNOT_K - 1],
        }
    }
}

/// Per-position RankKnot summaries for one tensor.
///
/// # Element types and precision
///
/// A tensor-wide approximate quantile digest backed by RankKnot (268 bytes of state per block).
///
/// Summary state is `f32` regardless of `T`, so an `i32` stream is summarised at `f32`
/// resolution: magnitudes above 2^24 (16,777,216) are not exactly representable and both
/// knots and extrema round to the nearest `f32`.
///
/// ```
/// use monatq::TensorDigest;
///
/// let mut digest = TensorDigest::<f32>::new(&[2, 2]);
/// digest.update(&[1.0, 2.0, 3.0, 4.0]).unwrap();
/// assert_eq!(digest.quantile(0.5), vec![1.0, 2.0, 3.0, 4.0]);
/// ```
pub struct TensorDigest<T: TensorValue> {
    layout: BlockLayout,
    config: RankKnotConfig,
    /// Allocated lazily on the first buffered `update`, so loaded snapshots, merges, and
    /// filtered digests hold zero row-buffer memory until new samples arrive.
    row_buffer: Vec<T>,
    buffer_rows: usize,
    n_buffered: usize,
    sample_count: u64,
    states: Vec<RankKnotState>,
    /// Sparse exact `u64` observation counts for blocks whose counts were halved to fit `u32`.
    /// Empty (0 heap bytes) unless a knot exceeds `u32::MAX` (~4.29B observations).
    overflow_weights: Vec<(usize, u64)>,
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
        Self::with_layout(BlockLayout::default_for(shape), config)
    }

    /// Construct a digest with one-dimensional axis-local groups, selected by size or count.
    /// The axis, the positive size or count, and the resulting layout are validated.
    pub fn with_block_config(
        shape: &[usize],
        config: RankKnotConfig,
        blocks: BlockConfig,
    ) -> Result<Self> {
        let layout = BlockLayout::new(shape, blocks)?;
        Ok(Self::with_layout(layout, config))
    }

    /// Construct a blocked digest with the default [`RankKnotConfig`].
    pub fn with_blocks(shape: &[usize], blocks: BlockConfig) -> Result<Self> {
        Self::with_block_config(shape, RankKnotConfig::default(), blocks)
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
            states: vec![RankKnotState::default(); state_count],
            overflow_weights: Vec::new(),
        }
    }

    fn observation_weight(&self, pos: usize) -> u64 {
        overflow_weight_for(&self.overflow_weights, pos)
            .unwrap_or_else(|| count_total(&self.states[pos]))
    }

    /// Merge row-major samples, borrowing either the input directly or the row buffer.
    fn process_batch(
        layout: &BlockLayout,
        states: &mut [RankKnotState],
        overflow_weights: &mut Vec<(usize, u64)>,
        sample_count: &mut u64,
        data: &[T],
        rows: usize,
    ) {
        let input_numel = layout.input_numel();
        let existing_overflows: &[(usize, u64)] = overflow_weights.as_slice();
        let new_overflows: Mutex<Vec<(usize, u64)>> = Mutex::new(Vec::new());
        if layout.each_element_is_a_block() && rows > 1 {
            // Tiled elementwise fast path: transpose `[rows, chunk_len]` into L1 scratch so
            // each row is read sequentially instead of taking `rows` strided cache misses.
            let tile_positions = states.len().min(TILE_POSITIONS);
            let heap_tile_len = if rows <= STACK_TILE_MAX_ROWS {
                0
            } else {
                tile_positions * rows
            };
            states
                .par_chunks_mut(TILE_POSITIONS)
                .enumerate()
                .for_each_init(
                    || RankKnotScratch::new(0, heap_tile_len, RANK_KNOT_K + rows, rows),
                    |scratch, (chunk_index, state_chunk)| {
                        let base = chunk_index * TILE_POSITIONS;
                        let mut stack_tile = [0.0_f32; TILE_POSITIONS * STACK_TILE_MAX_ROWS];
                        let mut stack_entries = [Entry::ZERO; STACK_ENTRY_CAP];
                        let (tile, entries): (&mut [f32], &mut [Entry]) =
                            if rows <= STACK_TILE_MAX_ROWS {
                                (&mut stack_tile, &mut stack_entries)
                            } else {
                                (&mut scratch.tile, &mut scratch.entries)
                            };
                        let chunk_len = state_chunk.len();
                        for (row_idx, row) in data.chunks_exact(input_numel).enumerate() {
                            for (offset, &val) in row[base..base + chunk_len].iter().enumerate() {
                                tile[offset * rows + row_idx] = val.to_f32();
                            }
                        }
                        for (offset, state) in state_chunk.iter_mut().enumerate() {
                            let pos = base + offset;
                            let incoming = &mut tile[offset * rows..(offset + 1) * rows];
                            sort_f32_total(incoming, &mut scratch.sortable);
                            if let Some(updated) = ingest_sorted_incoming(
                                state,
                                overflow_weight_for(existing_overflows, pos),
                                incoming,
                                entries,
                                &mut scratch.boundaries,
                            ) {
                                new_overflows.lock().unwrap().push((pos, updated));
                            }
                        }
                    },
                );
        } else {
            let values_per_block = rows * layout.max_block_len();
            states
                .par_iter_mut()
                .with_min_len(64)
                .enumerate()
                .for_each_init(
                    || {
                        RankKnotScratch::new(
                            values_per_block,
                            0,
                            RANK_KNOT_K + values_per_block,
                            values_per_block,
                        )
                    },
                    |scratch, (position, state)| {
                        let (start, stride, len) = layout.span(position);
                        let mut stack_in = [0.0_f32; STACK_TILE_MAX_ROWS];
                        let mut stack_entries = [Entry::ZERO; STACK_ENTRY_CAP];
                        let (in_buf, entries): (&mut [f32], &mut [Entry]) =
                            if values_per_block <= STACK_TILE_MAX_ROWS {
                                (&mut stack_in, &mut stack_entries)
                            } else {
                                (&mut scratch.incoming, &mut scratch.entries)
                            };
                        let in_len = gather_block(data, input_numel, start, stride, len, in_buf);
                        let incoming = &mut in_buf[..in_len];
                        sort_f32_total(incoming, &mut scratch.sortable);
                        if let Some(updated) = ingest_sorted_incoming(
                            state,
                            overflow_weight_for(existing_overflows, position),
                            incoming,
                            entries,
                            &mut scratch.boundaries,
                        ) {
                            new_overflows.lock().unwrap().push((position, updated));
                        }
                    },
                );
        }
        let updates = new_overflows.into_inner().unwrap();
        upsert_overflow_weights(overflow_weights, &updates);
        *sample_count = sample_count.saturating_add(rows as u64);
    }

    /// Return a read-only flushed view of all block states (zero-copy when `n_buffered == 0`).
    fn flushed(&self) -> FlushedStates<'_> {
        if self.n_buffered == 0 {
            return FlushedStates::Borrowed {
                states: &self.states,
                overflow_weights: &self.overflow_weights,
                sample_count: self.sample_count,
            };
        }
        let mut states = self.states.clone();
        let mut overflow_weights = self.overflow_weights.clone();
        let mut sample_count = self.sample_count;
        Self::process_batch(
            &self.layout,
            &mut states,
            &mut overflow_weights,
            &mut sample_count,
            &self.row_buffer[..self.n_buffered * self.layout.input_numel()],
            self.n_buffered,
        );
        FlushedStates::Owned {
            states,
            overflow_weights,
            sample_count,
        }
    }

    /// Return one block's effective state (including any buffered rows) without mutating `self`.
    fn effective_state(&self, pos: usize) -> RankKnotState {
        let mut state = self.states[pos];
        if self.n_buffered == 0 {
            return state;
        }
        let input_numel = self.layout.input_numel();
        let (start, stride, len) = self.layout.span(pos);
        let data = &self.row_buffer[..self.n_buffered * input_numel];
        let values_per_block = self.n_buffered * len;
        let mut stack_in = [0.0_f32; STACK_TILE_MAX_ROWS];
        let mut stack_entries = [Entry::ZERO; STACK_ENTRY_CAP];
        let mut heap_in = Vec::new();
        let mut heap_entries = Vec::new();
        let (in_buf, entries): (&mut [f32], &mut [Entry]) =
            if values_per_block <= STACK_TILE_MAX_ROWS {
                (&mut stack_in, &mut stack_entries)
            } else {
                heap_in.resize(values_per_block, 0.0);
                heap_entries.resize(RANK_KNOT_K + values_per_block, Entry::ZERO);
                (&mut heap_in, &mut heap_entries)
            };
        let in_len = gather_block(data, input_numel, start, stride, len, in_buf);
        let incoming = &mut in_buf[..in_len];
        let mut sortable = Vec::new();
        sort_f32_total(incoming, &mut sortable);
        let mut boundaries = [0_usize; RANK_KNOT_K - 1];
        ingest_sorted_incoming(
            &mut state,
            overflow_weight_for(&self.overflow_weights, pos),
            incoming,
            entries,
            &mut boundaries,
        );
        state
    }

    /// Number of accepted samples, including any still-buffered samples.
    pub fn sample_count(&self) -> u64 {
        self.sample_count.saturating_add(self.n_buffered as u64)
    }

    /// Active [`RankKnotConfig`] for this digest.
    pub fn config(&self) -> &RankKnotConfig {
        &self.config
    }

    /// Minimum for each statistical block, in compact row-major order.
    pub fn min(&self) -> Vec<f32> {
        let view = self.flushed();
        view.states().iter().map(|state| state.min).collect()
    }

    /// Maximum for each statistical block, in compact row-major order.
    pub fn max(&self) -> Vec<f32> {
        let view = self.flushed();
        view.states().iter().map(|state| state.max).collect()
    }

    /// Fails with [`crate::Error::IndexOutOfBounds`] if `idx` is not a valid block index.
    pub fn cell_min(&self, idx: usize) -> Result<f32> {
        check_index(idx, self.layout.block_count())?;
        Ok(self.effective_state(idx).min)
    }

    /// Fails with [`crate::Error::IndexOutOfBounds`] if `idx` is not a valid block index.
    pub fn cell_max(&self, idx: usize) -> Result<f32> {
        check_index(idx, self.layout.block_count())?;
        Ok(self.effective_state(idx).max)
    }

    /// Return the active weighted support knots for one atomic block in ascending value order.
    ///
    /// Fails with [`crate::Error::IndexOutOfBounds`] if `idx` is not a valid block index.
    pub fn cell_knots(&self, idx: usize) -> Result<Vec<Knot>> {
        check_index(idx, self.layout.block_count())?;
        Ok(extract_knots(&self.effective_state(idx)))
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
    pub fn merge_cells(&self, indices: &[usize]) -> Result<Self> {
        let view = self.flushed();
        self.merge_n(&view, indices.len(), &|offset| indices[offset])
    }

    /// Merge every position of the selected leading-dimension channels into one digest.
    ///
    /// A "channel" is a contiguous block of `H×W` flat positions; for a 4-D tensor
    /// `[B, C, H, W]` the channel flat index is `b * C + c`. The selected blocks go through
    /// the same balanced compression as [`Self::merge_cells`].
    pub fn merge_channels(&self, channel_indices: &[usize]) -> Result<Self> {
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

    /// Merge every atomic block exactly once into a scalar digest.
    pub fn merge_all(&self) -> Self {
        let view = self.flushed();
        let count = self.layout.block_count();
        self.merge_n(&view, count, &|offset| offset)
            .expect("0..block_count() indices are always in bounds")
    }

    /// Merge another digest into `self`, keeping `self`'s shape and block layout.
    ///
    /// Both digests must have the same element count ([`Self::numel`]), and every block of
    /// `other` must be wholly contained within a single block of `self` (identical layouts,
    /// equivalent partitions, or any finer-into-coarser refinement such as elementwise into
    /// blocked or `block_size(4)` into `block_size(8)`).
    ///
    /// Fails with [`crate::Error::IncompatibleLayout`] if element counts differ or any block
    /// of `other` would need to be split, leaving `self` unchanged.
    pub fn merge(&mut self, other: &Self) -> Result<()> {
        let map = other.layout.coarsen_map(&self.layout, "merge")?;
        self.flush();
        let other_view = other.flushed();
        self.merge_mapped(&other_view, &map);
        self.sample_count = self.sample_count.saturating_add(other_view.sample_count());
        Ok(())
    }

    /// Return a new digest with the same tensor shape and a coarser (or equivalent) block
    /// grouping by pooling blocks together.
    ///
    /// Fails with [`crate::Error::InvalidConfig`] if `blocks` is invalid for [`Self::shape`],
    /// or [`crate::Error::IncompatibleLayout`] if any existing block would be split across
    /// multiple blocks of `blocks`.
    pub fn coarsen(&self, blocks: BlockConfig) -> Result<Self> {
        let target_layout = BlockLayout::new(self.layout.input_shape(), blocks)?;
        let map = self.layout.coarsen_map(&target_layout, "coarsen")?;
        let view = self.flushed();
        let mut out = Self::with_layout(target_layout, self.config);
        out.sample_count = view.sample_count();
        if matches!(map, CoarsenMap::Identity) {
            out.states.copy_from_slice(view.states());
            out.overflow_weights.extend_from_slice(view.overflow_weights());
            return Ok(out);
        }
        out.merge_mapped(&view, &map);
        Ok(out)
    }

    fn merge_mapped(&mut self, other: &FlushedStates<'_>, map: &CoarsenMap) {
        let self_overflows: &[(usize, u64)] = self.overflow_weights.as_slice();
        let other_states = other.states();
        let other_overflows = other.overflow_weights();
        let new_overflows: Mutex<Vec<(usize, u64)>> = Mutex::new(Vec::new());

        match map {
            CoarsenMap::Identity => {
                self.states
                    .par_iter_mut()
                    .zip(other_states.par_iter())
                    .enumerate()
                    .with_min_len(64)
                    .for_each_init(
                        || {
                            (
                                Vec::with_capacity(2 * RANK_KNOT_K),
                                [0_usize; RANK_KNOT_K - 1],
                            )
                        },
                        |(entries, boundaries), (pos, (dst, src))| {
                            let w_self = overflow_weight_for(self_overflows, pos)
                                .unwrap_or_else(|| count_total(dst));
                            let w_other = overflow_weight_for(other_overflows, pos)
                                .unwrap_or_else(|| count_total(src));
                            let (merged, weight) = compress_support(
                                &[(*dst, w_self), (*src, w_other)],
                                entries,
                                boundaries,
                            );
                            *dst = merged;
                            if weight > count_total(dst) {
                                new_overflows.lock().unwrap().push((pos, weight));
                            }
                        },
                    );
            }
            CoarsenMap::FromElementwise | CoarsenMap::Grouped { .. } => {
                let dst_layout = &self.layout;
                self.states
                    .par_iter_mut()
                    .enumerate()
                    .with_min_len(64)
                    .for_each_init(
                        || {
                            (
                                Vec::with_capacity(MERGE_ENTRY_BUDGET),
                                [0_usize; RANK_KNOT_K - 1],
                            )
                        },
                        |(entries, boundaries), (pos, dst)| {
                            let w_self = overflow_weight_for(self_overflows, pos)
                                .unwrap_or_else(|| count_total(dst));
                            let (merged, weight) = match map {
                                CoarsenMap::FromElementwise => {
                                    let (start, stride, len) = dst_layout.span(pos);
                                    other.merge_group_into(
                                        *dst,
                                        w_self,
                                        len,
                                        &|k| start + k * stride,
                                        entries,
                                        boundaries,
                                    )
                                }
                                CoarsenMap::Grouped {
                                    offsets,
                                    src_blocks,
                                } => {
                                    let group = &src_blocks[offsets[pos]..offsets[pos + 1]];
                                    other.merge_group_into(
                                        *dst,
                                        w_self,
                                        group.len(),
                                        &|k| group[k],
                                        entries,
                                        boundaries,
                                    )
                                }
                                CoarsenMap::Identity => unreachable!(),
                            };
                            *dst = merged;
                            if weight > count_total(dst) {
                                new_overflows.lock().unwrap().push((pos, weight));
                            }
                        },
                    );
            }
        }

        let updates = new_overflows.into_inner().unwrap();
        upsert_overflow_weights(&mut self.overflow_weights, &updates);
    }

    /// Merge every block along `axis` of `block_shape`, reducing that axis out of the result.
    pub fn merge_axis(&self, axis: isize) -> Result<Self> {
        self.merge_axes(&[axis])
    }

    /// Merge every block along all `axes` of `block_shape` in a single reduction pass,
    /// reducing those axes out of the resulting elementwise digest.
    ///
    /// Negative axes count from the end (`-1` is the last axis). Reducing every axis produces
    /// a `[1]` scalar digest. Fails with [`crate::Error::InvalidConfig`] if any axis is out
    /// of range or repeated.
    pub fn merge_axes(&self, axes: &[isize]) -> Result<Self> {
        let plan = crate::block::resolve_merge_axes(self.layout.shape(), axes)?;
        let view = self.flushed();
        let mut merged = Self::with_config(&plan.out_shape, self.config);
        if plan.reduce_len == 0 || merged.states.is_empty() {
            return Ok(merged);
        }
        let new_overflows: Mutex<Vec<(usize, u64)>> = Mutex::new(Vec::new());
        merged
            .states
            .par_iter_mut()
            .enumerate()
            .with_min_len(64)
            .for_each_init(
                || {
                    (
                        Vec::with_capacity(MERGE_ENTRY_BUDGET),
                        [0_usize; RANK_KNOT_K - 1],
                    )
                },
                |(entries, boundaries), (out_idx, dst)| {
                    let base = plan.base_offset(out_idx);
                    let (state, weight) = view
                        .merge_range(
                            0,
                            plan.reduce_len,
                            &|r| plan.source_index(base, r),
                            entries,
                            boundaries,
                        )
                        .expect("resolved axis indices are in bounds");
                    *dst = state;
                    if weight > count_total(dst) {
                        new_overflows.lock().unwrap().push((out_idx, weight));
                    }
                },
            );
        let updates = new_overflows.into_inner().unwrap();
        upsert_overflow_weights(&mut merged.overflow_weights, &updates);
        merged.sample_count = if merged.states.len() == 1 {
            merged.observation_weight(0)
        } else {
            view.sample_count().saturating_mul(plan.reduce_len as u64)
        };
        Ok(merged)
    }

    /// Extract an exact (zero-recompression) slice along `axis` over `range`.
    ///
    /// Fails with [`crate::Error::InvalidConfig`] if `axis` or `range` is out of bounds, or
    /// [`crate::Error::IncompatibleLayout`] if `range` cuts through a pooled block.
    pub fn slice(&self, axis: isize, range: std::ops::Range<usize>) -> Result<Self> {
        let plan = self.layout.slice(axis, range)?;
        let view = self.flushed();
        let src_states = view.states();
        let src_overflows = view.overflow_weights();
        let mut out = Self::with_layout(plan.layout, self.config);
        out.sample_count = view.sample_count();

        let slab_len = plan.new_axis_blocks * plan.inner;
        let old_outer_stride = plan.old_axis_blocks * plan.inner;
        let start_offset = plan.block_start * plan.inner;
        for o in 0..plan.outer {
            let src_start = o * old_outer_stride + start_offset;
            let dst_start = o * slab_len;
            out.states[dst_start..dst_start + slab_len]
                .copy_from_slice(&src_states[src_start..src_start + slab_len]);
            if !src_overflows.is_empty() {
                for local in 0..slab_len {
                    if let Some(w) = overflow_weight_for(src_overflows, src_start + local) {
                        out.overflow_weights.push((dst_start + local, w));
                    }
                }
            }
        }
        Ok(out)
    }

    /// Split this digest along `axis` into contiguous slices of lengths `sizes` without
    /// recompression.
    ///
    /// `sizes` must sum to `self.shape()[axis]`. Fails with [`crate::Error::InvalidConfig`]
    /// if `axis` is invalid or `sizes` do not sum to the axis length, or
    /// [`crate::Error::IncompatibleLayout`] if any cut splits a pooled block.
    pub fn split(&self, axis: isize, sizes: &[usize]) -> Result<Vec<Self>> {
        let ndim = self.layout.input_shape().len();
        let resolved = if axis < 0 {
            ndim.checked_sub(axis.unsigned_abs())
        } else {
            Some(axis as usize)
        }
        .filter(|&a| a < ndim)
        .ok_or(crate::Error::InvalidConfig {
            parameter: "split axis",
            message: "must name an existing axis",
        })?;
        let expected = self.layout.input_shape()[resolved];
        let total: usize = sizes.iter().try_fold(0_usize, |acc, &s| acc.checked_add(s)).ok_or(
            crate::Error::InvalidConfig {
                parameter: "split sizes",
                message: "sum of split sizes overflows usize",
            },
        )?;
        if total != expected {
            return Err(crate::Error::InvalidConfig {
                parameter: "split sizes",
                message: "split sizes must sum to the axis length",
            });
        }
        let mut cursor = 0;
        let mut parts = Vec::with_capacity(sizes.len());
        for &len in sizes {
            parts.push(self.slice(axis, cursor..cursor + len)?);
            cursor += len;
        }
        Ok(parts)
    }

    /// Concatenate digests along `axis` without recompression.
    ///
    /// All digests must share the same rank, matching non-concatenated dimensions, and
    /// compatible block configurations.
    pub fn concat(digests: &[&Self], axis: isize) -> Result<Self> {
        let layouts: Vec<&BlockLayout> = digests.iter().map(|d| &d.layout).collect();
        let plan = BlockLayout::concat(&layouts, axis)?;
        let views: Vec<FlushedStates<'_>> = digests.iter().map(|d| d.flushed()).collect();
        let mut out = Self::with_layout(plan.layout, digests[0].config);
        out.sample_count = views.iter().map(FlushedStates::sample_count).max().unwrap_or(0);

        let dst_outer_stride = plan.total_axis_blocks * plan.inner;
        let ndim = digests[0].layout.input_shape().len();
        let resolved = if axis < 0 {
            ndim - axis.unsigned_abs()
        } else {
            axis as usize
        };

        let mut block_offset = 0;
        for (digest, view) in digests.iter().zip(&views) {
            let src_axis_blocks = digest.layout.shape()[resolved];
            let slab_len = src_axis_blocks * plan.inner;
            let src_states = view.states();
            let src_overflows = view.overflow_weights();
            for o in 0..plan.outer {
                let src_start = o * slab_len;
                let dst_start = o * dst_outer_stride + block_offset * plan.inner;
                out.states[dst_start..dst_start + slab_len]
                    .copy_from_slice(&src_states[src_start..src_start + slab_len]);
                if !src_overflows.is_empty() {
                    for local in 0..slab_len {
                        if let Some(w) = overflow_weight_for(src_overflows, src_start + local) {
                            out.overflow_weights.push((dst_start + local, w));
                        }
                    }
                }
            }
            block_offset += src_axis_blocks;
        }
        if !out.overflow_weights.is_empty() {
            out.overflow_weights.sort_unstable_by_key(|&(pos, _)| pos);
        }
        Ok(out)
    }

    fn merge_n(
        &self,
        view: &FlushedStates<'_>,
        len: usize,
        index_of: &(impl Fn(usize) -> usize + Sync),
    ) -> Result<Self> {
        let mut merged = Self::with_config(&[1], self.config);
        if len == 0 {
            return Ok(merged);
        }
        let (state, weight) = if len >= PARALLEL_MERGE_MIN_BLOCKS {
            view.merge_range_parallel(0, len, index_of)?
        } else {
            let mut entries = Vec::with_capacity(MERGE_ENTRY_BUDGET);
            let mut boundaries = [0_usize; RANK_KNOT_K - 1];
            view.merge_range(0, len, index_of, &mut entries, &mut boundaries)?
        };
        merged.states[0] = state;
        if weight > count_total(&state) {
            merged.overflow_weights.push((0, weight));
        }
        merged.sample_count = weight;
        Ok(merged)
    }

    /// Return a copy with knots sitting at zero removed.
    pub fn without_zeros(&self) -> Self {
        let view = self.flushed();
        let mut filtered = Self::with_layout(self.layout.clone(), self.config);
        filtered.sample_count = view.sample_count();
        let new_overflows: Mutex<Vec<(usize, u64)>> = Mutex::new(Vec::new());
        let src_overflows = view.overflow_weights();

        filtered
            .states
            .par_iter_mut()
            .enumerate()
            .zip(view.states().par_iter())
            .with_min_len(64)
            .for_each_init(
                || (Vec::with_capacity(RANK_KNOT_K), [0_usize; RANK_KNOT_K - 1]),
                |(entries, boundaries), ((pos, target), state)| {
                    entries.clear();
                    let total = count_total(state);
                    let obs_weight = overflow_weight_for(src_overflows, pos).unwrap_or(total);
                    let mut surviving_weight = 0_u64;
                    for index in 0..RANK_KNOT_K {
                        let count = state.counts[index];
                        if count == 0 {
                            break;
                        }
                        if !is_nonzero(state.values[index]) {
                            continue;
                        }
                        let weight = population_weight(count, obs_weight, total);
                        surviving_weight = surviving_weight.saturating_add(weight);
                        entries.push(Entry {
                            value: state.values[index],
                            weight,
                            pure: state.pure_mask & (1_u32 << index) != 0,
                        });
                    }

                    if entries.is_empty() {
                        // Nothing survived. Leave the default empty state, whose queries answer 0.0,
                        // and pin the extrema to zero rather than leaving the ±inf sentinels.
                        target.min = 0.0;
                        target.max = 0.0;
                        return;
                    }

                    // Prefer the original extremum when it was not itself a zero, so filtering does
                    // not pull the reported range in to the outermost surviving knot.
                    target.min = if is_nonzero(state.min) {
                        state.min
                    } else {
                        entries[0].value
                    };
                    target.max = if is_nonzero(state.max) {
                        state.max
                    } else {
                        entries[entries.len() - 1].value
                    };
                    compress_and_store(entries, target, boundaries);
                    if surviving_weight > count_total(target) {
                        new_overflows.lock().unwrap().push((pos, surviving_weight));
                    }
                },
            );
        let updates = new_overflows.into_inner().unwrap();
        upsert_overflow_weights(&mut filtered.overflow_weights, &updates);
        filtered
    }

    /// Return a zstd-compressed bincode snapshot (including any still-buffered samples).
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        let view = self.flushed();
        let snapshot = RankKnotSnapshot {
            kernel_tag: RANK_KNOT_KERNEL_TAG,
            format_version: RANK_KNOT_FORMAT_VERSION,
            knot_count: RANK_KNOT_K as u32,
            dtype_tag: T::DTYPE_TAG,
            sample_count: view.sample_count(),
            states: view.states(),
            layout: &self.layout,
            overflow_weights: view.overflow_weights(),
        };
        let payload =
            bincode2::serialize(&snapshot).map_err(|error| invalid_data(error.to_string()))?;
        zstd::encode_all(payload.as_slice(), 3).map_err(crate::Error::Io)
    }

    /// Save this digest to a file.
    pub fn save(&self, path: impl AsRef<std::path::Path>) -> Result<()> {
        let bytes = self.to_bytes()?;
        std::fs::write(path, bytes).map_err(crate::Error::Io)
    }

    /// Load and decompress a snapshot from memory.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        let payload = zstd::decode_all(bytes).map_err(|error| invalid_data(error.to_string()))?;
        Self::from_payload(&payload)
    }

    /// Load a digest from a file.
    pub fn load(path: impl AsRef<std::path::Path>) -> Result<Self> {
        let bytes = std::fs::read(path).map_err(crate::Error::Io)?;
        Self::from_bytes(&bytes)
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
        if snapshot.states.len() != state_count {
            return Err(invalid_data(
                "snapshot arrays do not match the stored shape",
            ));
        }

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
            let total = count_total(&snapshot.states[pos]);
            if total > weight {
                return Err(invalid_data(format!(
                    "position {pos}: knot counts sum to {total}, inconsistent with observation weight {weight}"
                )));
            }
            prev_pos = Some(pos);
        }

        for (position, state) in snapshot.states.iter().enumerate() {
            validate_state(state, position)?;
        }

        let mut storage = Self::with_layout(snapshot.layout, RankKnotConfig::default());
        storage.sample_count = snapshot.sample_count;
        storage.states = snapshot.states;
        storage.overflow_weights = snapshot.overflow_weights;
        Ok(storage)
    }

    /// Move summaries when the compact block order changes. Pending rows stay put: they
    /// are stored in flat element order, and a legal retarget keeps each block's elements.
    fn apply_layout(&mut self, change: crate::block::LayoutChange) {
        if let Some(order) = &change.new_to_old {
            self.states = order.iter().map(|&old| self.states[old]).collect();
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
fn validate_state(state: &RankKnotState, position: usize) -> Result<()> {
    if state.min.is_nan() || state.max.is_nan() {
        return Err(invalid_data(format!(
            "position {position}: extrema contain NaN, which RankKnot does not support"
        )));
    }

    let mut first: Option<f32> = None;
    let mut previous: Option<f32> = None;
    let mut seen_zero = false;
    for index in 0..RANK_KNOT_K {
        let is_pure = state.pure_mask & (1_u32 << index) != 0;
        if state.counts[index] == 0 {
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
        let value = state.values[index];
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
        && (state.min > first_value || last_value > state.max)
    {
        return Err(invalid_data(format!(
            "position {position}: extrema [{}, {}] do not bound active knots [{first_value}, {last_value}]",
            state.min, state.max
        )));
    }
    Ok(())
}

fn count_total(state: &RankKnotState) -> u64 {
    state.counts.iter().map(|&count| u64::from(count)).sum()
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

impl<T: TensorValue> TensorDigest<T> {
    /// Shape of the tensors accepted by [`Self::update`], as passed at construction.
    ///
    /// For a blocked digest, query results follow [`Self::block_shape`] instead.
    pub fn shape(&self) -> &[usize] {
        self.layout.input_shape()
    }

    /// Total number of elements (the product of the shape dimensions).
    pub fn numel(&self) -> usize {
        self.layout.input_numel()
    }

    /// Compact row-major atomic-block shape used by queries, selections, and merges.
    ///
    /// Equal to [`Self::shape`] for an elementwise digest.
    pub fn block_shape(&self) -> &[usize] {
        self.layout.shape()
    }

    /// Number of independently tracked statistical blocks (the product of
    /// [`Self::block_shape`]).
    pub fn block_count(&self) -> usize {
        self.layout.block_count()
    }

    /// The block grouping in resolved form: the axis is a nonnegative index, and a count is
    /// the effective count after clamping to the axis length.
    pub fn block_config(&self) -> BlockConfig {
        self.layout.config()
    }

    /// Change the tensor shape accepted by [`Self::update`], keeping the current block grouping.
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
        let change = self
            .layout
            .retarget(shape, self.layout.config(), "reshape")?;
        self.apply_layout(change);
        Ok(())
    }

    /// Change the tensor shape and the block grouping together.
    pub fn remap(&mut self, shape: &[usize], blocks: BlockConfig) -> Result<()> {
        let change = self.layout.retarget(shape, blocks, "remap")?;
        self.apply_layout(change);
        Ok(())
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
        let change = self.layout.permute(axes)?;
        self.apply_layout(change);
        Ok(())
    }

    /// Total observation weight for an atomic block (including any still-buffered samples).
    ///
    /// Fails with [`crate::Error::IndexOutOfBounds`] if `idx` is not a valid block index.
    pub fn total_weight(&self, idx: usize) -> Result<u32> {
        check_index(idx, self.layout.block_count())?;
        let buffered = if self.n_buffered == 0 {
            0
        } else {
            let (_, _, len) = self.layout.span(idx);
            (self.n_buffered as u64).saturating_mul(len as u64)
        };
        Ok(self
            .observation_weight(idx)
            .saturating_add(buffered)
            .min(u64::from(u32::MAX)) as u32)
    }

    /// Add one row-major tensor sample.
    ///
    /// Fails with [`crate::Error::ShapeMismatch`] if `data` does not have exactly
    /// [`Self::numel`] elements, or [`crate::Error::InvalidInput`] if `data` contains a `NaN`
    /// value. The digest is left untouched on error.
    pub fn update(&mut self, data: &[T]) -> Result<()> {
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
                &mut self.states,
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

    /// Add a contiguous batch of `N` row-major tensor samples (`data.len() == N * numel()`).
    pub fn update_batch(&mut self, data: &[T]) -> Result<()> {
        let input_numel = self.layout.input_numel();
        if input_numel == 0 {
            return check_sample_len(data.len(), 0);
        }
        if !data.len().is_multiple_of(input_numel) {
            return Err(crate::Error::ShapeMismatch {
                expected: input_numel,
                actual: data.len(),
            });
        }
        if data.is_empty() {
            return Ok(());
        }
        if T::contains_nan(data) {
            return Err(crate::Error::InvalidInput {
                reason: "NaN values are not supported by RankKnot",
            });
        }
        let total_rows = data.len() / input_numel;
        if self.buffer_rows == 0 {
            Self::process_batch(
                &self.layout,
                &mut self.states,
                &mut self.overflow_weights,
                &mut self.sample_count,
                data,
                total_rows,
            );
            return Ok(());
        }

        let mut row_offset = 0;
        if self.n_buffered > 0 {
            let space = self.buffer_rows - self.n_buffered;
            let take = total_rows.min(space);
            let dst_start = self.n_buffered * input_numel;
            let len = take * input_numel;
            self.row_buffer[dst_start..dst_start + len].copy_from_slice(&data[..len]);
            self.n_buffered += take;
            row_offset += take;
            if self.n_buffered == self.buffer_rows {
                self.flush();
            }
        }

        // Process full buffer-sized chunks directly without copying into `row_buffer`.
        while total_rows - row_offset >= self.buffer_rows {
            let chunk_start = row_offset * input_numel;
            let chunk_end = (row_offset + self.buffer_rows) * input_numel;
            Self::process_batch(
                &self.layout,
                &mut self.states,
                &mut self.overflow_weights,
                &mut self.sample_count,
                &data[chunk_start..chunk_end],
                self.buffer_rows,
            );
            row_offset += self.buffer_rows;
        }

        let tail = total_rows - row_offset;
        if tail > 0 {
            if self.row_buffer.is_empty() {
                self.row_buffer = vec![T::from_f32(0.0); input_numel * self.buffer_rows];
            }
            let src_start = row_offset * input_numel;
            self.row_buffer[..tail * input_numel].copy_from_slice(&data[src_start..]);
            self.n_buffered = tail;
        }
        Ok(())
    }

    /// Flush buffered samples into storage.
    pub fn flush(&mut self) {
        if self.n_buffered == 0 {
            return;
        }
        Self::process_batch(
            &self.layout,
            &mut self.states,
            &mut self.overflow_weights,
            &mut self.sample_count,
            &self.row_buffer[..self.n_buffered * self.layout.input_numel()],
            self.n_buffered,
        );
        self.n_buffered = 0;
    }

    /// Compute one quantile per statistical block, in compact row-major block shape.
    pub fn quantile(&self, q: f32) -> Vec<f32> {
        let view = self.flushed();
        view.states()
            .par_iter()
            .with_min_len(64)
            .map(|state| query(state, q))
            .collect()
    }

    /// Compute one quantile per statistical block directly into a caller-provided slice of
    /// length [`Self::block_count`], avoiding output allocation.
    pub fn quantile_into(&self, q: f32, out: &mut [f32]) -> Result<()> {
        check_sample_len(out.len(), self.states.len())?;
        let view = self.flushed();
        out.par_iter_mut()
            .zip(view.states().par_iter())
            .with_min_len(64)
            .for_each(|(dst, state)| *dst = query(state, q));
        Ok(())
    }

    /// Compute several quantiles per statistical block.
    pub fn quantiles(&self, qs: &[f32]) -> Vec<Vec<f32>> {
        if qs.is_empty() {
            return Vec::new();
        }
        if qs.len() == 1 {
            return vec![self.quantile(qs[0])];
        }
        let view = self.flushed();
        let states = view.states();
        let n_states = states.len();
        let n_qs = qs.len();
        let mut per_state = vec![0.0_f32; n_states * n_qs];
        per_state
            .par_chunks_mut(n_qs)
            .zip(states.par_iter())
            .with_min_len(64)
            .for_each(|(dst, state)| {
                query_many(state, qs, dst);
            });

        let mut results = vec![vec![0.0_f32; n_states]; n_qs];
        for (state_idx, row) in per_state.chunks_exact(n_qs).enumerate() {
            for (q_idx, &val) in row.iter().enumerate() {
                results[q_idx][state_idx] = val;
            }
        }
        results
    }

    /// Compute several quantiles for one atomic block index.
    pub fn cell_quantiles(&self, idx: usize, qs: &[f32]) -> Result<Vec<f32>> {
        check_index(idx, self.layout.block_count())?;
        let state = self.effective_state(idx);
        let mut out = vec![0.0_f32; qs.len()];
        query_many(&state, qs, &mut out);
        Ok(out)
    }

    /// Estimate the empirical CDF `P(X <= x)` for every statistical block, in compact
    /// row-major block shape.
    pub fn cdf(&self, x: f32) -> Vec<f32> {
        let view = self.flushed();
        view.states()
            .par_iter()
            .with_min_len(64)
            .map(|state| cdf_state(state, x))
            .collect()
    }

    /// Estimate the empirical CDF `P(X <= x)` for each value in `xs` at one atomic block.
    pub fn cell_cdf(&self, idx: usize, xs: &[f32]) -> Result<Vec<f32>> {
        check_index(idx, self.layout.block_count())?;
        let state = self.effective_state(idx);
        if state.counts[0] == 0 {
            return Ok(vec![0.0; xs.len()]);
        }
        let total = count_total(&state) as f64;
        Ok(xs
            .iter()
            .map(|&x| cdf_eval(&state, total, x, true) as f32)
            .collect())
    }

    /// Estimate the smallest symmetric threshold `t >= 0` such that `P(|X| <= t) = q` for
    /// every statistical block, in compact row-major block shape.
    pub fn abs_quantile(&self, q: f32) -> Vec<f32> {
        let view = self.flushed();
        view.states()
            .par_iter()
            .with_min_len(64)
            .map(|state| abs_quantile_state(state, q))
            .collect()
    }

    /// Estimate the smallest symmetric threshold `t >= 0` such that `P(|X| <= t) = q` for
    /// one atomic block.
    pub fn cell_abs_quantile(&self, idx: usize, q: f32) -> Result<f32> {
        check_index(idx, self.layout.block_count())?;
        Ok(abs_quantile_state(&self.effective_state(idx), q))
    }

    /// Estimate the per-block mean squared quantization error (MSE) for candidate uniform
    /// affine quantization parameters `(scales, zero_points, qmin, qmax)` directly from each
    /// block's stored knots.
    ///
    /// Fails with [`crate::Error::ShapeMismatch`] if `scales.len()` or `zero_points.len()`
    /// does not equal [`Self::block_count`], or [`crate::Error::InvalidConfig`] if `qmin > qmax`
    /// or any scale is non-positive/non-finite or any zero point is non-finite.
    pub fn quantization_mse(
        &self,
        scales: &[f32],
        zero_points: &[f32],
        qmin: i32,
        qmax: i32,
    ) -> Result<Vec<f32>> {
        let n = self.layout.block_count();
        check_sample_len(scales.len(), n)?;
        check_sample_len(zero_points.len(), n)?;
        if qmin > qmax {
            return Err(crate::Error::InvalidConfig {
                parameter: "qmin/qmax",
                message: "qmin must be <= qmax",
            });
        }
        if scales.iter().any(|&s| !(s > 0.0 && s.is_finite())) {
            return Err(crate::Error::InvalidConfig {
                parameter: "scales",
                message: "all scales must be positive and finite",
            });
        }
        if zero_points.iter().any(|&z| !z.is_finite()) {
            return Err(crate::Error::InvalidConfig {
                parameter: "zero_points",
                message: "all zero points must be finite",
            });
        }
        let view = self.flushed();
        Ok(view
            .states()
            .par_iter()
            .enumerate()
            .with_min_len(64)
            .map(|(i, state)| mse_state(state, scales[i], zero_points[i], qmin, qmax))
            .collect())
    }

    /// Analyze the distribution of every statistical block, in compact row-major order.
    pub fn analyze(&self) -> Vec<crate::Distribution> {
        let view = self.flushed();
        view.states()
            .par_iter()
            .with_min_len(64)
            .map(|state| {
                if state.counts[0] == 0 {
                    return crate::Distribution::Unknown;
                }
                let total = count_total(state) as f64;
                crate::distribution::classify(|q| query_with_total(state, total, q))
            })
            .collect()
    }

    #[cfg(feature = "visualize")]
    pub fn visualize(&self) -> Result<()> {
        crate::server::serve(self)
    }

    #[cfg(feature = "visualize")]
    pub fn visualize_until(&self, stop: &std::sync::atomic::AtomicBool) -> Result<()> {
        crate::server::serve_until(self, stop)
    }
}

fn gather_block<T: TensorValue>(
    data: &[T],
    input_numel: usize,
    start: usize,
    stride: usize,
    len: usize,
    dst: &mut [f32],
) -> usize {
    let mut out = 0;
    if stride == 1 {
        for row in data.chunks_exact(input_numel) {
            for &v in &row[start..start + len] {
                dst[out] = v.to_f32();
                out += 1;
            }
        }
    } else {
        for row in data.chunks_exact(input_numel) {
            for k in 0..len {
                dst[out] = row[start + k * stride].to_f32();
                out += 1;
            }
        }
    }
    out
}

fn ingest_sorted_incoming(
    state: &mut RankKnotState,
    old_overflow: Option<u64>,
    incoming: &[f32],
    entries: &mut [Entry],
    boundaries: &mut [usize; RANK_KNOT_K - 1],
) -> Option<u64> {
    let minimum = incoming[0];
    let maximum = incoming[incoming.len() - 1];
    let stored_total = count_total(state);
    let old_count = old_overflow.unwrap_or(stored_total);
    let (entry_len, total, max_pure) =
        merge_old_and_incoming(state, stored_total, old_count, incoming, entries);
    if old_count == 0 {
        state.min = minimum;
        state.max = maximum;
    } else {
        update_min(&mut state.min, minimum);
        update_max(&mut state.max, maximum);
    }
    compress_and_store_with_hints(&entries[..entry_len], total, max_pure, state, boundaries);
    let new_obs_weight = old_count.saturating_add(incoming.len() as u64);
    if new_obs_weight > count_total(state) {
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

/// Green's 60-comparator branchless sorting network for 16 elements.
#[inline]
fn sort_network_16(a: &mut [u32; 16]) {
    const PAIRS: [(usize, usize); 60] = [
        (0, 1), (2, 3), (4, 5), (6, 7), (8, 9), (10, 11), (12, 13), (14, 15),
        (0, 2), (4, 6), (8, 10), (12, 14), (1, 3), (5, 7), (9, 11), (13, 15),
        (0, 4), (8, 12), (1, 5), (9, 13), (2, 6), (10, 14), (3, 7), (11, 15),
        (0, 8), (1, 9), (2, 10), (3, 11), (4, 12), (5, 13), (6, 14), (7, 15),
        (5, 10), (6, 9), (3, 12), (13, 14), (7, 11), (1, 2), (4, 8),
        (1, 4), (7, 13), (2, 8), (11, 14),
        (2, 4), (5, 6), (9, 10), (11, 13), (3, 8), (7, 12),
        (6, 8), (10, 12), (3, 5), (7, 9),
        (3, 4), (5, 6), (7, 8), (9, 10), (11, 12),
        (6, 7), (8, 9),
    ];
    for &(i, j) in &PAIRS {
        let (x, y) = (a[i], a[j]);
        a[i] = x.min(y);
        a[j] = x.max(y);
    }
}

fn merge_old_and_incoming(
    state: &RankKnotState,
    stored_total: u64,
    old_count: u64,
    incoming: &[f32],
    output: &mut [Entry],
) -> (usize, u64, u64) {
    let mut len = 0;
    let mut total = 0_u64;
    let mut max_pure = 0_u64;
    let mut push = |entry: Entry| {
        total = total.saturating_add(entry.weight);
        let pure_w = push_coalesced(output, &mut len, entry);
        if pure_w > max_pure {
            max_pure = pure_w;
        }
    };

    if old_count == 0 {
        for &value in incoming {
            push(Entry { value, weight: 1, pure: true });
        }
        return (len, total, max_pure);
    }

    let scaled = old_count > stored_total;
    let old_entry = |idx: usize| Entry {
        value: state.values[idx],
        weight: if scaled {
            population_weight(state.counts[idx], old_count, stored_total)
        } else {
            u64::from(state.counts[idx])
        },
        pure: state.pure_mask & (1_u32 << idx) != 0,
    };

    let (mut old_i, mut new_i) = (0, 0);
    while old_i < RANK_KNOT_K && state.counts[old_i] != 0 && new_i < incoming.len() {
        if state.values[old_i] <= incoming[new_i] {
            push(old_entry(old_i));
            old_i += 1;
        } else {
            push(Entry { value: incoming[new_i], weight: 1, pure: true });
            new_i += 1;
        }
    }
    while old_i < RANK_KNOT_K && state.counts[old_i] != 0 {
        push(old_entry(old_i));
        old_i += 1;
    }
    for &value in &incoming[new_i..] {
        push(Entry { value, weight: 1, pure: true });
    }
    (len, total, max_pure)
}

#[inline(always)]
fn push_coalesced(entries: &mut [Entry], len: &mut usize, entry: Entry) -> u64 {
    if *len > 0 && entries[*len - 1].value == entry.value {
        let last = &mut entries[*len - 1];
        last.weight = last.weight.saturating_add(entry.weight);
        last.pure &= entry.pure;
        if last.pure { last.weight } else { 0 }
    } else {
        entries[*len] = entry;
        *len += 1;
        if entry.pure { entry.weight } else { 0 }
    }
}

/// Union `parts` into one summary.
///
/// `entries` and `boundaries` are caller-owned scratch reused by every node in the tree.
/// Each part contributes its knots at population weight, so a partial that was halved to
/// fit `u32` is scaled back up by its observation count before the next compression.
fn compress_support(
    parts: &[(RankKnotState, u64)],
    entries: &mut Vec<Entry>,
    boundaries: &mut [usize; RANK_KNOT_K - 1],
) -> (RankKnotState, u64) {
    entries.clear();
    let mut min = f32::INFINITY;
    let mut max = f32::NEG_INFINITY;
    let mut weight = 0_u64;
    for &(state, observation_weight) in parts {
        update_min(&mut min, state.min);
        update_max(&mut max, state.max);
        weight = weight.saturating_add(observation_weight);
        let total = count_total(&state);
        for index in 0..RANK_KNOT_K {
            let count = state.counts[index];
            if count == 0 {
                break;
            }
            entries.push(Entry {
                value: state.values[index],
                weight: population_weight(count, observation_weight, total),
                pure: state.pure_mask & (1_u32 << index) != 0,
            });
        }
    }

    let mut state = RankKnotState {
        min,
        max,
        ..RankKnotState::default()
    };
    if entries.is_empty() {
        return (state, weight);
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
    compress_and_store(entries, &mut state, boundaries);
    (state, weight)
}

fn compress_and_store(
    entries: &[Entry],
    state: &mut RankKnotState,
    boundaries: &mut [usize; RANK_KNOT_K - 1],
) {
    let mut total = 0_u64;
    let mut max_pure = 0_u64;
    for entry in entries {
        total = total.saturating_add(entry.weight);
        if entry.pure && entry.weight > max_pure {
            max_pure = entry.weight;
        }
    }
    compress_and_store_with_hints(entries, total, max_pure, state, boundaries);
}

fn compress_and_store_with_hints(
    entries: &[Entry],
    total: u64,
    max_pure: u64,
    state: &mut RankKnotState,
    boundaries: &mut [usize; RANK_KNOT_K - 1],
) {
    let boundary_count = make_boundaries(entries, total, max_pure, boundaries);
    state.pure_mask = 0;
    if total == 0 {
        state.values = [0.0; RANK_KNOT_K];
        state.counts = [0; RANK_KNOT_K];
        return;
    }

    let mut start = 0;
    let mut pending: Option<Entry> = None;
    let mut counts = [0_u64; RANK_KNOT_K];
    let mut output_index = 0;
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
            store_representative(state, &mut counts, previous, &mut output_index);
        }
        start = end;
    }
    if let Some(previous) = pending {
        store_representative(state, &mut counts, previous, &mut output_index);
    }
    state.values[output_index..].fill(0.0);

    if total <= u64::from(u32::MAX) {
        for (slot, &count) in state.counts[..output_index]
            .iter_mut()
            .zip(&counts[..output_index])
        {
            *slot = count as u32;
        }
    } else {
        // Halve every count, rounding up so no active knot reaches zero, until the largest fits.
        let largest = counts[..output_index].iter().copied().max().unwrap_or(0);
        let mut shift = 0;
        while largest.div_ceil(1_u64 << shift) > u64::from(u32::MAX) {
            shift += 1;
        }
        for (slot, &count) in state.counts[..output_index]
            .iter_mut()
            .zip(&counts[..output_index])
        {
            *slot = count.div_ceil(1_u64 << shift) as u32;
        }
    }
    state.counts[output_index..].fill(0);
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

#[inline(always)]
fn store_representative(
    state: &mut RankKnotState,
    counts: &mut [u64; RANK_KNOT_K],
    representative: Entry,
    output_index: &mut usize,
) {
    debug_assert!(representative.weight != 0);
    state.values[*output_index] = representative.value;
    counts[*output_index] = representative.weight;
    if representative.pure {
        state.pure_mask |= 1_u32 << *output_index;
    }
    *output_index += 1;
}

/// Precomputed `sin²(π * cut / (2 * RANK_KNOT_K))` for `cut = 1..RANK_KNOT_K`.
#[allow(clippy::excessive_precision)]
const ARCSINE_TARGETS: [f64; RANK_KNOT_K - 1] = [
    2.40763666390155688e-03, 9.60735979838477604e-03, 2.15298321338955670e-02, 3.80602337443566169e-02,
    5.90393678258224752e-02, 8.42651938487273544e-02, 1.13494773318631517e-01, 1.46446609406726241e-01,
    1.82803357918177256e-01, 2.22214883490198883e-01, 2.64301631587001096e-01, 3.08658283817455081e-01,
    3.54857661372768807e-01, 4.02454838991935848e-01, 4.50991429835219615e-01, 4.99999999999999889e-01,
    5.49008570164780330e-01, 5.97545161008064207e-01, 6.45142338627231027e-01, 6.91341716182544919e-01,
    7.35698368412998960e-01, 7.77785116509800978e-01, 8.17196642081822744e-01, 8.53553390593273731e-01,
    8.86505226681368552e-01, 9.15734806151272562e-01, 9.40960632174177469e-01, 9.61939766255643369e-01,
    9.78470167866104523e-01, 9.90392640201615104e-01, 9.97592363336098464e-01,
];

fn snap_targets(
    entries: &[Entry],
    range: std::ops::Range<usize>,
    mass: u64,
    targets: impl IntoIterator<Item = f64>,
    limit: usize,
    boundaries: &mut [usize; RANK_KNOT_K - 1],
    count: &mut usize,
) {
    let (start, end) = (range.start, range.end);
    let mut index = start;
    let mut before = 0_u64;
    let mut after = entries[start].weight;
    let mass_f = mass as f64;
    for q in targets {
        let target = q * mass_f;
        while index + 1 < end && (after as f64) < target {
            before = after;
            index += 1;
            after = after.saturating_add(entries[index].weight);
        }
        let boundary = if target - before as f64 <= after as f64 - target {
            index
        } else {
            index + 1
        };
        if boundary > start && boundary < end && *count < limit {
            push_boundary(boundaries, count, boundary);
        }
    }
}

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
    let has_neg_inf = entries.first().is_some_and(|e| e.value == f32::NEG_INFINITY);
    let has_pos_inf = entries.last().is_some_and(|e| e.value == f32::INFINITY);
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

    // Fast-reject heavy-atom scan in O(1) using `max_pure`.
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
                budget,
                &mut candidates[..cand_len],
                boundaries,
            );
        }
    }

    let mut boundary_count = 0;
    if has_neg_inf {
        push_boundary(boundaries, &mut boundary_count, 1);
    }
    let target_limit = RANK_KNOT_K - 1 - usize::from(has_pos_inf);
    snap_targets(
        entries,
        0..entries.len(),
        total,
        ARCSINE_TARGETS,
        target_limit,
        boundaries,
        &mut boundary_count,
    );
    if has_pos_inf {
        push_boundary(boundaries, &mut boundary_count, entries.len() - 1);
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
fn make_boundaries_with_heavy_atoms(
    entries: &[Entry],
    lo: usize,
    hi: usize,
    budget: usize,
    candidates: &mut [usize],
    boundaries: &mut [usize; RANK_KNOT_K - 1],
) -> usize {
    candidates.sort_unstable_by(|&a, &b| {
        entries[b]
            .weight
            .cmp(&entries[a].weight)
            .then_with(|| a.cmp(&b))
    });

    // Greedily accept heavy atoms while `heavy_atoms + non_empty_segments <= budget`.
    let mut accepted = [0_usize; RANK_KNOT_K];
    let mut acc_len = 0;
    for &cand in candidates.iter() {
        let pos = accepted[..acc_len].partition_point(|&p| p < cand);
        accepted.copy_within(pos..acc_len, pos + 1);
        accepted[pos] = cand;
        acc_len += 1;
        let segs = count_segments(lo, hi, &accepted[..acc_len]);
        if acc_len + segs > budget {
            accepted.copy_within(pos + 1..acc_len, pos);
            acc_len -= 1;
        }
    }

    // Collect non-heavy segments between accepted heavy atoms.
    let mut segments = [(0_usize, 0_usize, 0_u64); RANK_KNOT_K];
    let mut seg_len = 0;
    let mut cursor = lo;
    for &end in accepted[..acc_len].iter().chain(std::iter::once(&hi)) {
        if end > cursor {
            let mass = entries[cursor..end]
                .iter()
                .fold(0_u64, |acc, e| acc.saturating_add(e.weight));
            segments[seg_len] = (cursor, end, mass);
            seg_len += 1;
        }
        cursor = end + 1;
    }

    // Apportion `budget - acc_len` knots (1 per segment + proportional D'Hondt extras).
    let mut alloc = [1_usize; RANK_KNOT_K];
    for _ in 0..(budget - acc_len).saturating_sub(seg_len) {
        let Some(best) = (0..seg_len)
            .filter(|&s| alloc[s] < segments[s].1 - segments[s].0)
            .max_by(|&a, &b| {
                (u128::from(segments[a].2) * alloc[b] as u128)
                    .cmp(&(u128::from(segments[b].2) * alloc[a] as u128))
                    .then_with(|| b.cmp(&a))
            })
        else {
            break;
        };
        alloc[best] += 1;
    }

    // Emit boundaries in ascending order.
    let mut boundary_count = 0;
    if lo == 1 {
        push_boundary(boundaries, &mut boundary_count, 1);
    }
    let mut seg_idx = 0;
    let mut pos_cursor = lo;
    for &h in accepted[..acc_len].iter().chain(std::iter::once(&hi)) {
        if h > pos_cursor {
            if pos_cursor > lo {
                push_boundary(boundaries, &mut boundary_count, pos_cursor);
            }
            let (start, end, mass) = segments[seg_idx];
            let k = alloc[seg_idx];
            if end - start <= k {
                for pos in (start + 1)..end {
                    push_boundary(boundaries, &mut boundary_count, pos);
                }
            } else if k > 1 && mass > 0 {
                let (left_tail, right_tail) = (start == lo, end == hi);
                let targets = (1..k).map(|cut| {
                    let s = cut as f64 / k as f64;
                    match (left_tail, right_tail) {
                        (true, true) => (std::f64::consts::FRAC_PI_2 * s).sin().powi(2),
                        (true, false) => 1.0 - (std::f64::consts::FRAC_PI_2 * s).cos(),
                        (false, true) => (std::f64::consts::FRAC_PI_2 * s).sin(),
                        (false, false) => s,
                    }
                });
                snap_targets(
                    entries,
                    start..end,
                    mass,
                    targets,
                    RANK_KNOT_K - 1,
                    boundaries,
                    &mut boundary_count,
                );
            }
            seg_idx += 1;
        }
        if h > lo && h < hi {
            push_boundary(boundaries, &mut boundary_count, h);
        }
        pos_cursor = h + 1;
    }
    if hi < entries.len() {
        push_boundary(boundaries, &mut boundary_count, entries.len() - 1);
    }
    boundary_count
}

fn count_segments(lo: usize, hi: usize, heavy: &[usize]) -> usize {
    let mut segs = 0;
    let mut cursor = lo;
    for &h in heavy {
        if h > cursor {
            segs += 1;
        }
        cursor = h + 1;
    }
    segs + usize::from(cursor < hi)
}

fn query(state: &RankKnotState, q: f32) -> f32 {
    if state.counts[0] == 0 {
        return 0.0;
    }
    let total = count_total(state) as f64;
    query_with_total(state, total, q)
}

fn query_many(state: &RankKnotState, qs: &[f32], out: &mut [f32]) {
    if state.counts[0] == 0 {
        out.fill(0.0);
        return;
    }
    let total = count_total(state) as f64;
    for (dst, &q) in out.iter_mut().zip(qs.iter()) {
        *dst = query_with_total(state, total, q);
    }
}

#[inline]
fn query_with_total(state: &RankKnotState, total: f64, q: f32) -> f32 {
    if q.is_nan() {
        return f32::NAN;
    }
    if q <= 0.0 {
        return state.min;
    }
    if q >= 1.0 {
        return state.max;
    }
    let target = q as f64 * total;
    let mut previous_rank = 0.0_f64;
    let mut previous_value = state.min;
    let mut cumulative = 0_u64;
    for index in 0..RANK_KNOT_K {
        let count = u64::from(state.counts[index]);
        if count == 0 {
            break;
        }
        let left = cumulative as f64;
        cumulative += count;
        let right = cumulative as f64;
        let value = state.values[index];
        if state.pure_mask & (1_u32 << index) != 0 {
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
    interpolate(previous_rank, previous_value, total, state.max, target)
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

fn cdf_state(state: &RankKnotState, x: f32) -> f32 {
    if state.counts[0] == 0 {
        return 0.0;
    }
    let total = count_total(state) as f64;
    cdf_eval(state, total, x, true) as f32
}

#[inline]
fn interpolate_rank(left_val: f32, left_rank: f64, right_val: f32, right_rank: f64, x: f32) -> f64 {
    if right_val <= left_val || !left_val.is_finite() || !right_val.is_finite() {
        return right_rank;
    }
    let fraction = ((x as f64 - left_val as f64) / (right_val as f64 - left_val as f64))
        .clamp(0.0, 1.0);
    left_rank + (right_rank - left_rank) * fraction
}

#[inline]
fn cdf_eval(state: &RankKnotState, total: f64, x: f32, inclusive: bool) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if if inclusive { x < state.min } else { x <= state.min } {
        return 0.0;
    }
    if if inclusive { x >= state.max } else { x > state.max } {
        return 1.0;
    }
    let mut prev_rank = 0.0_f64;
    let mut prev_val = state.min;
    let mut cumulative = 0_u64;
    for index in 0..RANK_KNOT_K {
        let count = u64::from(state.counts[index]);
        if count == 0 {
            break;
        }
        let left = cumulative as f64;
        cumulative += count;
        let right = cumulative as f64;
        let val = state.values[index];
        if state.pure_mask & (1_u32 << index) != 0 {
            if x < val {
                return interpolate_rank(prev_val, prev_rank, val, left, x) / total;
            }
            if x == val {
                return (if inclusive { right } else { left }) / total;
            }
            prev_rank = right;
            prev_val = val;
        } else {
            let rank = (left + right) * 0.5;
            if x <= val {
                return interpolate_rank(prev_val, prev_rank, val, rank, x) / total;
            }
            prev_rank = rank;
            prev_val = val;
        }
    }
    interpolate_rank(prev_val, prev_rank, state.max, total, x) / total
}

fn abs_quantile_state(state: &RankKnotState, q: f32) -> f32 {
    if state.counts[0] == 0 {
        return 0.0;
    }
    if q.is_nan() {
        return f32::NAN;
    }
    let abs_max = state.min.abs().max(state.max.abs());
    if q >= 1.0 {
        return abs_max;
    }
    if q <= 0.0 {
        return if state.min <= 0.0 && state.max >= 0.0 {
            0.0
        } else {
            state.min.abs().min(state.max.abs())
        };
    }
    let total = count_total(state) as f64;
    let q_f64 = q as f64;
    let p0 = cdf_eval(state, total, 0.0, true) - cdf_eval(state, total, 0.0, false);
    if p0 >= q_f64 {
        return 0.0;
    }
    let hi_bound = if abs_max.is_finite() {
        abs_max as f64
    } else {
        let p_fin =
            cdf_eval(state, total, f32::MAX, true) - cdf_eval(state, total, -f32::MAX, false);
        if p_fin < q_f64 {
            return f32::INFINITY;
        }
        let mut max_fin = 0.0_f32;
        for index in 0..RANK_KNOT_K {
            if state.counts[index] == 0 {
                break;
            }
            let v = state.values[index];
            if v.is_finite() {
                max_fin = max_fin.max(v.abs());
            }
        }
        max_fin as f64
    };
    let mut lo = 0.0_f64;
    let mut hi = hi_bound;
    for _ in 0..32 {
        let mid = 0.5 * (lo + hi);
        let t = mid as f32;
        let p = cdf_eval(state, total, t, true) - cdf_eval(state, total, -t, false);
        if p >= q_f64 {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    hi as f32
}

fn mse_state(state: &RankKnotState, scale: f32, zero_point: f32, qmin: i32, qmax: i32) -> f32 {
    if state.counts[0] == 0 {
        return 0.0;
    }
    let qmin_f = qmin as f64;
    let qmax_f = qmax as f64;
    let inv_scale = 1.0 / scale as f64;
    let scale_f = scale as f64;
    let zp_f = zero_point as f64;
    let mut sum_sq = 0.0_f64;
    let mut total = 0_u64;
    for index in 0..RANK_KNOT_K {
        let count = u64::from(state.counts[index]);
        if count == 0 {
            break;
        }
        let v = state.values[index] as f64;
        let q = (v * inv_scale + zp_f).round().clamp(qmin_f, qmax_f);
        let dequant = (q - zp_f) * scale_f;
        let diff = v - dequant;
        sum_sq += (count as f64) * diff * diff;
        total += count;
    }
    (sum_sq / total as f64) as f32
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
        let mut storage = TensorDigest::<f32>::with_layout(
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
            TensorDigest::<f32>::with_layout(layout, RankKnotConfig { buffer_capacity: 8 });
        assert_eq!(storage.buffer_rows, 2);
        assert!(storage.row_buffer.is_empty());
        storage.update(&[1.0; 16]).unwrap();
        assert_eq!(storage.row_buffer.len(), 32);
        assert_eq!(storage.n_buffered, 1);
        assert_eq!(
            (0..4)
                .map(|i| storage.observation_weight(i))
                .collect::<Vec<_>>(),
            vec![0; 4]
        );
        storage.update(&[2.0; 16]).unwrap();
        assert_eq!(storage.n_buffered, 0);
        assert_eq!(
            (0..4)
                .map(|i| storage.observation_weight(i))
                .collect::<Vec<_>>(),
            vec![8; 4]
        );
    }

    #[test]
    fn zero_capacity_disables_buffer_for_blocks() {
        let layout = BlockLayout::new(&[2, 8], crate::BlockConfig::block_size(4, 1)).unwrap();
        let mut storage =
            TensorDigest::<f32>::with_layout(layout, RankKnotConfig { buffer_capacity: 0 });
        assert!(storage.row_buffer.is_empty());
        storage.update(&[1.0; 16]).unwrap();
        assert_eq!(
            (0..4)
                .map(|i| storage.observation_weight(i))
                .collect::<Vec<_>>(),
            vec![4; 4]
        );
    }

    #[test]
    fn zero_capacity_updates_immediately_without_buffering() {
        let mut direct =
            TensorDigest::<f32>::with_config(&[2], RankKnotConfig { buffer_capacity: 0 });
        let mut single =
            TensorDigest::<f32>::with_config(&[2], RankKnotConfig { buffer_capacity: 1 });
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
        let mut storage = TensorDigest::with_config(&[2], RankKnotConfig::default());
        for index in 0..1_000 {
            storage.update(&[index as f32, -(index as f32)]).unwrap();
        }
        let bytes = storage.to_bytes().expect("serialization failed");
        let payload = zstd::decode_all(bytes.as_slice()).expect("decode failed");
        let mut snapshot: RankKnotSnapshot =
            bincode2::deserialize(&payload).expect("valid snapshot must parse");

        tamper(&mut snapshot);

        let tampered = bincode2::serialize(&snapshot).expect("reserialization failed");
        let Err(error) = TensorDigest::<f32>::from_payload(&tampered) else {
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
            |snapshot| snapshot.states.pop().map(|_| ()).unwrap(),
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
                let state = &mut snapshot.states[0];
                let active = (0..RANK_KNOT_K)
                    .filter(|&index| state.counts[index] != 0)
                    .collect::<Vec<_>>();
                state.values.swap(active[0], active[active.len() - 1]);
            },
            "not in ascending order",
        );
        assert_rejected(
            |snapshot| {
                let state = &mut snapshot.states[0];
                let index = (0..RANK_KNOT_K)
                    .find(|&index| state.counts[index] != 0)
                    .unwrap();
                state.values[index] = f32::NAN;
            },
            "NaN",
        );
        // NaN extrema, non-contiguous knots, unbound extrema, and stray purity bits.
        assert_rejected(
            |snapshot| snapshot.states[0].min = f32::NAN,
            "extrema contain NaN",
        );
        assert_rejected(
            |snapshot| snapshot.states[0].max = f32::NAN,
            "extrema contain NaN",
        );
        assert_rejected(
            |snapshot| {
                let state = &mut snapshot.states[0];
                state.counts[0] = 0;
                state.pure_mask &= !1_u32;
            },
            "not contiguous",
        );
        assert_rejected(
            |snapshot| snapshot.states[0].min = snapshot.states[0].values[0] + 1.0,
            "do not bound active knots",
        );
        assert_rejected(
            |snapshot| snapshot.states[0].max = snapshot.states[0].values[0] - 1.0,
            "do not bound active knots",
        );
        assert_rejected(
            |snapshot| {
                let state = &mut snapshot.states[0];
                state.values[0] = f32::NEG_INFINITY;
                state.min = f32::NEG_INFINITY;
                state.pure_mask &= !1_u32;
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
        let mut storage = TensorDigest::<f32>::with_config(&[1], RankKnotConfig::default());
        for i in 0..10_000 {
            let v = if i % 20 == 0 {
                (i / 20) as f32 + 1.0
            } else {
                0.0
            };
            storage.update(&[v]).unwrap();
        }
        storage.flush();
        let state = &storage.states[0];
        let active_knots = state.counts.iter().filter(|&&c| c != 0).count();
        assert!(
            active_knots >= 24,
            "expected heavy-atom reallocation to use most of the 32-knot budget, got {active_knots}"
        );
        assert_eq!(state.values[0], 0.0);
        assert_ne!(state.pure_mask & 1, 0);
    }

    #[test]
    fn outer_mixed_knot_interpolates_toward_exact_extrema() {
        let mut storage = TensorDigest::<f32>::with_config(&[1], RankKnotConfig::default());
        for i in 1..=2_000 {
            storage.update(&[i as f32]).unwrap();
        }
        storage.flush();
        let state = &storage.states[0];
        // The first knot is mixed and its mean is above state.min (1.0).
        assert_eq!(state.pure_mask & 1, 0);
        let q_tiny = query(state, 1e-5);
        assert!(
            q_tiny >= state.min && q_tiny < state.values[0],
            "expected tiny quantile {q_tiny} to interpolate between min {} and first knot {}",
            state.min,
            state.values[0]
        );
        let q_near_one = query(state, 1.0 - 1e-5);
        let last = state.counts.iter().rposition(|&c| c != 0).unwrap();
        assert!(
            q_near_one > state.values[last] && q_near_one <= state.max,
            "expected near-1 quantile {q_near_one} to interpolate between last knot {} and max {}",
            state.values[last],
            state.max
        );
    }

    #[test]
    fn merged_state_keeps_the_encoding_invariants() {
        let mut storage = TensorDigest::with_config(&[4], RankKnotConfig::default());
        for index in 0..5_000 {
            let value = (index % 331) as f32;
            storage
                .update(&[value, -value, 3.0, f32::INFINITY])
                .unwrap();
        }
        let merged = storage.merge_all();
        assert!(merged.row_buffer.is_empty());
        let state = &merged.states[0];
        assert_eq!(merged.sample_count, 20_000);
        assert_eq!(count_total(state), 20_000);
        assert_eq!(merged.observation_weight(0), 20_000);
        let active = (0..RANK_KNOT_K)
            .filter(|&index| state.counts[index] != 0)
            .collect::<Vec<_>>();
        assert!(active.windows(2).all(|pair| {
            state.values[pair[0]]
                .total_cmp(&state.values[pair[1]])
                .is_le()
        }));
        for &index in &active {
            if !state.values[index].is_finite() {
                assert_ne!(state.pure_mask & (1_u32 << index), 0);
            }
        }
        assert_eq!(state.min, -330.0);
        assert_eq!(state.max, f32::INFINITY);
    }

    #[test]
    fn reshape_keeps_pending_rows_until_a_later_flush() {
        let mut storage =
            TensorDigest::<f32>::with_config(&[2, 3], RankKnotConfig { buffer_capacity: 8 });
        let sample = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        storage.update(&sample).unwrap();
        assert_eq!(storage.n_buffered, 1);
        assert!((0..6).all(|i| storage.observation_weight(i) == 0));
        let pending = storage.row_buffer.clone();

        storage.reshape(&[3, 2]).unwrap();
        assert_eq!(storage.layout.input_shape(), &[3, 2]);
        assert_eq!(storage.n_buffered, 1);
        assert_eq!(storage.row_buffer, pending);
        assert!((0..6).all(|i| storage.observation_weight(i) == 0));

        let mut blocked = TensorDigest::<f32>::with_layout(
            BlockLayout::new(&[2, 8], crate::BlockConfig::block_size(4, -1)).unwrap(),
            RankKnotConfig { buffer_capacity: 8 },
        );
        let pooled: Vec<f32> = (0..16).map(|value| value as f32).collect();
        blocked.update(&pooled).unwrap();
        assert_eq!(blocked.n_buffered, 1);
        let pooled_pending = blocked.row_buffer.clone();
        let weights: Vec<u64> = (0..4).map(|i| blocked.observation_weight(i)).collect();
        blocked.reshape(&[4, 4]).unwrap();
        assert_eq!(blocked.layout.input_shape(), &[4, 4]);
        assert_eq!(blocked.layout.shape(), &[4, 1]);
        assert_eq!(blocked.n_buffered, 1);
        assert_eq!(blocked.row_buffer, pooled_pending);
        assert_eq!(
            (0..4)
                .map(|i| blocked.observation_weight(i))
                .collect::<Vec<_>>(),
            weights
        );

        let error = blocked.reshape(&[8, 2]).unwrap_err();
        assert!(error.is_incompatible_layout());
        assert_eq!(blocked.layout.input_shape(), &[4, 4]);
        assert_eq!(blocked.n_buffered, 1);
        assert_eq!(blocked.row_buffer, pooled_pending);
        assert_eq!(
            (0..4)
                .map(|i| blocked.observation_weight(i))
                .collect::<Vec<_>>(),
            weights
        );
    }

    #[test]
    fn apply_layout_permutes_summaries_without_moving_pending_rows() {
        let mut storage =
            TensorDigest::<f32>::with_config(&[4], RankKnotConfig { buffer_capacity: 4 });
        storage.update(&[1.0, 2.0, 3.0, 4.0]).unwrap();
        let pending = storage.row_buffer.clone();
        let buffered = storage.n_buffered;
        for block in 0..4 {
            storage.states[block].counts[0] = block as u32 + 1;
            storage.states[block].min = block as f32;
            storage.states[block].max = block as f32 + 10.0;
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
            (0..4)
                .map(|i| storage.observation_weight(i))
                .collect::<Vec<_>>(),
            vec![4, 2, 3, 1]
        );
        assert_eq!(
            storage
                .states
                .iter()
                .map(|state| state.min)
                .collect::<Vec<_>>(),
            vec![3.0, 1.0, 2.0, 0.0]
        );
        assert_eq!(
            storage
                .states
                .iter()
                .map(|state| state.max)
                .collect::<Vec<_>>(),
            vec![13.0, 11.0, 12.0, 10.0]
        );
        assert_eq!(storage.layout.input_shape(), &[2, 2]);
    }

    #[test]
    fn overflowing_counts_are_halved_without_dropping_knots() {
        let mut storage =
            TensorDigest::<f32>::with_config(&[1], RankKnotConfig { buffer_capacity: 0 });
        let state = &mut storage.states[0];
        state.values[0] = 1.0;
        state.values[1] = 2.0;
        state.counts[0] = u32::MAX;
        state.counts[1] = 1;
        state.pure_mask = 0b11;
        state.min = 1.0;
        state.max = 2.0;
        storage.update(&[1.0]).unwrap();

        let state = &storage.states[0];
        assert_eq!(state.counts[0], (u32::MAX / 2) + 1);
        assert_eq!(state.counts[1], 1);
        assert_eq!(storage.observation_weight(0), u64::from(u32::MAX) + 2);
        assert!(count_total(state) <= storage.observation_weight(0));

        // The halved state is rescaled on the next merge, so new data is not overweighted.
        storage.update(&[2.0]).unwrap();
        let state = &storage.states[0];
        assert_eq!(state.counts[0], u32::MAX);
        assert_eq!(state.counts[1], 2);
        assert!(count_total(state) <= storage.observation_weight(0));
        let bytes = storage.to_bytes().unwrap();
        let restored = TensorDigest::<f32>::from_bytes(&bytes).unwrap();
        assert!(restored.row_buffer.is_empty());
    }

    #[test]
    fn encoded_state_invariants_hold() {
        let mut storage = TensorDigest::with_config(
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
        let state = &storage.states[0];
        assert_eq!(count_total(state), 2_003);
        assert_eq!(storage.observation_weight(0), 2_003);
        let active = (0..RANK_KNOT_K)
            .filter(|&index| state.counts[index] != 0)
            .collect::<Vec<_>>();
        assert!(active.windows(2).all(|pair| {
            state.values[pair[0]]
                .total_cmp(&state.values[pair[1]])
                .is_le()
        }));
        for &index in &active {
            if !state.values[index].is_finite() {
                assert_ne!(state.pure_mask & (1_u32 << index), 0);
            }
        }
    }
}
