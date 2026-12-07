# Changelog

Notable changes to `monatq` are documented in this file.

## [Unreleased]

### Added

- **Reshape and remap.** `TensorDigest::reshape` changes the shape accepted by `update` without flushing or recompressing. `remap` changes that shape and the block grouping together. Elementwise digests accept any shape with the same element count. A blocked digest moves only when every block still covers the same elements. Splitting a pooled block, or merging blocks that are still separate, returns `Error::IncompatibleLayout` and leaves the digest unchanged. Pending rows stay in flat element order. Python: `digest.reshape(shape)` and `digest.remap(shape, blocks=None)`, both raising `ValueError`.
- **Permute.** `TensorDigest::permute(axes)` reorders the tensor axes like numpy's `transpose(axes)` or torch's `permute`. Unlike `reshape` and `remap`, it moves elements: every element's summary and any rows still waiting to be compressed move with it, and nothing is flushed or recompressed. A block grouping follows its axis, so blocked digests are never rejected. `axes` must name every axis once (negative axes allowed); otherwise `Error::InvalidConfig` is returned and the digest is unchanged. Python: `digest.permute(axes)`, raising `ValueError`.
- **Digest merging, layout coarsening, multi-axis reduction, graph-rewrite ops, quantization queries, and read-only (`&self`) queries.**
  - `TensorDigest::merge(&other)` merges another digest of the same element count into `self` in parallel, accepting identical layouts, equivalent partitions, or any finer-into-coarser block refinement (rejecting splits with `Error::IncompatibleLayout`). Also exposed in Python as `digest.merge(other)`.
  - `TensorDigest::coarsen(blocks)` returns a new digest with the same tensor shape and a coarser (or equivalent) `BlockConfig` by pooling blocks in parallel. Also exposed in Python as `digest.coarsen(blocks)`.
  - `TensorDigest::update_batch(&data)` ingests contiguous batches of `N * numel()` samples, compressing full buffer-sized chunks directly without copying into `row_buffer`.
  - `TensorDigest::merge_axis(axis)` and `TensorDigest::merge_axes(axes)` pool blocks along one or multiple signed axes of `block_shape` in a single pass. Also exposed in Python as `digest.merge_axes(axes)`.
  - `TensorDigest::slice(axis, range)`, `TensorDigest::split(axis, sizes)`, and `TensorDigest::concat(digests, axis)` perform exact (zero-recompression) axis slicing, splitting, and concatenation while preserving compatible block layouts. Also exposed in Python.
  - `TensorDigest::cdf(x)`, `TensorDigest::cell_cdf(idx, xs)`, `TensorDigest::abs_quantile(q)`, `TensorDigest::cell_abs_quantile(idx, q)`, and `TensorDigest::quantization_mse(scales, zero_points, qmin, qmax)` estimate empirical CDFs, symmetric clipping thresholds `P(|X| <= t) = q`, and per-block uniform affine quantization MSE directly from stored knots. Also exposed in Python.
  - `TensorDigest::quantile_into(q, out)` writes block quantiles directly into a caller-provided slice without allocating.
  - `TensorDigest::cell_knots(idx)` and `monatq::Knot` export a block's active weighted support `(value, count, pure)` in ascending order.
  - All read-only query, transform, and serialization methods (`quantile`, `quantiles`, `cdf`, `abs_quantile`, `quantization_mse`, `min`, `max`, `analyze`, `coarsen`, `merge_axis`, `merge_axes`, `merge_all`, `without_zeros`, `slice`, `split`, `concat`, `to_bytes`, `save`, `visualize`) now take `&self` and require buffered rows to be flushed first via `flush()` (returning `Error::Unflushed` otherwise, `RuntimeError` in Python), enabling zero-clone lock-free concurrent queries across threads via `Arc<TensorDigest<T>>`. Added `is_flushed()`.

### Breaking changes

- **Removed `TDigest` kernel and kernel generic parameter.** RankKnot is now the sole quantile summary backend:
  - Removed `TDigest`, `TDigestConfig`, `DigestKernel`, `RankKnot` marker, `Error::Unsupported`, and `AnyTensorDigest::kernel_name`.
  - Simplified `TensorDigest<T, K = RankKnot>` to `TensorDigest<T>`, `AnyTensorDigest` variants to `F32` / `I32`, and removed unnecessary `serde` bounds from `to_bytes` / `save` / `from_bytes` / `load`.
  - Made `merge_all`, `analyze`, and `without_zeros` infallible (returning `Self` / `Vec<Distribution>` directly instead of `Result`).
  - Removed unused `min_sentinel`, `max_sentinel`, `is_nonzero`, and `PartialOrd` bound from `TensorValue`.
  - Python: removed `kernel` and `compression` parameters and the `digest.kernel` property from `TensorDigest`.

### Changed

- **RankKnot heavy-atom knot reallocation and outer-tail interpolation.** Pure atoms carrying more than one slot's share of finite mass (such as 95%-zero ReLU spikes) receive dedicated singleton knots and redistribute the remaining knot budget proportionally across non-heavy segments with tail-aware spacing. Mixed outer knots now interpolate toward the exact stored `min`/`max` extrema instead of plateauing at the outermost knot mean. On `backend_accuracy`, `95%-zero-activations` mean/max rank error drops by 17×/12.5× and `50%-zeros` max error drops by 20×.
- **RankKnot throughput optimizations.** Elementwise flushes transpose 64-position L1 tiles and sort 16-element batches with a branchless sorting network; compression uses precomputed arcsine targets, a singleton representative fast path, slice-backed coalescing, and a `u32` count fast path; `quantiles` evaluates all probabilities in a single parallel pass per state; `without_zeros` and wide merges (`>= 256` blocks) run in parallel with Rayon. Update throughput improves by ~30–34% and query throughput by ~20%.
- **RankKnot memory reduction and zero-allocation flush.** Shrunk `RankKnotState::pure_mask` from `u64` to `u32` (272 B → 268 B per block), replaced the dense per-block `u64` weight vector (8 B/block) with a sparse overflow table for `u32::MAX`-halved blocks, made `row_buffer` lazily allocated on the first buffered `update` (0 bytes for loaded snapshots, merges, and filtered digests), and moved default flush scratch (16-row L1 transpose tile and 48-entry merge buffer) onto the stack so `flush()` performs zero heap allocations. Per-block state drops universally from 280 B to 268 B; 32-position `backend_accuracy` live/peak heap drops uniformly from 11,024 B / 11,856 B to **10,640 B / 10,640 B** (peak equals live), 1-position peak heap drops from 1,192 B to **348 B**, and merged digest live heap drops from 360 B to **284 B**. Snapshot format bumps to version 8.

### Fixed

- **RankKnot `without_zeros` weights.** `without_zeros` now updates per-block observation weights to the surviving nonzero population instead of retaining the pre-filtered weights, so subsequent `merge_all`, `update`, and `total_weight` calls are unbiased.
- **RankKnot NaN input rejection.** `update` now rejects `NaN` samples immediately with `Error::InvalidInput` (`ValueError` in Python) without mutating digest state, instead of panicking later inside Rayon during `flush`.
- **RankKnot snapshot validation.** Loading now rejects snapshots with `NaN` extrema, non-contiguous active knots, extrema that do not bound active knots, non-finite knots missing purity bits, or stray purity bits.

## [0.4.1]

### Changed

- **RankKnot can merge tensors of a million elements or more.** 0.4.0 reserved 32 knots × 16 bytes of scratch per selected block before sorting: **512 MB at 1 million elements, 5.12 GB at 10 million**. `merge_cells`, `merge_channels`, and `merge_all` now reuse one **32 KiB** buffer (15,625× less scratch at 1 million elements). More than 64 blocks go through a 64-way tree, four recompressions at 1 million elements. Extrema and population totals stay exact; quantiles on those wider merges can differ from 0.4.0.

## [0.4.0]

### Added

- **Blockwise tracking.** A digest can pool all values in each 1D group along one axis into a single shared distribution, instead of tracking every element independently. Memory scales with the number of blocks rather than the number of elements.

  ```rust
  use monatq::{BlockConfig, TensorDigest};

  // 16 blocks of 256 values per row of a [4096, 4096] weight matrix.
  let digest = TensorDigest::<f32>::with_blocks(&[4096, 4096], BlockConfig::block_size(256, -1))?;
  assert_eq!(digest.shape(), &[4096, 4096]);     // what update() accepts
  assert_eq!(digest.block_shape(), &[4096, 16]); // what queries return
  ```

  - `BlockConfig` is an enum: `Elementwise` (the default), `Size { size, axis }` for fixed-width groups with a short final group, and `Count { count, axis }` for balanced groups clamped to the axis length. The `BlockConfig::elementwise()`, `BlockConfig::block_size(size, axis)` and `BlockConfig::blocks_per_axis(count, axis)` constructors build them. Size and count must be positive. Axes may be negative (`-1` is the last axis).
  - `TensorDigest::with_blocks` and `TensorDigest::with_block_config` construct blocked digests.
  - New accessors: `block_shape`, `block_count`, and `block_config`. `block_config` returns the resolved grouping, with a nonnegative axis and, in count mode, the effective count. `AnyTensorDigest` gains `block_shape`.
  - Python: `TensorDigest(..., blocks=BlockConfig(block_size=... | blocks_per_axis=..., axis=...))`, the `block_size=` / `blocks_per_axis=` shorthands with optional `block_axis=`, and the read-only `block_shape`, `block_count` and `block_config` properties. `block_config` is `None` for elementwise digests. `BlockConfig` supports `==` and has a readable `repr`.
- `buffer_capacity = 0` is accepted by both kernels and compresses every sample immediately without a buffer. In 0.3.0, Rust panicked and Python raised `ValueError`.
- `TDigestConfig` gains `buffer_capacity: Option<usize>`; `None` keeps the previous `2 × compression`. Python accepts `buffer_capacity` for `kernel="tdigest"`.

### Breaking changes

- **Query results, indices, and merges are per block.** `shape()` and `numel()` keep their 0.3.0 meaning, the tensor accepted by `update`. But for a blocked digest, `quantile`, `quantiles`, `analyze`, `min`, and `max` return `block_count()` values in `block_shape()` row-major order, not `numel()` values. `cell_quantiles`, `total_weight`, `cell_min`, `cell_max`, and `merge_cells` take **block indices**, and `merge_channels` counts channels in the block grid. Code that sizes or reshapes query output from `shape()`/`numel()` must use `block_shape()`/`block_count()` for blocked digests. Elementwise digests (every existing constructor) are unaffected, since both shapes are equal.
- **The `QuantileSpine` kernel is removed**, along with `QuantileSpineConfig`, `SpineLink`, and `SpineRegime`. Use `RankKnot` (the default) or `TDigest`.
- **Snapshots from 0.3.0 and earlier can no longer be loaded.** RankKnot snapshots move to format version 7 and TDigest snapshots now begin with their own kernel tag and format version, so both record the block layout. Older snapshots are rejected with `Error::InvalidSnapshot`; regenerate them. TDigest snapshots no longer contain the ingestion row buffer, so they are smaller.
- `TDigestConfig` has a new public field, so struct literals must add it or use `..Default::default()`: `TDigestConfig { compression: 100, ..Default::default() }`.
- `buffer_capacity` now counts new values each block collects before compression, rather than buffered tensor rows. The digest buffers `ceil(buffer_capacity / block_len)` rows, so elementwise digests behave exactly as before.
- `Error::IndexOutOfBounds` now reports a block index; its message reads "block index … is out of bounds for … atomic blocks".

### Changed

- **RankKnot stores exact observation counts per knot** instead of 16-bit probability masses normalized to 65,535. Rounding onto that grid discarded any update smaller than half a step, so with small buffers or long streams the summary partly stopped learning: at 10 million samples, 0.3.0's default had about 8× its 100,000-sample error, and `buffer_capacity: 0` reached about 6% mean rank error. Merging is now exact integer addition, and accuracy no longer depends on `buffer_capacity` or stream length. Per-block state grows from 208 to 272 bytes, and updates are about 18% faster at the same buffer size.
- RankKnot's default `buffer_capacity` drops from 256 to 16. With exact counts this costs no accuracy. Each block uses about 344 bytes instead of about 1,240, so elementwise digests use about 3.6× less memory. Compressing more often slows updates; pass `RankKnotConfig { buffer_capacity: 256 }` for more throughput. `buffer_capacity` is not stored in snapshots, so loaded digests also use the new default.
- `total_weight` counts the observations pooled into a block. For elementwise digests it still equals the number of samples.
- Merges weight each source block by its observation count, so unequal-sized blocks contribute in proportion to their populations. A merged RankKnot digest continues ingesting with that combined weight; in 0.3.0 it used `sample_count × selected positions`, which is the same number for elementwise digests.
- TDigest `merge_all` merges every block in a single pass instead of going channel by channel, so results can differ slightly in the last digits from 0.3.0.

## [0.3.0]

### Breaking changes

- `RankKnot` replaces `TDigest` as the default `TensorDigest` kernel. `TDigest` remains fully supported through explicit kernel selection.
- Rust construction now separates the default constructor from kernel-specific configuration:

  ```rust
  // 0.2.2: TDigest with compression 100
  let digest = TensorDigest::<f32>::new(&[3, 4], 100);

  // 0.3.0: RankKnot with its default configuration
  let digest = TensorDigest::<f32>::new(&[3, 4]);

  // 0.3.0: explicitly retain TDigest with custom compression
  use monatq::{TDigest, TDigestConfig, TensorDigest};

  let digest = TensorDigest::<f32, TDigest>::with_config(
      &[3, 4],
      TDigestConfig { compression: 100 },
  );
  ```

  `with_config` also accepts `RankKnotConfig { buffer_capacity: ... }` for a `RankKnot` digest.

- Operations that can reject input now return `monatq::Result`: `update`, `total_weight`, `cell_quantiles`, `analyze`, `merge_cells`, `merge_channels`, `merge_all`, and `without_zeros`. Serialization, loading, and visualization now return `monatq::Result` instead of `std::io::Result`.

  ```rust
  // 0.2.2
  digest.update(&sample);
  let merged = digest.merge_all();

  // 0.3.0
  digest.update(&sample)?;
  let merged = digest.merge_all()?;
  ```

  Operations with no failure mode remain infallible: `quantile`, `quantiles`, `flush`, `numel`, and `shape`.

### Errors

- Added the public `monatq::Error` and `monatq::Result<T>` types.
- Errors are classified as `Unsupported`, `ShapeMismatch`, `IndexOutOfBounds`, `InvalidConfig`, `InvalidSnapshot`, or `Io`, replacing panics and undifferentiated I/O errors where applicable.

### Distribution analysis

- Distribution classification is now shared across kernels, so RankKnot and TDigest expose the same classifications.
- `Distribution::BiNormal` identifies a symmetric mixture of two Gaussian components. This variant also existed in 0.2.2; exhaustive matches must continue to handle it along with `Unknown`.

### Python

- `TensorDigest` now defaults to `kernel="rankknot"`. Select the previous backend explicitly with `kernel="tdigest"`.
- Arguments after `shape` are keyword-only.

  ```python
  # 0.2.2
  digest = TensorDigest([3, 4], 100)

  # 0.3.0: default RankKnot
  digest = TensorDigest([3, 4])

  # 0.3.0: explicitly retain TDigest
  digest = TensorDigest(
      [3, 4],
      kernel="tdigest",
      compression=100,
  )

  # Tune RankKnot
  digest = TensorDigest([3, 4], buffer_capacity=512)
  ```

- `compression` is accepted only with `kernel="tdigest"`; `buffer_capacity` is accepted only with `kernel="rankknot"`. Invalid combinations raise `ValueError`.
- Added the read-only `kernel` property.
- Rust errors are translated to catchable Python exceptions, including `ValueError`, `IndexError`, `NotImplementedError`, and `IOError`.

### Snapshots

The Rust generic default is now RankKnot. To load a current-format TDigest snapshot with the typed loader, name its kernel explicitly:

```rust
use monatq::{TDigest, TensorDigest};

let digest = TensorDigest::<f32, TDigest>::load(path)?;
```

Alternatively, use `monatq::load` or `monatq::from_bytes` to detect both the kernel and element type. Python `TensorDigest.load` and `TensorDigest.from_bytes` detect these automatically.
