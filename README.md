# monatq

**Monakhov Tensor Quantiles** - approximate quantile tracking for tensors.

`monatq` provides a `TensorDigest<T>` container backed by the compact RankKnot streaming rank summary. Each position retains a fixed-size flat summary layout, and updates are parallelised element-wise via Rayon.

## Use Cases

- **Model interpretability** - feed activation or weight tensors through a forward pass and query per-position quantiles to understand how individual neurons or channels behave across inputs.
- **Quantization & pruning** - characterise the value distribution at each position to inform bit-width selection, clipping ranges, or sparsity thresholds without storing all observations in memory.

![monatq visualizer](https://raw.githubusercontent.com/vladim0105/monatq/master/example.png)

## Python

See [monatq-py/README.md](https://github.com/vladim0105/monatq/blob/master/monatq-py/README.md) for the Python bindings, including installation and usage with NumPy and PyTorch.

## Rust

```bash
cargo add monatq
```

### Usage

```rust
use monatq::TensorDigest;

// Track a [3, 4] tensor (12 elements) with the default kernel (RankKnot).
let mut digest = TensorDigest::<f32>::new(&[3, 4]);

// Feed samples (row-major flat slices). `update` rejects a sample whose length
// does not match the tensor, leaving the digest untouched.
for sample in my_tensor_samples {
    digest.update(&sample)?;
}

// Query the per-element median
let medians: Vec<f32> = digest.quantile(0.5);

// Query multiple quantiles at once
let [p10, p50, p90] = digest.quantiles(&[0.1, 0.5, 0.9])[..] else { panic!() };

// Classify the distribution shape at each position
let distributions = digest.analyze();
```

### Blockwise tracking for quantization

Blockwise tracking pools all values in each group into one shared distribution instead of
keeping independent statistics for every tensor element. Blocks are **1D groups along one
selected axis**, independently for each combination of the other coordinates—not square
or 2D tiles. Groups never cross the other axes.

Choose the grouping explicitly with `BlockConfig`:

- `BlockConfig::block_size(size, axis)`: fixed-width groups, matching common blockwise
  quantization geometry. Size must be positive. A short final group holds the remainder:
  129 values with size 8 gives 16 groups of 8 and one of 1. No padding enters statistics.
- `BlockConfig::blocks_per_axis(count, axis)`: balanced groups. Splitting 129 values into
  16 blocks gives one of 9 and 15 of 8. Count must be positive; **1 pools the entire axis**,
  and counts are clamped to the axis length. Larger groups come first.
- `BlockConfig::Elementwise` (the default, also `BlockConfig::elementwise()`): every element
  is its own block. This is what `new` and `with_config` use.

`BlockConfig` is an enum, so these are also written `BlockConfig::Size { size, axis }` and
`BlockConfig::Count { count, axis }`. Zero is rejected in both modes.
Both Rust and Python accept signed axes: `-1` is the last axis, `-2` the penultimate.
Axes are resolved against the input shape; out-of-range axes are rejected.

For weights shaped `[out_features, in_features]`, grouping along the last axis keeps each
output channel independent. Values are **not averaged** before ingestion: outliers and
repeated values contribute to the shared distribution. Tracking memory scales with the
number of groups rather than the number of original elements; the input tensor itself is
unchanged. Quantile results are compact, with one result per group rather than a broadcast
copy for every input element.

```rust
use monatq::{BlockConfig, TensorDigest};

// 16 blocks per output row, each pooling 256 weights.
let mut digest = TensorDigest::<f32>::with_blocks(
    &[4096, 4096], BlockConfig::block_size(256, -1),
)?;
assert_eq!(digest.shape(), &[4096, 4096]); // update() accepts the original tensor
assert_eq!(digest.block_shape(), &[4096, 16]); // query results follow the block grid
```

Use `with_block_config(shape, kernel_config, blocks)` to tune the kernel too.
`shape()` and `numel()` always describe the tensor accepted by `update`, exactly as passed
at construction. Blocks are the atomic unit of everything else: `block_shape()` describes
the block grid and `block_count()` gives its total number of blocks. Quantile and analysis
results have `block_count()` entries in `block_shape()` row-major order. For an elementwise
digest the two shapes are equal. Cell queries, `total_weight(idx)`, and merge selections all use flat
**block indices**, never original element indices. `total_weight` counts a block's pooled
observations.

Block settings survive snapshot round-trips. Merging combines whole blocks using
their observation counts, including unequal-sized blocks. The visualizer displays the block
grid directly. Elementwise tracking is simply the special case of one-element blocks.

`block_config()` returns the grouping in resolved form: the axis as a nonnegative index,
and in count mode the effective count after clamping. A size is reported as requested. In
either mode the effective number of groups along the axis is `block_shape()[axis]`:

```rust
use monatq::{BlockConfig, TensorDigest};

let digest = TensorDigest::<f32>::with_blocks(&[2, 5], BlockConfig::blocks_per_axis(99, -1))?;
assert_eq!(digest.block_config(), BlockConfig::Count { count: 5, axis: 1 });
```

`reshape` keeps the current grouping and changes only the tensor shape `update` accepts.
`remap` changes the shape and the grouping together. Both leave every block's summary and
any still-buffered rows where they are; nothing is flushed or recompressed. An elementwise
digest accepts any shape with the same element count. A blocked digest moves only when the
new layout is the same partition of flat indices. A layout that would split a pooled block
or merge blocks that are still separate returns `Error::IncompatibleLayout` and leaves the
digest unchanged. A target whose grouping axis does not exist is `Error::InvalidConfig`.

```rust
let mut digest = TensorDigest::<f32>::new(&[2, 3]);
digest.update(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0])?;
digest.reshape(&[6])?;
digest.remap(&[3, 2], BlockConfig::Elementwise)?;
```

`permute` reorders the axes, like numpy's `transpose(axes)` or torch's `permute(*dims)`:
axis `i` of the new shape is axis `axes[i]` of the old one, and negative axes count from the
end. Unlike `reshape`, it moves elements, so each element's summary and any still-buffered
rows travel with it. A block grouping follows its axis, so a blocked digest is never
rejected and `block_shape` is permuted the same way as the tensor shape. Axes that are not a
permutation of every axis return `Error::InvalidConfig` and leave the digest unchanged.

```rust
let mut digest = TensorDigest::<f32>::new(&[2, 3]);
digest.update(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0])?;
digest.permute(&[1, 0])?; // shape [3, 2]; the next update takes a [3, 2] tensor
```

The snapshot format now records the grouping mode. Snapshots written by monatq 0.3.0 or
earlier must be regenerated; incompatible versions are rejected explicitly.

### Buffering and memory

`RankKnotConfig` accepts `buffer_capacity`: the number of new values each block collects before
it is compressed. The digest buffers `ceil(buffer_capacity / block_len)` whole tensor rows,
so with one-element blocks it is simply the number of buffered samples. When one sample
already fills a block, or `buffer_capacity` is `0`, samples are compressed immediately and
no buffer is allocated. Larger values batch more work per compression; `0` uses the least
memory. The default is 16, keeping the buffer (64 bytes per block) well below the 268-byte
summary state. Accuracy does not depend on `buffer_capacity`, so this is purely a
memory-versus-throughput setting.

Total memory is approximately

```text
block_count × (276 + 4 × buffer_capacity) bytes
```

where `block_count ≈ numel / block_len` and the buffer term is zero when no buffer is
allocated. This excludes the caller's input tensor and per-worker scratch. For a
`[128256, 4096]` embedding, elementwise tracking with the default buffer needs about 179 GB;
blocks of 8 need about 22 GB (18 GB with `buffer_capacity: 0`); blocks of 256 need about
0.56 GB.

```rust
use monatq::{BlockConfig, RankKnotConfig, TensorDigest};

let mut digest = TensorDigest::<f32>::with_block_config(
    &[128256, 4096],
    RankKnotConfig { buffer_capacity: 0 },
    BlockConfig::block_size(8, -1),
)?;
```

### RankKnot summary

RankKnot is a compact streaming rank summary designed for tensors with many independently
tracked positions. For each position it retains at most 32 `f32` knots, a 32-bit
observation count per knot, a mask for retained exact repeated-value intervals, and exact minimum
and maximum sidecars. The knot summary occupies **268 bytes per position**, plus an 8-byte
observation counter. Updates are buffered until each position has 16 new values, and positions
are compressed independently in parallel with Rayon.

Supported element types are `f32` and `i32`. `i32` values are summarised at `f32` resolution,
so integer magnitudes above 2^24 round to the nearest representable value.

See the [RankKnot algorithm specification](https://github.com/vladim0105/monatq/blob/master/docs/rankknot.md)
for the algorithm, invariants, complexity, and limitations.

### Errors

Fallible calls return `monatq::Result<T>`. Queries and transforms that cannot fail —
`quantile`, `quantiles`, `cdf`, `flush`, `merge_all`, `analyze`, `without_zeros`,
`block_count`, `shape` — stay infallible, so they need no `?`.

```rust
use monatq::{Error, TensorDigest};

let mut digest = TensorDigest::<f32>::new(&[3, 4]);

match digest.update(&[1.0, 2.0]) {
    Ok(()) => { /* ... */ }
    // Samples must match the tensor's element count.
    Err(error @ Error::ShapeMismatch { .. }) => eprintln!("{error}"),
    Err(error) => return Err(error),
}
```

`Error` also distinguishes `InvalidSnapshot` (the bytes were read fine but do not
describe a usable digest) from `Io` (the file or device failed), and carries
`ShapeMismatch`, `InvalidInput`, `IndexOutOfBounds`, `InvalidConfig`, and `IncompatibleLayout`.

NaN samples are rejected immediately by `update` / `update_batch` with `Error::InvalidInput`,
leaving the digest untouched.

### Snapshots

```rust
use monatq::TensorDigest;

let mut digest = TensorDigest::<f32>::new(&[3, 4]);
// ... update the digest ...

// Serialize to memory and restore with a known kernel and element type.
let bytes = digest.to_bytes()?;
let restored = TensorDigest::<f32>::from_bytes(&bytes)?;

// Or detect the element type from the snapshot itself.
let restored_any = monatq::from_bytes(&bytes)?;
println!("dtype: {}", restored_any.dtype_name());
```

`to_bytes` uses the same zstd-compressed bincode snapshot format as `save`, so file and
in-memory snapshots are interchangeable. Snapshots are self-describing: `monatq::from_bytes`
and `monatq::load` return an `AnyTensorDigest` identifying the element type, while the typed
loaders validate the stored type and format version. Older snapshot formats are rejected;
regenerate existing snapshots. Snapshots contain summary state, not ingestion workspace.

## Features

- **Parallel updates** - element-wise compression runs in parallel via Rayon
- **Compact RankKnot summary** - 268 B per-position quantile state making per-element tracking practical at tensor scale
- **Distribution analysis** - classify each position as Normal, Uniform, Laplace, or LogNormal by fitting an empirical quantile profile
- **Snapshots** - zstd-compressed bincode snapshots via file-based `save` / `load` or in-memory `to_bytes` / `from_bytes`, versioned and validated on load
- **Typed errors** - fallible calls return `monatq::Result`; infallible ones stay infallible
- **Visualisation** - built-in HTTP server (`digest.visualize()`) for browser-based inspection of a tensor

## License

Apache-2.0 - see [LICENSE](LICENSE).
