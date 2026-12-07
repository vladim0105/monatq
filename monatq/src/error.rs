//! Error type shared by every fallible operation in this crate.

/// A fallible monatq operation.
pub type Result<T> = std::result::Result<T, Error>;

/// Everything a public monatq call can refuse to do.
///
/// Read-only queries and transforms require buffered rows to be flushed first via
/// [`TensorDigest::flush`](crate::TensorDigest::flush), failing with [`Self::Unflushed`]
/// otherwise so `&self` calls never silently clone or mutate digest state.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    /// A read-only query or transform was called while buffered samples were still pending.
    #[error("digest has {pending_rows} unflushed buffered row(s); call flush() first")]
    Unflushed {
        /// Number of buffered tensor rows waiting to be flushed.
        pending_rows: usize,
    },

    /// A tensor sample did not match the digest's element count.
    #[error("tensor sample has {actual} elements but this digest tracks {expected}")]
    ShapeMismatch {
        /// Expected number of elements.
        expected: usize,
        /// Actual number of elements provided.
        actual: usize,
    },

    /// A tensor sample contained an unsupported value (such as NaN).
    #[error("invalid tensor input: {reason}")]
    InvalidInput {
        /// Explanation of why the input was rejected.
        reason: &'static str,
    },

    /// A flat atomic-block index was outside the compact digest geometry.
    #[error("block index {index} is out of bounds for {numel} atomic blocks")]
    IndexOutOfBounds {
        /// Out-of-bounds block index supplied by the caller.
        index: usize,
        /// Total number of atomic blocks in the digest.
        numel: usize,
    },

    /// A configuration value was rejected at construction time.
    #[error("invalid configuration for {parameter}: {message}")]
    InvalidConfig {
        /// Name of the rejected configuration parameter.
        parameter: &'static str,
        /// Explanation of why the value was rejected.
        message: &'static str,
    },

    /// Reshape or remap cannot move this digest onto the requested layout.
    ///
    /// Pooled observations cannot be separated again, and blocks that are still
    /// tracked separately are not combined, because either change would discard state.
    #[error("cannot {operation} this digest: {reason}")]
    IncompatibleLayout {
        /// Name of the layout operation that failed.
        operation: &'static str,
        /// Explanation of why the layouts are incompatible.
        reason: &'static str,
    },

    /// The bytes offered to a loader are not a valid snapshot.
    ///
    /// Covers a foreign or corrupt payload, an encoding the running build cannot decode, and
    /// state that violates a digest invariant. Distinct from [`Self::Io`]: the bytes were
    /// read successfully, they just do not describe a digest this build can trust.
    #[error("invalid snapshot: {0}")]
    InvalidSnapshot(String),

    /// Reading or writing a snapshot file failed, or the visualizer server failed.
    ///
    /// The underlying cause is available through [`std::error::Error::source`]; this message
    /// deliberately does not repeat it.
    #[error("snapshot or file access failed")]
    Io(#[from] std::io::Error),
}

impl Error {
    /// The underlying [`std::io::ErrorKind`], if this is a genuine I/O failure.
    ///
    /// Returns `None` for a malformed snapshot, which is [`Self::InvalidSnapshot`] rather
    /// than an I/O error.
    pub fn io_kind(&self) -> Option<std::io::ErrorKind> {
        match self {
            Self::Io(error) => Some(error.kind()),
            _ => None,
        }
    }

    /// True when a read-only call was rejected because buffered rows have not been flushed.
    pub fn is_unflushed(&self) -> bool {
        matches!(self, Self::Unflushed { .. })
    }

    /// True when the offered bytes were readable but are not a usable snapshot.
    pub fn is_invalid_snapshot(&self) -> bool {
        matches!(self, Self::InvalidSnapshot(_))
    }

    /// True when reshape or remap refused the layout because it would split or merge blocks.
    pub fn is_incompatible_layout(&self) -> bool {
        matches!(self, Self::IncompatibleLayout { .. })
    }

    /// True when a tensor sample contained an unsupported value such as NaN.
    pub fn is_invalid_input(&self) -> bool {
        matches!(self, Self::InvalidInput { .. })
    }
}

/// Allows callers with `io::Result`-shaped APIs, including the Python bindings, to keep
/// treating monatq failures as I/O errors without matching on every variant.
impl From<Error> for std::io::Error {
    fn from(error: Error) -> Self {
        match error {
            Error::Io(inner) => inner,
            other @ Error::InvalidSnapshot(_) => {
                std::io::Error::new(std::io::ErrorKind::InvalidData, other.to_string())
            }
            other => std::io::Error::new(std::io::ErrorKind::InvalidInput, other.to_string()),
        }
    }
}

/// Validate a flat atomic-block index.
pub(crate) fn check_index(index: usize, numel: usize) -> Result<()> {
    if index < numel {
        Ok(())
    } else {
        Err(Error::IndexOutOfBounds { index, numel })
    }
}

/// Validate the element count of an incoming tensor sample.
pub(crate) fn check_sample_len(actual: usize, expected: usize) -> Result<()> {
    if actual == expected {
        Ok(())
    } else {
        Err(Error::ShapeMismatch { expected, actual })
    }
}
