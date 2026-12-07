mod block;
#[doc(hidden)]
pub mod dev_support;
pub mod distribution;
mod error;
mod kernels;
#[cfg(feature = "visualize")]
mod server;
mod tensor_digest;
pub mod tensor_value;

pub use block::BlockConfig;
pub use distribution::Distribution;
pub use error::{Error, Result};
pub use kernels::{Knot, RankKnotConfig};
pub use tensor_digest::TensorDigest;
pub use tensor_value::TensorValue;

/// A loaded digest whose element type was determined from its snapshot.
pub enum AnyTensorDigest {
    RankKnotF32(TensorDigest<f32>),
    RankKnotI32(TensorDigest<i32>),
}

/// Reports what was detected, so a mis-detected snapshot names itself in a test failure.
impl std::fmt::Debug for AnyTensorDigest {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("AnyTensorDigest")
            .field("kernel", &self.kernel_name())
            .field("dtype", &self.dtype_name())
            .field("shape", &self.shape())
            .finish()
    }
}

impl AnyTensorDigest {
    /// Name of the kernel that wrote this snapshot.
    pub fn kernel_name(&self) -> &'static str {
        "RankKnot"
    }

    /// Name of the element type this snapshot was collected over.
    pub fn dtype_name(&self) -> &'static str {
        match self {
            Self::RankKnotF32(_) => "f32",
            Self::RankKnotI32(_) => "i32",
        }
    }

    /// Shape of the tensors the digest ingests, as passed at construction.
    pub fn shape(&self) -> &[usize] {
        match self {
            Self::RankKnotF32(d) => d.shape(),
            Self::RankKnotI32(d) => d.shape(),
        }
    }

    /// Compact row-major atomic-block shape used by queries and merges.
    pub fn block_shape(&self) -> &[usize] {
        match self {
            Self::RankKnotF32(d) => d.block_shape(),
            Self::RankKnotI32(d) => d.block_shape(),
        }
    }
}

/// Load a digest from memory, detecting the element type from its snapshot header.
pub fn from_bytes(bytes: &[u8]) -> Result<AnyTensorDigest> {
    let payload = zstd::decode_all(bytes)
        .map_err(|e| Error::InvalidSnapshot(format!("not decodable: {e}")))?;

    match payload.first().copied() {
        Some(kernels::rankknot::RANK_KNOT_KERNEL_TAG) => {
            let dtype_tag = kernels::rankknot::peek_dtype_tag(&payload).ok_or_else(|| {
                Error::InvalidSnapshot("malformed RankKnot snapshot header".to_string())
            })?;
            match dtype_tag {
                0 => TensorDigest::<f32>::from_payload(&payload).map(AnyTensorDigest::RankKnotF32),
                1 => TensorDigest::<i32>::from_payload(&payload).map(AnyTensorDigest::RankKnotI32),
                other => Err(Error::InvalidSnapshot(format!(
                    "RankKnot snapshot carries unknown dtype tag {other}"
                ))),
            }
        }
        Some(other) => Err(Error::InvalidSnapshot(format!(
            "unrecognized snapshot kernel tag {other:#04x}"
        ))),
        None => Err(Error::InvalidSnapshot("empty snapshot payload".to_string())),
    }
}

/// Load a digest from a file, detecting the element type from its snapshot header.
pub fn load(path: impl AsRef<std::path::Path>) -> Result<AnyTensorDigest> {
    let bytes = std::fs::read(path).map_err(Error::Io)?;
    from_bytes(&bytes)
}
