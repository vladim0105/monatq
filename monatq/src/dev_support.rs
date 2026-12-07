//! Shared backend adapter for repository benchmarks and accuracy reports.

use crate::TensorDigest;

/// Digest implementations exercised by repository benchmarks and reports.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Backend {
    RankKnot,
}

/// The backend list used by performance and accuracy reporting.
pub const BACKENDS: &[Backend] = &[Backend::RankKnot];

/// Type-erased adapter used only by repository tooling.
pub enum Digest {
    RankKnot(TensorDigest<f32>),
}

impl Backend {
    pub fn create(self, shape: &[usize]) -> Digest {
        match self {
            Self::RankKnot => Digest::RankKnot(TensorDigest::new(shape)),
        }
    }
}

impl Digest {
    pub fn update(&mut self, sample: &[f32]) -> crate::Result<()> {
        match self {
            Self::RankKnot(digest) => digest.update(sample),
        }
    }

    pub fn flush(&mut self) {
        match self {
            Self::RankKnot(digest) => digest.flush(),
        }
    }

    pub fn quantile(&mut self, q: f32) -> Vec<f32> {
        match self {
            Self::RankKnot(digest) => digest.quantile(q),
        }
    }

    /// Merge every tensor position into a one-position digest.
    pub fn merge_all(&mut self) -> crate::Result<Digest> {
        match self {
            Self::RankKnot(digest) => Ok(Digest::RankKnot(digest.merge_all()?)),
        }
    }

    pub fn quantiles(&mut self, qs: &[f32]) -> Vec<Vec<f32>> {
        match self {
            Self::RankKnot(digest) => digest.quantiles(qs),
        }
    }
}
