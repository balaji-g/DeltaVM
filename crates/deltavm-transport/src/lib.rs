// Copyright 2026 balaji-g
// SPDX-License-Identifier: Apache-2.0

//! Pluggable state-transport interface (`StateTransport`) backing DeltaVM's
//! tiered weight paging today and Phase 2 `latentsock` (CUDA IPC / UCX / RDMA)
//! across multi-GPU nodes.

use std::collections::HashMap;
use std::fmt;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::RwLock;

use deltavm_core::{MemoryTier, WeightPageId};

/// Errors returned by a [`StateTransport`] backend.
#[derive(Debug)]
pub enum TransportError {
    PageNotFound(WeightPageId),
    SizeMismatch { expected: usize, actual: usize },
    LockPoisoned,
    Io(io::Error),
}

impl fmt::Display for TransportError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::PageNotFound(id) => write!(f, "page not found in transport: {id}"),
            Self::SizeMismatch { expected, actual } => {
                write!(
                    f,
                    "buffer size mismatch: expected {expected} bytes, got {actual}"
                )
            }
            Self::LockPoisoned => write!(f, "transport internal lock poisoned"),
            Self::Io(err) => write!(f, "transport I/O error: {err}"),
        }
    }
}

impl std::error::Error for TransportError {}

impl From<io::Error> for TransportError {
    fn from(value: io::Error) -> Self {
        Self::Io(value)
    }
}

/// Unified physical page-storage and transfer interface across memory tiers.
///
/// Phase 0–1 backends: in-memory, pinned host DRAM, NVMe snapshot store.
/// Phase 2 backends (`latentsock`): CUDA IPC and UCX / GPUDirect RDMA.
pub trait StateTransport: Send + Sync {
    /// Storage tier represented by this backend.
    fn tier(&self) -> MemoryTier;

    /// Read a physical weight page into `dst`.
    fn read_page(&self, page_id: WeightPageId, dst: &mut [u8]) -> Result<(), TransportError>;

    /// Persist or stage a physical weight page from `src`.
    fn write_page(&self, page_id: WeightPageId, src: &[u8]) -> Result<(), TransportError>;

    /// Remove a reclaimed physical weight page.
    fn delete_page(&self, page_id: WeightPageId) -> Result<(), TransportError>;
}

/// Thread-safe host-memory backend for unit testing and Phase 0 simulation.
#[derive(Debug)]
pub struct InMemoryTransport {
    tier: MemoryTier,
    store: RwLock<HashMap<WeightPageId, Vec<u8>>>,
}

impl InMemoryTransport {
    pub fn new(tier: MemoryTier) -> Self {
        Self {
            tier,
            store: RwLock::new(HashMap::new()),
        }
    }
}

impl StateTransport for InMemoryTransport {
    fn tier(&self) -> MemoryTier {
        self.tier
    }

    fn read_page(&self, page_id: WeightPageId, dst: &mut [u8]) -> Result<(), TransportError> {
        let guard = self
            .store
            .read()
            .map_err(|_| TransportError::LockPoisoned)?;
        let bytes = guard
            .get(&page_id)
            .ok_or(TransportError::PageNotFound(page_id))?;
        if bytes.len() != dst.len() {
            return Err(TransportError::SizeMismatch {
                expected: bytes.len(),
                actual: dst.len(),
            });
        }
        dst.copy_from_slice(bytes);
        Ok(())
    }

    fn write_page(&self, page_id: WeightPageId, src: &[u8]) -> Result<(), TransportError> {
        let mut guard = self
            .store
            .write()
            .map_err(|_| TransportError::LockPoisoned)?;
        guard.insert(page_id, src.to_vec());
        Ok(())
    }

    fn delete_page(&self, page_id: WeightPageId) -> Result<(), TransportError> {
        let mut guard = self
            .store
            .write()
            .map_err(|_| TransportError::LockPoisoned)?;
        guard
            .remove(&page_id)
            .map(|_| ())
            .ok_or(TransportError::PageNotFound(page_id))
    }
}

/// File-backed L2 cold snapshot store targeting local NVMe directories.
#[derive(Debug, Clone)]
pub struct FsSnapshotTransport {
    root: PathBuf,
}

impl FsSnapshotTransport {
    pub fn new(root: impl AsRef<Path>) -> Result<Self, TransportError> {
        let root = root.as_ref().to_path_buf();
        fs::create_dir_all(&root)?;
        Ok(Self { root })
    }

    fn page_path(&self, page_id: WeightPageId) -> PathBuf {
        self.root.join(format!("page_{:016x}.dvm", page_id.0))
    }
}

impl StateTransport for FsSnapshotTransport {
    fn tier(&self) -> MemoryTier {
        MemoryTier::Nvme
    }

    fn read_page(&self, page_id: WeightPageId, dst: &mut [u8]) -> Result<(), TransportError> {
        let path = self.page_path(page_id);
        let bytes = fs::read(&path).map_err(|e| {
            if e.kind() == io::ErrorKind::NotFound {
                TransportError::PageNotFound(page_id)
            } else {
                TransportError::Io(e)
            }
        })?;
        if bytes.len() != dst.len() {
            return Err(TransportError::SizeMismatch {
                expected: bytes.len(),
                actual: dst.len(),
            });
        }
        dst.copy_from_slice(&bytes);
        Ok(())
    }

    fn write_page(&self, page_id: WeightPageId, src: &[u8]) -> Result<(), TransportError> {
        let path = self.page_path(page_id);
        let tmp = path.with_extension("dvm.tmp");
        fs::write(&tmp, src)?;
        fs::rename(&tmp, &path)?;
        Ok(())
    }

    fn delete_page(&self, page_id: WeightPageId) -> Result<(), TransportError> {
        let path = self.page_path(page_id);
        fs::remove_file(&path).map_err(|e| {
            if e.kind() == io::ErrorKind::NotFound {
                TransportError::PageNotFound(page_id)
            } else {
                TransportError::Io(e)
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn in_memory_roundtrip() {
        let transport = InMemoryTransport::new(MemoryTier::PinnedHost);
        let page = WeightPageId(42);
        let payload = vec![0xAB; 4096];
        transport.write_page(page, &payload).unwrap();

        let mut buf = vec![0u8; 4096];
        transport.read_page(page, &mut buf).unwrap();
        assert_eq!(buf, payload);

        transport.delete_page(page).unwrap();
        assert!(matches!(
            transport.read_page(page, &mut buf),
            Err(TransportError::PageNotFound(_))
        ));
    }

    #[test]
    fn fs_snapshot_atomic_roundtrip() {
        let dir = std::env::temp_dir().join(format!("deltavm_test_{}", std::process::id()));
        let transport = FsSnapshotTransport::new(&dir).unwrap();
        let page = WeightPageId(7);
        let payload = vec![0x55; 1024];

        transport.write_page(page, &payload).unwrap();
        let mut out = vec![0u8; 1024];
        transport.read_page(page, &mut out).unwrap();
        assert_eq!(out, payload);

        transport.delete_page(page).unwrap();
        let _ = fs::remove_dir_all(&dir);
    }
}
