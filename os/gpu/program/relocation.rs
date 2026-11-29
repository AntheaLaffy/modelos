// SPDX-License-Identifier: MIT
//! Typed locations written by the existing dense recorder as it emits commands.
use super::{CopySlot, KernelArguments, RecordedProgram};
use crate::gpu::{Error, Result};

#[derive(Clone, Copy)]
pub enum RelocationSite {
    Kernel(KernelArguments),
    Root { words: usize, descriptor: usize },
    Copy(CopySlot),
    DescriptorUpload(CopySlot),
    Acquire { words: usize, value: u32 },
    Release { words: usize, value: u32 },
    Report { words: usize, end: bool },
}

/// Caller-charged recording storage. Only Sequence fills entries.
#[derive(Clone, Copy)]
pub struct RelocationSlot(Option<RelocationSite>);

impl RelocationSlot {
    pub const EMPTY: Self = Self(None);
}

/// Sites from an original, fully sealed Program in the supported dense form.
pub struct RecordedRelocations<'a> {
    slots: &'a [RelocationSlot],
}

impl RecordedRelocations<'_> {
    pub fn sites(&self) -> impl ExactSizeIterator<Item = RelocationSite> + '_ {
        // A sealed trace contains only the prefix written by Trace::note.
        self.slots.iter().map(|slot| slot.0.unwrap())
    }
}

pub(super) struct Trace<'a> {
    slots: &'a mut [RelocationSlot],
    used: usize,
    supported: bool,
}

impl<'a> Trace<'a> {
    pub(super) fn new(slots: &'a mut [RelocationSlot]) -> Self {
        Self {
            slots,
            used: 0,
            supported: true,
        }
    }

    pub(super) fn unsupported(&mut self) {
        self.supported = false;
    }

    pub(super) fn note(&mut self, site: RelocationSite) {
        if self.supported {
            if let Some(next) = self.slots.get_mut(self.used) {
                *next = RelocationSlot(Some(site));
                self.used += 1;
            } else {
                self.unsupported();
            }
        }
    }

    pub(super) fn finish(
        self,
        image: &RecordedProgram<'_>,
    ) -> Result<Option<RecordedRelocations<'a>>> {
        if !self.supported {
            return Ok(None);
        }
        let recorded = RecordedRelocations {
            slots: &self.slots[..self.used],
        };
        let mut kernels = 0;
        for site in recorded.sites() {
            if let RelocationSite::Kernel(arguments) = site {
                image.kernel_layout(arguments)?;
                kernels += 1;
            }
        }
        if kernels == 0 {
            return Ok(None);
        }
        if kernels != image.recording().kernels || image.recording().packets != 0 {
            return Err(Error::Invalid);
        }
        Ok(Some(recorded))
    }
}
