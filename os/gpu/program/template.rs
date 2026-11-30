// SPDX-License-Identifier: MIT
//! Immutable command sources and declared relocation for dense bindings.
use super::{
    relocation, CopyOperands, CopySlot, RecordedProgram, Recording, RelocationSite, RelocationSlot,
    Storage,
};
use crate::{
    gpu::{Error, Result},
    model::graph::TemplateKey,
};

/// The owner's separate CPU destinations for a retained Program.
pub struct TemplateStorage<'a> {
    pub descriptors: &'a mut [u8],
    pub push_words: &'a mut [u32],
    pub relocations: &'a mut [RelocationSlot],
}

/// A shape's finished command bytes retained in independent CPU storage.
/// A manifest records the embedded addresses that may move to another slot.
/// The Step owner validates identities, excludes live readers and
/// holds all Mapping and producer leases when it publishes a preparation.
pub struct ProgramTemplate<'a> {
    key: TemplateKey,
    original: RecordedProgram<'a>,
    copy: Option<(CopySlot, CopyOperands)>,
}

impl<'a> ProgramTemplate<'a> {
    /// Retain the recording, optional COPY port and its relocation manifest
    /// together. On refusal all three exclusive slices return unwritten.
    pub fn retain_relocatable(
        key: TemplateKey,
        recorded: &RecordedProgram<'_>,
        copy_slot: Option<CopySlot>,
        storage: TemplateStorage<'a>,
    ) -> core::result::Result<Self, (Error, TemplateStorage<'a>)> {
        let validated = (|| {
            let copy = copy_slot
                .map(|slot| {
                    relocation::sites(recorded.relocations)
                        .find_map(|site| match site {
                            RelocationSite::Copy { slot: port, operands } if port == slot => {
                                Some((port, operands))
                            }
                            _ => None,
                        })
                        .ok_or(Error::Invalid)
                })
                .transpose()?;
            recorded
                .check_retained_capacity(storage.descriptors.len(), storage.push_words.len())?;
            if storage.relocations.len() < recorded.relocations.len() {
                return Err(Error::Bounds);
            }
            Ok(copy)
        })();
        let copy = match validated {
            Ok(copy) => copy,
            Err(error) => return Err((error, storage)),
        };
        Ok(Self {
            key,
            original: recorded.retain(storage),
            copy,
        })
    }

    pub fn key(&self) -> TemplateKey {
        self.key
    }

    /// The recorded COPY operands for checking the patch's retained Mapping owners.
    pub(crate) fn recorded_copy(&self) -> Option<CopyOperands> {
        self.copy.map(|(_, operands)| operands)
    }

    /// Restore the CPU recording into a charged slot and update its COPY port.
    /// The bind owner establishes whether the slot's Mapping identities changed.
    /// A refused preparation leaves the slot unpublished.
    pub(crate) fn prepare(
        &self,
        storage: &mut Storage<'_>,
        copy: Option<CopyOperands>,
        relocated: bool,
    ) -> Result<Recording> {
        if copy.is_some() != self.copy.is_some() {
            return Err(Error::Invalid);
        }
        let addresses = self.original.restore(storage, relocated)?;
        let patch = self
            .copy
            .zip(copy)
            .map(|((slot, _), operands)| (slot, operands));
        if relocated {
            return relocation::apply(&self.original, storage, addresses, patch);
        }
        if let Some((slot, operands)) = patch {
            slot.patch(operands, storage.push_words)?;
        }
        Ok(self.original.recording())
    }
}
