// SPDX-License-Identifier: MIT
//! Immutable command sources and declared relocation for dense bindings.
use super::{
    flag::worker_ports_alias, relocation, CoherentFlag, CopyOperands, CopySlot, RecordedProgram, Recording, RelocationSite,
    RelocationSlot,
    Storage,
};
use crate::{
    gpu::{Error, Result},
    memory::state::transfer::MappedRange,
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
    /// Retain sealed commands and their declared patch sites.
    /// A fixed recording uses no relocation storage and has no mutable COPY port.
    /// On refusal all three exclusive slices return unwritten.
    pub fn retain(
        key: TemplateKey,
        recorded: &RecordedProgram<'_>,
        copy_slot: Option<CopySlot>,
        storage: TemplateStorage<'a>,
    ) -> core::result::Result<Self, (Error, TemplateStorage<'a>)> {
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
            .transpose();
        let copy = match copy {
            Ok(copy) => copy,
            Err(error) => return Err((error, storage)),
        };
        Ok(Self {
            key,
            original: recorded.retain(storage)?,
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

    /// Whether this port is published by the recorded compute or copy stream.
    pub(crate) fn gpu_publishes_worker(&self, port: usize) -> bool {
        relocation::sites(&self.original.relocations[..self.original.worker_sites]).any(|site| {
            matches!(
                site,
                RelocationSite::WorkerPublish { port: published, .. }
                    | RelocationSite::WorkerCopy { port: published, .. } if published == port
            )
        })
    }

    /// Restore the recording and bind its declared COPY and readback ports.
    /// The bind owner establishes whether the slot's Mapping identities changed.
    /// A refused preparation leaves the slot unpublished.
    pub(crate) fn prepare(
        &self,
        storage: &mut Storage<'_>,
        copy: Option<CopyOperands>,
        relocated: bool,
        workers: &[&CoherentFlag<'_>],
        readback: Option<(MappedRange<'_>, MappedRange<'_>)>,
    ) -> Result<Recording> {
        if copy.is_some() != self.copy.is_some()
            || workers.len() != self.original.worker_count
            || worker_ports_alias(workers)
        {
            return Err(Error::Invalid);
        }
        for flag in workers {
            if !flag.pending()
                || [storage.descriptors, storage.push, storage.signal]
                    .into_iter()
                    .chain(storage.descriptor_source)
                    .chain(storage.timing.map(|timing| timing.range()))
                    .any(|range| range.overlaps(flag.range()))
            {
                return Err(Error::Invalid);
            }
        }
        let readback = match (self.original.layout.readback, readback) {
            (None, None) => None,
            (Some((base, bytes)), Some((original, target)))
                if original.address() == base
                    && original.bytes() == bytes
                    && target.bytes() == bytes
                    && (relocated || target.address() == base) =>
            {
                original.head(bytes)?;
                target.head(bytes)?;
                Some(target.address())
            }
            _ => return Err(Error::Invalid),
        };
        let copy = self.copy.zip(copy).map(|((slot, _), operands)| (slot, operands));
        relocation::validate_worker_copies(&self.original, workers, copy)?;
        let patch = copy
            .map(|(slot, operands)| {
                let command = slot.on_signal(storage.signal.address())?.encode(operands)?;
                Ok::<_, Error>((slot, command))
            })
            .transpose()?;
        let addresses = self.original.restore(storage, relocated)?;
        if let Some((slot, command)) = patch {
            slot.write_encoded(command, storage.push_words)?;
        }
        if relocated || !workers.is_empty() {
            return relocation::apply(
                &self.original,
                storage,
                addresses,
                patch.map(|(slot, _)| slot),
                workers,
                relocated,
                readback,
            );
        }
        Ok(self.original.recording())
    }
}
