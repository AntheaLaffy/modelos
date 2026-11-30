// SPDX-License-Identifier: MIT
//! Immutable command sources and declared relocation for dense bindings.
use super::{
    flag::worker_ports_alias, relocation, CoherentFlag, CopyOperands, CopySlot, RecordedProgram, Recording, RelocationSite,
    RelocationSlot,
    Storage, WorkerEvent,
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
    copy_count: usize,
    data_sites: usize,
}

impl<'a> ProgramTemplate<'a> {
    /// Retain sealed commands and their declared patch sites.
    /// The order of copy_slots defines the order of operands for subsequent binds.
    /// On refusal all three exclusive slices return unwritten.
    pub fn retain(
        key: TemplateKey,
        recorded: &RecordedProgram<'_>,
        copy_slots: &[CopySlot],
        storage: TemplateStorage<'a>,
    ) -> core::result::Result<Self, (Error, TemplateStorage<'a>)> {
        for (index, slot) in copy_slots.iter().enumerate() {
            if copy_slots[..index].contains(slot)
                || !relocation::sites(recorded.relocations).any(|site| {
                    matches!(site, RelocationSite::Copy { slot: recorded, .. } if recorded == *slot)
                })
            {
                return Err((Error::Invalid, storage));
            }
        }
        let (original, data_sites) = recorded.retain(storage, copy_slots)?;
        Ok(Self {
            key,
            original,
            copy_count: copy_slots.len(),
            data_sites,
        })
    }

    pub fn key(&self) -> TemplateKey {
        self.key
    }

    fn copy_ports(&self) -> impl ExactSizeIterator<Item = (CopySlot, CopyOperands)> + '_ {
        let start = self.original.worker_sites;
        let copies = &self.original.relocations[start..start + self.copy_count];
        relocation::sites(copies).map(|site| match site {
            RelocationSite::Copy { slot, operands, patch: Some(_) } => (slot, operands),
            _ => unreachable!("sealed COPY port"),
        })
    }

    /// Original data ranges in the order declared at retention.
    pub(crate) fn recorded_copies(&self) -> impl ExactSizeIterator<Item = CopyOperands> + '_ {
        self.copy_ports().map(|(_, operands)| operands)
    }

    /// Data transfers whose operand addresses cannot change across bindings.
    pub(crate) fn fixed_copies(&self) -> impl Iterator<Item = CopyOperands> + '_ {
        let slots = self.original.relocations;
        let workers = self.original.worker_sites;
        let fixed = &slots[workers + self.copy_count..self.data_sites];
        relocation::sites(&slots[..workers]).chain(relocation::sites(fixed)).filter_map(|site| match site {
            RelocationSite::Copy { operands, patch: None, .. }
            | RelocationSite::WorkerCopy { operands, .. } => Some(operands),
            _ => None,
        })
    }

    /// Borrow dependency events in recording order. A worker COPY publishes
    /// its port before its own in-stream acquire, so it contributes only Publish.
    pub(crate) fn worker_events(&self) -> impl ExactSizeIterator<Item = WorkerEvent> + '_ {
        relocation::worker_events(&self.original.relocations[..self.original.worker_sites])
    }

    /// Whether this port is published by the recorded compute or copy stream.
    pub(crate) fn gpu_publishes_worker(&self, port: usize) -> bool {
        self.worker_events().any(|event| event == WorkerEvent::Publish(port))
    }

    /// Restore the recording and bind its declared COPY and readback ports.
    /// The bind owner establishes whether the slot's Mapping identities changed.
    /// A refused preparation leaves the slot unpublished.
    pub(crate) fn prepare(
        &self,
        storage: &mut Storage<'_>,
        copies: &[CopyOperands],
        relocated: bool,
        workers: &[&CoherentFlag<'_>],
        readback: Option<(MappedRange<'_>, MappedRange<'_>)>,
    ) -> Result<Recording> {
        if copies.len() != self.copy_count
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
        relocation::validate_worker_copies(&self.original.relocations[..self.data_sites], workers, copies)?;
        for ((slot, _), &copy) in self.copy_ports().zip(copies) {
            slot.on_signal(storage.signal.address())?.encode(copy)?;
        }
        let addresses = self.original.restore(storage, relocated)?;
        if relocated || !copies.is_empty() || !workers.is_empty() {
            return relocation::apply(
                &self.original,
                storage,
                addresses,
                copies,
                workers,
                relocated,
                readback,
            );
        }
        Ok(self.original.recording())
    }
}
