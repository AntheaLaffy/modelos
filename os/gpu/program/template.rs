// SPDX-License-Identifier: MIT
//! Immutable command sources and declared relocation for dense bindings.
use super::{
    flag::worker_ports_alias, relocation, CoherentFlag, CopyOperands, CopySlot, KernelSite, RecordedProgram,
    Recording, RelocationSlot, Storage, WorkerEvent,
};
use super::RelocationSite;
use crate::{
    gpu::{launch, Error, Result},
    memory::state::transfer::MappedRange,
    model::graph::TemplateKey,
};

/// One predeclared native compute run with a fixed pushbuffer extent.
/// The route can omit cold candidates without submitting a different stream.
pub struct KernelRun<'a> {
    original: &'a RecordedProgram<'a>,
    root_word: usize,
    run_value: [u8; 4],
    tail_value: [u8; 4],
}

impl RecordedProgram<'_> {
    pub fn selectable_run(&self) -> Result<KernelRun<'_>> {
        let recording = self.recording();
        if recording.roots != 1
            || recording.copies != u32::from(self.addresses.descriptor_source.is_some())
            || self.worker_count != 0
            || self.layout.readback.is_some()
        {
            return Err(Error::Unsupported);
        }
        let mut root_word = None;
        let mut tail = None;
        for site in relocation::sites(self.relocations) {
            match site {
                RelocationSite::Kernel(site) if site.next.is_none() => tail = Some(site.qmd),
                RelocationSite::Root { words, initialize, .. } => {
                    let count = if initialize { super::layout::CONTEXT_ROOT_WORDS } else { launch::ROOT_WORDS };
                    root_word = Some(words + count - 3);
                }
                RelocationSite::Captured { .. } => return Err(Error::Unsupported),
                _ => {}
            }
        }
        let tail = tail.ok_or(Error::Invalid)?;
        let first = (recording.first_root - self.addresses.descriptors) as usize;
        let value = |qmd: usize| self.descriptors()[qmd + 68..qmd + 72].try_into().unwrap();
        Ok(KernelRun {
            original: self,
            root_word: root_word.ok_or(Error::Invalid)?,
            run_value: value(first),
            tail_value: value(tail),
        })
    }
}

impl KernelRun<'_> {
    /// Install the original command image into its charged candidate slot.
    /// The owner's candidate Submission uses the returned fixed word count.
    pub fn bind(&self, storage: &mut Storage<'_>) -> Result<Recording> {
        let original = self.original;
        let moved = relocation::SlotAddresses::for_storage(storage) != original.addresses;
        let addresses = original.restore(storage, moved)?;
        relocation::apply(original, storage, addresses, &[], original.relocations, &[], moved, None)
    }

    /// Open worker writes in the bound, unpublished command slot.
    /// # Safety
    /// Storage is the slot bound by this run. Each site passed to the writer
    /// belongs to this recording and occurs only once per chain. The caller
    /// excludes device readers until the CPU job succeeds and owns storage
    /// and operands until the selected Op drains.
    pub unsafe fn select<'s, 'd>(&self, storage: &'s mut Storage<'d>) -> KernelSelection<'_, 's, 'd> {
        KernelSelection { run: self, storage, chain: None }
    }
}

/// The route's in-place argument sink. Input bytes need only live for a call.
pub struct KernelSelection<'r, 's, 'd> {
    run: &'r KernelRun<'r>,
    storage: &'s mut Storage<'d>,
    chain: Option<(usize, usize)>,
}

impl KernelSelection<'_, '_, '_> {
    /// Write one selected original invocation. Propagate failures to the
    /// enclosing CPU job so it cannot publish a partially linked run.
    pub fn kernel(&mut self, site: KernelSite, grid: [u32; 3], parameters: &[u8]) -> Result<()> {
        if parameters.len() != site.bytes {
            return Err(Error::Arguments);
        }
        let qmd_grid = launch::grid_dimensions(grid, site.cluster)?;
        let addresses = relocation::SlotAddresses::for_storage(self.storage);
        let bytes = &mut *self.storage.descriptor_bytes;
        // Restore any device-owned QMD progress words from the cold image.
        let data = site.bank..site.qmd + 384;
        bytes[data.clone()].copy_from_slice(&self.run.original.descriptors()[data]);
        relocation::kernel(site, addresses, bytes)?;
        for (axis, value) in grid.into_iter().enumerate() {
            let at = site.bank + 0x370 + 4 * axis;
            bytes[at..at + 4].copy_from_slice(&value.to_le_bytes());
        }
        bytes[site.start..site.start + site.bytes].copy_from_slice(parameters);
        let words = bytes[site.qmd..site.qmd + 384].as_chunks_mut::<4>().0;
        words[39] = qmd_grid[0].to_le_bytes();
        words[40][..2].copy_from_slice(&(qmd_grid[1] as u16).to_le_bytes());
        words[41][..2].copy_from_slice(&(qmd_grid[2] as u16).to_le_bytes());
        launch::select_chain_inputs(words, self.chain.is_none());

        let first = if let Some((first, previous)) = self.chain {
            let words = bytes[previous..previous + 384].as_chunks_mut::<4>().0;
            words[17] = self.run.run_value;
            launch::chain(words, addresses.descriptors + site.qmd as u64);
            first
        } else {
            site.qmd
        };
        self.chain = Some((first, site.qmd));
        Ok(())
    }

    /// Link the actual final SYS release and publish the root operand locally.
    /// The CPU job publishes the predeclared C3 index after this call succeeds.
    pub fn finish(self) -> Result<()> {
        let (root, tail) = self.chain.ok_or(Error::Invalid)?;
        let words = self.storage.descriptor_bytes[tail..tail + 384].as_chunks_mut::<4>().0;
        launch::chain_tail(words, self.run.tail_value);
        self.storage.push_words[self.run.root_word] =
            ((self.storage.descriptors.address() + root as u64) >> 8) as u32;
        Ok(())
    }
}

/// The owner's separate CPU destinations for a retained Program.
pub struct TemplateStorage<'a> {
    pub descriptors: &'a mut [u8],
    pub push_words: &'a mut [u32],
    pub relocations: &'a mut [RelocationSlot],
}

/// A shape's finished command bytes retained in independent CPU storage.
/// A manifest records the embedded addresses that may move to another slot.
/// The Step owner excludes live readers and retains the Mapping and producer leases.
pub struct ProgramTemplate<'a> {
    key: TemplateKey,
    original: RecordedProgram<'a>,
    copy_count: usize,
    patch_end: usize,
}

impl<'a> ProgramTemplate<'a> {
    /// Retain sealed commands and their declared patch sites.
    /// Ordinary and worker COPY slots share the operand order given by copy_slots.
    /// On refusal all three exclusive slices return unwritten.
    pub fn retain(
        key: TemplateKey,
        recorded: &RecordedProgram<'_>,
        copy_slots: &[CopySlot],
        storage: TemplateStorage<'a>,
    ) -> core::result::Result<Self, (Error, TemplateStorage<'a>)> {
        let data = &recorded.relocations[..recorded.data_sites];
        if copy_slots.iter().enumerate().any(|(index, slot)| {
            copy_slots[..index].contains(slot) || relocation::copy_site(data, *slot).is_none()
        }) {
            return Err((Error::Invalid, storage));
        }
        let (original, patch_end) = recorded.retain(storage, copy_slots)?;
        Ok(Self {
            key,
            original,
            copy_count: copy_slots.len(),
            patch_end,
        })
    }

    pub fn key(&self) -> TemplateKey {
        self.key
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
                || storage.command_ranges().any(|range| range.overlaps(flag.range()))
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
        let relocations = self.original.relocations;
        let addresses = self.original.restore(storage, relocated)?;
        // The same-slot prefix contains only worker sites and patchable COPY sites.
        let recording = relocation::apply(
            &self.original,
            storage,
            addresses,
            copies,
            if relocated { relocations } else { &relocations[..self.patch_end] },
            workers,
            relocated,
            readback,
        )?;
        #[cfg(all(feature = "kernel", target_os = "none", not(test)))]
        self.note_encoded_release(storage, recording);
        Ok(recording)
    }

    #[cfg(all(feature = "kernel", target_os = "none", not(test)))]
    fn note_encoded_release(&self, storage: &Storage<'_>, recording: Recording) {
        let (tail, final_ce) = relocation::sites(self.original.relocations).fold(
            (0, None), |(tail, ce), site| match site {
                RelocationSite::Kernel(site) => (tail.max(site.qmd), ce),
                RelocationSite::Captured { qmd, .. } => (tail.max(qmd), ce),
                RelocationSite::Release { words, .. } if words + 8 == recording.words =>
                    (tail, Some(&storage.push_words[words..words + 8])),
                _ => (tail, ce),
            },
        );
        let qmd = storage.descriptor_bytes[tail..tail + 384].as_chunks::<4>().0;
        let word = |index: usize| u64::from(u32::from_le_bytes(qmd[index]));
        let (ce_release, ce_value) = final_ce.map_or((0, 0), |ce| {
            (u64::from(ce[3]) << 32 | u64::from(ce[4]), u64::from(ce[5]))
        });
        crate::log::defer_note(b"ROLE_PROGRAM_RELEASE_ENCODING push=", &[
            (b"", storage.push.address()), (b" signal=", storage.signal.address()),
            (b" tail_qmd=", storage.descriptors.address() + tail as u64),
            (b" qmd_release=", (word(16) & 0x1ffffff) << 32 | word(15)),
            (b" qmd_value=", word(17)), (b" ce_release=", ce_release), (b" ce_value=", ce_value),
        ]);
    }
}
