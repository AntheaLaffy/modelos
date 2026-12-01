// SPDX-License-Identifier: MIT
//! The tokens each bank's positional K/V cells hold. A Flash running-state
//! Snapshot in Memory's Store carries no K/V, so it restores only into a bank
//! whose history begins with the Snapshot's tokens (`state::running_regions`).
use super::{
    composition::Span,
    native_frame::{append, array},
    MAX_REQUESTS,
};
use crate::flash::Model;
use core::{alloc::Layout, cell::UnsafeCell};
use modelos_core::{Error, Result};

#[derive(Clone, Copy)]
pub(crate) struct HistoryLayout {
    pub storage: Layout,
    capacity: u64,
    banks: u32,
    count: [Span; MAX_REQUESTS],
    tokens: [Span; MAX_REQUESTS],
}
impl HistoryLayout {
    pub fn new(model: &Model<'_>, banks: u32) -> Result<Self> {
        let capacity = model.image().description().context;
        let mut storage = Layout::from_size_align(0, 8).map_err(|_| Error::Capacity)?;
        let mut count = [Span::default(); MAX_REQUESTS];
        let mut tokens = [Span::default(); MAX_REQUESTS];
        for bank in 0..banks as usize {
            count[bank] = append(&mut storage, Layout::new::<u64>())?;
            tokens[bank] = append(&mut storage, array::<u32>(capacity)?)?;
        }
        Ok(Self {
            storage: storage.pad_to_align(),
            capacity,
            banks,
            count,
            tokens,
        })
    }
}

/// CPU records in the activation's charged frame, written only by the owner.
#[derive(Clone, Copy)]
pub(crate) struct History<'a> {
    layout: HistoryLayout,
    cpu: &'a [UnsafeCell<u8>],
}
impl<'a> History<'a> {
    /// # Safety
    /// `cpu` is this layout's exclusive charged storage, retained by the owner.
    pub unsafe fn initialize(layout: HistoryLayout, cpu: &'a [UnsafeCell<u8>]) -> Self {
        core::ptr::write_bytes(cpu.as_ptr().cast_mut(), 0, cpu.len());
        Self { layout, cpu }
    }
    fn count(&self, bank: u32) -> *mut u64 {
        let span = self.layout.count[bank as usize];
        unsafe { self.cpu.as_ptr().add(span.offset as usize).cast::<u64>().cast_mut() }
    }
    fn cells(&self, bank: u32) -> *mut u32 {
        let span = self.layout.tokens[bank as usize];
        unsafe { self.cpu.as_ptr().add(span.offset as usize).cast::<u32>().cast_mut() }
    }
    /// The bank's cells hold `tokens`, written before its next positional write.
    pub fn stage(&self, bank: u32, tokens: &[u32]) {
        if bank < self.layout.banks {
            unsafe { *self.count(bank) = 0 };
            self.append(bank, tokens);
        }
    }
    /// The bank's committed rows grew by `inputs`; past capacity it holds none.
    pub fn append(&self, bank: u32, inputs: &[u32]) {
        if bank >= self.layout.banks {
            return;
        }
        let count = self.count(bank);
        let at = unsafe { *count };
        let end = at + inputs.len() as u64;
        if end > self.layout.capacity {
            unsafe { *count = 0 };
            return;
        }
        unsafe {
            core::ptr::copy_nonoverlapping(
                inputs.as_ptr(),
                self.cells(bank).add(at as usize),
                inputs.len(),
            );
            *count = end;
        }
    }
    pub fn tokens(&self, bank: u32) -> &'a [u32] {
        if bank >= self.layout.banks {
            return &[];
        }
        unsafe { core::slice::from_raw_parts(self.cells(bank), *self.count(bank) as usize) }
    }
}

impl super::FlashSlot<'_> {
    /// Before a Request's positional writes from `position`, its bank's
    /// cells keep only the prompt before it.
    pub(super) fn history_inputs(&self, request: usize, bank: usize, position: u32) -> Result<()> {
        let r = self.requests[request].as_ref().ok_or(Error::State)?;
        let prefix = r.prompt.get(..position as usize).ok_or(Error::State)?;
        if let Some(frame) = self.native_execution {
            frame.history().stage(bank as u32, prefix);
        }
        Ok(())
    }
    /// An untracked writer leaves no bank's cells known.
    pub(super) fn forget_history(&self) {
        if let Some(frame) = self.native_execution {
            for bank in 0..frame.layout().banks {
                frame.history().stage(bank, &[]);
            }
        }
    }
    /// The bank a Store copy of this Work uses: for a SAVE, its own bank at
    /// its committed Version; for a RESTORE, a bank no other Request holds
    /// whose cells begin with the saved tokens.
    pub(super) fn snapshot_bank(
        &self,
        work: modelos_core::Work,
        copy: modelos_core::model::StateCopy,
    ) -> Result<u32> {
        use modelos_core::model::StateCopy;
        let index = self.slot(work)?;
        let request = self.requests[index].as_ref().ok_or(Error::State)?;
        let frame = self.native_execution.ok_or(Error::State)?;
        if self.program.is_some() || self.native.is_some() {
            return Err(Error::State);
        }
        if let StateCopy::Restore(version) = copy {
            let key = request
                .prompt
                .get(..version.position as usize)
                .filter(|key| !key.is_empty() && key.len() < request.count)
                .ok_or(Error::Capacity)?;
            return (0..frame.layout().banks)
                .find(|&bank| {
                    !self
                        .requests
                        .iter()
                        .enumerate()
                        .any(|(i, r)| i != index && r.as_ref().is_some_and(|r| r.bank == Some(bank as usize)))
                        && frame.history().tokens(bank).starts_with(key)
                })
                .ok_or(Error::Capacity);
        }
        let bank = request.bank.ok_or(Error::Capacity)? as u32;
        let version = frame.version(bank).ok_or(Error::Capacity)?;
        if version.position == 0
            || frame.saved_for(bank).is_some()
            || matches!(copy, StateCopy::SavePrefix(n) if u64::from(n) != version.position)
        {
            return Err(Error::Capacity);
        }
        Ok(bank)
    }
}
