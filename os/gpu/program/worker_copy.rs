// SPDX-License-Identifier: MIT
//! COPY selected by a CPU peer after it acquires a live Program's dependency,
//! and the Step device that runs a declared Move over that channel.
use super::CopyOperands;
use crate::gpu::{copy::Taken, dma, Error, Result};
use crate::resources::{Completion, Device, Op, Posted, Ticket, Work};
use crate::memory::state::transfer::MappedRange;
use core::{cell::UnsafeCell, task::Poll};

/// An independent COPY channel and the private staging of one declared CPU
/// peer. The Step owner retains these resources until every peer drains.
#[must_use = "Retain worker COPY resources through the Step's drainage"]
pub struct WorkerCopy<'a, 'channel> {
    taken: Taken<'channel>,
    commands: MappedRange<'a>,
    words: &'a mut [u32],
    release: MappedRange<'a>,
    completion: &'a UnsafeCell<u32>,
    ticket: Option<u64>,
    /// The Step's declared Move this channel runs, until its completion is collected.
    step: Option<Ticket>,
}

impl<'a, 'channel> WorkerCopy<'a, 'channel> {
    /// Bind the exclusive idle COPY checkout and its charged command storage.
    ///
    /// # Safety
    /// The owner supplies the idle independent COPY channel and corresponding
    /// CPU and GPU aliases in its address space. The commands Mapping covers
    /// the entire word slice, and completion is its coherent release alias.
    /// Keep the staging, operands and lease through the Step fence.
    pub unsafe fn bind(
        taken: Taken<'channel>,
        (commands, words): (MappedRange<'a>, &'a mut [u32]),
        (release, completion): (MappedRange<'a>, &'a UnsafeCell<u32>),
    ) -> Self {
        Self {
            taken,
            commands,
            words,
            release,
            completion,
            ticket: None,
            step: None,
        }
    }

    /// Post one ordered batch of selected data transfers. The independent
    /// channel fetches these private commands only after this post. Its final
    /// SYS release covers all transfers, including dependent copies.
    pub fn post(&mut self, copies: &[CopyOperands]) -> Result<()> {
        if self.ticket.is_some() {
            return Err(Error::Busy);
        }
        let release = self.release.address();
        // Channel::post reinitializes the word before every accepted post.
        const DONE: u32 = 1;
        let copies = copies.iter().map(|copy| copy.with_release(release, DONE));
        let words = dma::encode_batch(copies, false, self.words)?;
        let words = u32::try_from(words).map_err(|_| Error::Bounds)?;
        let ticket = unsafe {
            self.taken
                .channel
                .post(self.commands.address(), words, self.completion.get(), DONE)?
        };
        self.ticket = Some(ticket);
        Ok(())
    }

    /// Collect the accepted COPY. Ready(Ok(())) proves this exact batch
    /// retired. Pending keeps the CPU peer and its ticket live. Polling
    /// without a posted batch yields State; an uncertain device result
    /// retains the ticket and reports the failure so X stays unpublished.
    pub fn poll(&mut self) -> Poll<crate::Result<()>> {
        let ticket = self.ticket.ok_or(crate::Error::State)?;
        if !self
            .taken
            .channel
            .poll(ticket)
            .map_err(|_| crate::Error::Engine)?.0
        {
            return Poll::Pending;
        }
        self.ticket = None;
        Poll::Ready(Ok(()))
    }

    /// Recover the checkout and full command alias after COPY drains.
    /// Before reusing either, drain the Step, collect its CPU completions
    /// and ensure no AP reference to this payload survives. The AP may stay registered.
    pub fn into_parts(self) -> core::result::Result<(Taken<'channel>, &'a mut [u32]), Self> {
        if self.ticket.is_some() {
            return Err(self);
        }
        Ok((self.taken, self.words))
    }
}

/// The Step's COPY device: a declared Move runs the list its producer wrote.
impl Device for WorkerCopy<'_, '_> {
    fn post(&mut self, ticket: Ticket, op: &Op<'_>, _: &[Work]) -> crate::Result<Posted> {
        let Op::Move { plan } = *op else {
            return Err(crate::Error::Invalid);
        };
        if self.step.is_some() {
            return Ok(Posted::Busy);
        }
        let (list, capacity) = plan.list();
        // Safety: the producer wrote `capacity` operands before its flag.
        let list = unsafe { core::slice::from_raw_parts(list as *const CopyOperands, capacity as usize) };
        let count = list.iter().position(|copy| copy.bytes == 0).unwrap_or(list.len());
        if count != 0 {
            WorkerCopy::post(self, &list[..count]).map_err(|_| crate::Error::Engine)?;
        }
        self.step = Some(ticket);
        Ok(Posted::Accepted)
    }
    fn poll(&mut self) -> crate::Result<Option<Completion>> {
        let Some(ticket) = self.step else {
            return Ok(None);
        };
        if self.ticket.is_some() && WorkerCopy::poll(self).is_pending() {
            return Ok(None);
        }
        self.step = None;
        Ok(Some(Completion { ticket, result: Ok(()), busy_ns: 0 }))
    }
}
