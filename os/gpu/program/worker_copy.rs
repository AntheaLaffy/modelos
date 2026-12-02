// SPDX-License-Identifier: MIT
//! The Step's COPY device: an independent COPY channel and the private
//! staging that runs a declared Move over the list its CPU producer wrote.
use super::CopyOperands;
use crate::gpu::{copy::Taken, dma};
use crate::memory::state::transfer::MappedRange;
use crate::resources::{Completion, Device, Op, Posted, Ticket, Work};
use crate::{Error, Result};
use core::cell::UnsafeCell;

/// The channel and staging of one declared peer. The Step owner retains
/// them until the Step drains.
#[must_use = "Retain the COPY device through the Step's drainage"]
pub struct WorkerCopy<'a, 'channel> {
    taken: Taken<'channel>,
    commands: MappedRange<'a>,
    words: &'a mut [u32],
    release: MappedRange<'a>,
    completion: &'a UnsafeCell<u32>,
    /// The channel ticket and the Step's declared Move, until its completion is collected.
    posted: Option<(Ticket, Option<u64>)>,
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
        Self { taken, commands, words, release, completion, posted: None }
    }

    /// Recover the checkout and full command alias after COPY drains.
    /// Before reusing either, drain the Step and ensure no AP reference to
    /// this payload survives.
    pub fn into_parts(self) -> core::result::Result<(Taken<'channel>, &'a mut [u32]), Self> {
        if self.posted.is_some() {
            return Err(self);
        }
        Ok((self.taken, self.words))
    }
}

impl Device for WorkerCopy<'_, '_> {
    /// The Move's list is the CopyOperands its producer wrote before its
    /// flag, ended by a zero-byte entry. The channel fetches the commands
    /// only after this post; its one SYS release covers every transfer.
    fn post(&mut self, ticket: Ticket, op: &Op<'_>, _: &[Work]) -> Result<Posted> {
        let Op::Move { plan } = *op else {
            return Err(Error::Invalid);
        };
        if self.posted.is_some() {
            return Ok(Posted::Busy);
        }
        let (list, capacity) = plan.list();
        // Safety: the producer wrote `capacity` operands before its flag.
        let list = unsafe { core::slice::from_raw_parts(list as *const CopyOperands, capacity as usize) };
        let count = list.iter().position(|copy| copy.bytes == 0).unwrap_or(list.len());
        let mut channel = None;
        if count != 0 {
            const DONE: u32 = 1;
            let release = self.release.address();
            let copies = list[..count].iter().map(|copy| copy.with_release(release, DONE));
            let words = dma::encode_batch(copies, false, self.words).map_err(|_| Error::Engine)?;
            let words = u32::try_from(words).map_err(|_| Error::Engine)?;
            // Channel::post reinitializes the word before every accepted post.
            channel = Some(
                unsafe { self.taken.channel.post(self.commands.address(), words, self.completion.get(), DONE) }
                    .map_err(|_| Error::Engine)?,
            );
        }
        self.posted = Some((ticket, channel));
        Ok(Posted::Accepted)
    }
    fn poll(&mut self) -> Result<Option<Completion>> {
        let Some((ticket, channel)) = self.posted else {
            return Ok(None);
        };
        if let Some(channel) = channel {
            if !self.taken.channel.poll(channel).map_err(|_| Error::Engine)?.0 {
                return Ok(None);
            }
        }
        self.posted = None;
        Ok(Some(Completion { ticket, result: Ok(()), busy_ns: 0 }))
    }
}
