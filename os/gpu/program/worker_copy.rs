// SPDX-License-Identifier: MIT
//! COPY selected by a CPU peer after it acquires a live Program's dependency.
use super::CopyOperands;
use crate::gpu::{
    channel::{Channel, Engine},
    dma::{self, DmaCopy},
    Error, Result,
};
use crate::memory::state::transfer::MappedRange;
use core::cell::UnsafeCell;

/// An independent COPY channel and the private staging of one declared CPU
/// peer. The Step owner retains these resources until every peer drains.
#[must_use = "Retain worker COPY resources through the Step's drainage"]
pub struct WorkerCopy<'a, 'channel> {
    channel: &'a mut Channel<'channel>,
    commands: MappedRange<'a>,
    words: &'a mut [u32],
    release: MappedRange<'a>,
    completion: &'a UnsafeCell<u32>,
    backings: &'a [MappedRange<'a>],
    protected: &'a [MappedRange<'a>],
    scratch: &'a mut [DmaCopy],
    ticket: Option<u64>,
}

impl<'a, 'channel> WorkerCopy<'a, 'channel> {
    /// Bind an idle, exclusive copy engine before posting the Step. The peer
    /// fills operands only after acquiring its declared producer. Scratch
    /// declares the maximum transfers in one batch and the command storage
    /// must cover that entire batch before the Step can be posted.
    ///
    /// # Safety
    /// These are original fenced Mappings in the channel's address space.
    /// CPU aliases must be accessible to the peer, and the two staging
    /// aliases must name the given GPU ranges exactly. The release word is
    /// coherent or uncached. The owner excludes other writers to staging and
    /// MMIO, and declares every concurrent Program/worker control range in
    /// protected, including H/X, command staging and release words. The peer
    /// copies only data ordered by its own Step dependencies.
    ///
    /// Retain all originals (including the channel checkout) until both this
    /// COPY and the enclosing Step drain. Abandoning this handle or timing
    /// out is not drainage. The owner must not regain channel access while
    /// the peer can post or poll.
    pub unsafe fn bind(
        channel: &'a mut Channel<'channel>,
        commands: (MappedRange<'a>, &'a mut [u32]),
        release: (MappedRange<'a>, &'a UnsafeCell<u32>),
        backings: &'a [MappedRange<'a>],
        protected: &'a [MappedRange<'a>],
        scratch: &'a mut [DmaCopy],
    ) -> Result<Self> {
        if channel.engine() != Engine::Copy || channel.views() != 1 {
            return Err(Error::Unsupported);
        }
        if channel.in_flight() {
            return Err(Error::Busy);
        }
        let (commands, words) = commands;
        let (release, completion) = release;
        let max_words = dma::batch_words(scratch.len())?;
        if max_words >= 1 << 21 {
            return Err(Error::Bounds);
        }
        let words = words.get_mut(..max_words).ok_or(Error::Bounds)?;
        let bytes = max_words as u64 * 4;
        let commands = commands.head(bytes)?;
        let release = release.head(4)?;
        if commands.address() & 3 != 0
            || commands.address() + bytes > 1 << 40
            || !commands.more().is_empty()
            || release.address() & 3 != 0
            || commands.overlaps(release)
            || protected
                .iter()
                .any(|&range| commands.overlaps(range) || release.overlaps(range))
        {
            return Err(Error::Invalid);
        }
        Ok(Self {
            channel,
            commands,
            words,
            release,
            completion,
            backings,
            protected,
            scratch,
            ticket: None,
        })
    }

    /// Post one ordered batch of selected data transfers. The independent
    /// channel fetches these private commands only after this post. Its final
    /// SYS release covers all transfers, including dependent copies.
    pub fn post(&mut self, copies: &[CopyOperands]) -> Result<()> {
        if self.ticket.is_some() {
            return Err(Error::Busy);
        }
        if copies.is_empty() {
            return Err(Error::Invalid);
        }
        if copies.len() > self.scratch.len() {
            return Err(Error::Bounds);
        }
        let release = self.release.address();
        // Channel::post reinitializes the word before every accepted post.
        const DONE: u32 = 1;
        for (index, copy) in copies.iter().enumerate() {
            let source = self.range(copy.source, copy.bytes)?;
            let destination = self.range(copy.destination, copy.bytes)?;
            if source.overlaps(destination) {
                return Err(Error::Invalid);
            }
            self.scratch[index] = DmaCopy {
                source: copy.source,
                destination: copy.destination,
                bytes: copy.bytes,
                release,
                value: DONE,
            };
        }
        let words = dma::batch(&self.scratch[..copies.len()], self.words)?;
        let words = u32::try_from(words).map_err(|_| Error::Bounds)?;
        let ticket = unsafe {
            self.channel
                .post(self.commands.address(), words, self.completion.get(), DONE)?
        };
        self.ticket = Some(ticket);
        Ok(())
    }

    fn range(&self, address: u64, bytes: u32) -> Result<MappedRange<'a>> {
        let range = self
            .backings
            .iter()
            .find_map(|backing| {
                let offset = address.checked_sub(backing.address())?;
                backing.sub(offset, u64::from(bytes)).ok()
            })
            .ok_or(Error::Bounds)?;
        if range.overlaps(self.commands)
            || range.overlaps(self.release)
            || self.protected.iter().any(|&other| range.overlaps(other))
        {
            return Err(Error::Invalid);
        }
        Ok(range)
    }

    /// Collect the accepted COPY. True proves this exact batch retired;
    /// false keeps the CPU peer pending. Polling without a posted batch is
    /// a state error, not a completion. An uncertain device result retains
    /// the ticket and quarantines the CPU peer without releasing its consumer.
    pub fn poll(&mut self) -> crate::Result<bool> {
        let ticket = self.ticket.ok_or(crate::Error::State)?;
        if !self
            .channel
            .poll(ticket)
            .map_err(|_| crate::Error::Quarantined)?
        {
            return Ok(false);
        }
        self.ticket = None;
        Ok(true)
    }
}
