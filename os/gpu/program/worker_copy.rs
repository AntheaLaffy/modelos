// SPDX-License-Identifier: MIT
//! COPY selected by a CPU peer after it acquires a live Program's dependency.
use super::CopyOperands;
use crate::gpu::{
    channel::Engine,
    copy::Taken,
    dma::{self, DmaCopy},
    Error, Result,
};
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
    backings: &'a [MappedRange<'a>],
    protected: &'a [MappedRange<'a>],
    max_copies: usize,
    ticket: Option<u64>,
}

impl<'a, 'channel> WorkerCopy<'a, 'channel> {
    /// Bind an idle, exclusive checkout before posting the Step. The peer
    /// selects operands only after acquiring its producer. A rejected bind
    /// returns the same checkout and the entire original command slice.
    ///
    /// # Safety
    /// These are original fenced Mappings in the channel's address space.
    /// CPU aliases are accessible to the peer; the two staging aliases name
    /// the specified GPU ranges, with a coherent or uncached release word.
    /// The owner excludes other writers to staging and MMIO and declares the
    /// concurrent Program/worker control ranges in protected. The peer copies
    /// data only as ordered by the dependencies of the same Step.
    ///
    /// Keep the original pool lease, mapping owners and this checkout through
    /// COPY and Step drainage or recovery. Drop or timeout proves no fence.
    pub unsafe fn bind(
        taken: Taken<'channel>,
        commands: (MappedRange<'a>, &'a mut [u32]),
        release: (MappedRange<'a>, &'a UnsafeCell<u32>),
        backings: &'a [MappedRange<'a>],
        protected: &'a [MappedRange<'a>],
        max_copies: usize,
    ) -> core::result::Result<Self, (Error, Taken<'channel>, &'a mut [u32])> {
        let (commands, words) = commands;
        let (release, completion) = release;
        let layout = (|| {
            if taken.channel.engine() != Engine::Copy || taken.channel.views() != 1 {
                return Err(Error::Unsupported);
            }
            if taken.channel.in_flight() {
                return Err(Error::Busy);
            }
            let max_words = dma::batch_words(max_copies)?;
            if max_words > words.len() {
                return Err(Error::Bounds);
            }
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
            Ok((commands, release))
        })();
        let (commands, release) = match layout {
            Ok(layout) => layout,
            Err(error) => return Err((error, taken, words)),
        };
        Ok(Self {
            taken,
            commands,
            words,
            release,
            completion,
            backings,
            protected,
            max_copies,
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
        if copies.len() > self.max_copies {
            return Err(Error::Bounds);
        }
        let release = self.release.address();
        // Channel::post reinitializes the word before every accepted post.
        const DONE: u32 = 1;
        for copy in copies {
            let source = self.range(copy.source, copy.bytes)?;
            let destination = self.range(copy.destination, copy.bytes)?;
            if source.overlaps(destination) {
                return Err(Error::Invalid);
            }
        }
        let copies = copies.iter().map(|copy| DmaCopy {
            source: copy.source,
            destination: copy.destination,
            bytes: copy.bytes,
            release,
            value: DONE,
        });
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

    /// Collect the accepted COPY. Ready(Ok(())) proves this exact batch
    /// retired. Pending keeps the CPU peer and its ticket live. Polling
    /// without a posted batch yields State; an uncertain device result
    /// retains the ticket and yields Quarantined so X stays unpublished.
    pub fn poll(&mut self) -> Poll<crate::Result<()>> {
        let ticket = self.ticket.ok_or(crate::Error::State)?;
        if !self
            .taken
            .channel
            .poll(ticket)
            .map_err(|_| crate::Error::Quarantined)?
        {
            return Poll::Pending;
        }
        self.ticket = None;
        Poll::Ready(Ok(()))
    }

    /// Recover the checkout and the entire charged command alias after COPY
    /// drains. The owner must also establish Step drainage and stop the AP
    /// before restoring the lease or rebinding the alias for another Step.
    pub fn into_parts(self) -> core::result::Result<(Taken<'channel>, &'a mut [u32]), Self> {
        if self.ticket.is_some() || self.taken.channel.in_flight() {
            return Err(self);
        }
        Ok((self.taken, self.words))
    }
}
