// SPDX-License-Identifier: MIT
//! Record ordered compute runs and CE transfers in ONE channel pushbuffer.
//! Reuses the sole QMD/List, root, acquire and CAB5 encoders. No allocation,
//! upload, polling, device submission, model policy or alternate owner loop.
use super::{append, read_qmd, write_qmd, Append, CoherentFlag, List};
use crate::gpu::{
    dma::{self, DmaCopy},
    entry::{DriverWindows, Prepared},
    launch::{self, LocalStorage},
    Error, Result,
};

/// Counters and extents of a completely recorded unpublished Program.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Recording {
    pub first_root: u64,
    pub bytes: usize,
    pub words: usize,
    pub kernels: u32,
    pub roots: u32,
    pub copies: u32,
}

pub struct Sequence<'a> {
    stage: &'a mut [u8],
    base: u64,
    push: &'a mut [u32],
    words: usize,
    list: List,
    windows: &'a DriverWindows,
    local: &'a LocalStorage,
    initialize: bool,
    signal: u64,
    final_value: u32,
    next: u32,
    run_value: u32,
    first_root: u64,
    kernels: u32,
    roots: u32,
    copies: u32,
    failed: bool,
}
impl<'a> Sequence<'a> {
    /// All storage is private, owner-charged and unposted. `signal` is one
    /// retained coherent release word. Channel::post initializes it to !value.
    /// Each intermediate producer uses a distinct value and is followed by an
    /// acquire BEFORE a later producer can overwrite it. None equals value or
    /// !value. The tail QMD alone releases value, with no command after its root:
    /// this also proves the FE consumed every push word before reuse is legal.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        stage: &'a mut [u8],
        base: u64,
        push: &'a mut [u32],
        windows: &'a DriverWindows,
        local: &'a LocalStorage,
        signal: u64,
        value: u32,
        initialize: bool,
    ) -> Result<Self> {
        launch::acquire_pushbuffer(signal, value)?;
        if base == 0
            || base & 255 != 0
            || base
                .checked_add(stage.len() as u64)
                .is_none_or(|end| end > 1 << 40)
        {
            return Err(Error::Invalid);
        }
        Ok(Self {
            stage,
            base,
            push,
            words: 0,
            list: List::default(),
            windows,
            local,
            initialize,
            signal,
            final_value: value,
            next: 1,
            run_value: 0,
            first_root: 0,
            kernels: 0,
            roots: 0,
            copies: 0,
            failed: false,
        })
    }
    fn value(&mut self) -> Result<u32> {
        loop {
            let value = self.next;
            self.next = self.next.checked_add(1).ok_or(Error::Bounds)?;
            if value != self.final_value && value != !self.final_value {
                return Ok(value);
            }
        }
    }
    fn words(&mut self, words: &[u32]) -> Result<()> {
        let end = self.words.checked_add(words.len()).ok_or(Error::Bounds)?;
        if end > self.push.len() {
            return Err(Error::Bounds);
        }
        self.push[self.words..end].copy_from_slice(words);
        self.words = end;
        Ok(())
    }
    fn flush(&mut self, wait: bool) -> Result<()> {
        if self.list.count == 0 {
            return Ok(());
        }
        let root = self.list.root;
        if self.roots == 0 && self.initialize {
            self.words(&launch::local_pushbuffer(self.local)?)?;
            self.words(&launch::pushbuffer_with_windows(
                root,
                self.windows.local,
                self.windows.shared,
            )?)?;
        } else {
            self.words(&super::root(root, true)?)?;
        }
        if wait {
            self.words(&launch::acquire_pushbuffer(self.signal, self.run_value)?)?;
        }
        if self.roots == 0 {
            self.first_root = root;
        }
        self.roots = self.roots.checked_add(1).ok_or(Error::Bounds)?;
        self.list = List {
            used: self.list.used,
            ..List::default()
        };
        self.run_value = 0;
        Ok(())
    }
    /// Append one original entry to the current dependent QMD run. Changing
    /// grids/arguments supplies no source code and cannot substitute a module.
    pub fn kernel(
        &mut self,
        entry: &Prepared,
        template: &[u8],
        parameters: &[u8],
        grid: [u32; 3],
        block: [u32; 3],
        shared: u32,
    ) -> Result<()> {
        if self.failed {
            return Err(Error::Invalid);
        }
        let result = self.kernel_inner(entry, template, parameters, grid, block, shared);
        if result.is_err() {
            self.failed = true;
        }
        result
    }
    fn kernel_inner(
        &mut self,
        entry: &Prepared,
        template: &[u8],
        parameters: &[u8],
        grid: [u32; 3],
        block: [u32; 3],
        shared: u32,
    ) -> Result<()> {
        if self.run_value == 0 {
            self.run_value = self.value()?;
        }
        let count = self.kernels.checked_add(1).ok_or(Error::Bounds)?;
        let used = u32::try_from(parameters.len()).map_err(|_| Error::Bounds)?;
        append(
            &mut self.list,
            self.stage,
            self.base,
            entry,
            template,
            parameters,
            &Append {
                parameter_used: used,
                grid,
                block,
                dynamic_shared: shared,
                windows: DriverWindows {
                    local: self.windows.local,
                    shared: self.windows.shared,
                },
                local: *self.local,
                release_address: self.signal,
                release_value: self.run_value,
                first_root: 1,
            },
        )?;
        self.kernels = count;
        Ok(())
    }
    /// Source/destination must be retained actual mappings; callers must also
    /// exclude physical aliases and all command/release storage. This method
    /// encodes virtual copies only, through the one CAB5 encoder.
    pub fn copy(&mut self, source: u64, destination: u64, bytes: u32) -> Result<()> {
        if self.failed {
            return Err(Error::Invalid);
        }
        let result = self.copy_inner(source, destination, bytes);
        if result.is_err() {
            self.failed = true;
        }
        result
    }
    fn copy_inner(&mut self, source: u64, destination: u64, bytes: u32) -> Result<()> {
        let value = self.value()?;
        self.copy_released(source, destination, bytes, self.signal, value, false)
    }
    fn copy_released(
        &mut self,
        source: u64,
        destination: u64,
        bytes: u32,
        release: u64,
        value: u32,
        external: bool,
    ) -> Result<()> {
        let count = self.copies.checked_add(1).ok_or(Error::Bounds)?;
        let copy = DmaCopy {
            source,
            destination,
            bytes,
            release,
            value,
        }
        .build()?;
        let wait = if external {
            launch::acquire_external_pushbuffer(release, value)?
        } else {
            launch::acquire_pushbuffer(release, value)?
        };
        self.flush(true)?;
        self.words(&copy)?;
        self.words(&wait)?;
        self.copies = count;
        Ok(())
    }
    fn flag(&self, flag: &CoherentFlag<'_>) -> Result<()> {
        let address = flag.range().address();
        // As with copy(), the owner also excludes physical aliases, private
        // pushbuffer/local storage and code. This recorder knows staging VA.
        if address == self.signal
            || address < self.base + self.stage.len() as u64 && self.base < address + 4
        {
            return Err(Error::Invalid);
        }
        launch::acquire_external_pushbuffer(address, flag.value())?;
        Ok(())
    }
    /// Publish a CPU-visible H flag from the current compute run's real SYS
    /// completion. The run is closed so later kernels cannot move this release
    /// past its intended producer. Only finish() can release the Step ticket.
    /// Retain this flag and all data writers/readers through actual drainage.
    pub fn publish(&mut self, flag: &CoherentFlag<'_>) -> Result<()> {
        if self.failed {
            return Err(Error::Invalid);
        }
        let result = (|| {
            self.flag(flag)?;
            let at = usize::try_from(self.list.last.ok_or(Error::Invalid)?)
                .map_err(|_| Error::Bounds)?;
            let tail = self.stage.get_mut(at..at + 384).ok_or(Error::Bounds)?;
            let mut q = read_qmd(tail);
            dma::secondary_release(&mut q, flag.range().address(), flag.value(), false)?;
            write_qmd(tail, &q);
            self.flush(true)
        })();
        if result.is_err() {
            self.failed = true;
        }
        result
    }
    /// Wait for a cooperating external CPU/CE producer's X flag in this SAME
    /// pushbuffer. A new compute root after the wait retains the QMD SYS input
    /// barrier and data invalidations; a semaphore packet alone is insufficient.
    /// Producer success remains the enclosing Step's separate result.
    pub fn wait_external(&mut self, flag: &CoherentFlag<'_>) -> Result<()> {
        if self.failed {
            return Err(Error::Invalid);
        }
        let result = (|| {
            self.flag(flag)?;
            let wait = launch::acquire_external_pushbuffer(flag.range().address(), flag.value())?;
            self.flush(true)?;
            self.words(&wait)
        })();
        if result.is_err() {
            self.failed = true;
        }
        result
    }
    /// Copy data and publish its real SYS-flushing CE completion as H. The
    /// existing CAB5 encoder serves RAM inputs and streaming weights alike;
    /// there is no second transport. Consumer data/flag aliases and lifetime
    /// remain the owner's responsibility, exactly as for copy()/publish().
    pub fn copy_publish(
        &mut self,
        source: u64,
        destination: u64,
        bytes: u32,
        flag: &CoherentFlag<'_>,
    ) -> Result<()> {
        if self.failed {
            return Err(Error::Invalid);
        }
        let result = (|| {
            self.flag(flag)?;
            self.copy_released(
                source,
                destination,
                bytes,
                flag.range().address(),
                flag.value(),
                true,
            )
        })();
        if result.is_err() {
            self.failed = true;
        }
        result
    }
    /// The source plan must end in compute. On any prior failure, no Recording
    /// is returned even if a caller ignored the earlier error. Unused private
    /// staging may be dirty; it is never a ready Program.
    pub fn finish(mut self) -> Result<Recording> {
        if self.failed || self.list.count == 0 {
            return Err(Error::Invalid);
        }
        let at =
            usize::try_from(self.list.last.ok_or(Error::Invalid)?).map_err(|_| Error::Bounds)?;
        let tail = self.stage.get_mut(at..at + 384).ok_or(Error::Bounds)?;
        let mut q = read_qmd(tail);
        if q[9] & 1 == 0 || q[17] != self.run_value {
            return Err(Error::Invalid);
        }
        q[17] = self.final_value;
        write_qmd(tail, &q);
        self.flush(false)?;
        Ok(Recording {
            first_root: self.first_root,
            bytes: self.list.used as usize,
            words: self.words,
            kernels: self.kernels,
            roots: self.roots,
            copies: self.copies,
        })
    }
}
