// SPDX-License-Identifier: MIT
//! Captured window acceptance on the original CPU worker queue.
use super::*;
use core::cell::UnsafeCell;

/// Pinned in the existing mutually exclusive MTP scratch. All CPU aliases
/// are resolved before admission; the AP never traverses the Object ledger.
pub(super) struct Verdict {
    serial: u64,
    rows: usize,
    position: u32,
    prompt: bool,
    last: bool,
    span: usize,
    kind: u32,
    candidates: [u32; MAX_WINDOW],
    output: *const i32,
    commit: *mut i32,
    draft: super::super::live::Draft,
    context: u64,
    ports: [*mut i32; 5],
    next_count: usize,
    next: UnsafeCell<[u32; MAX_PREFILL]>,
    picks: UnsafeCell<[u32; MAX_PREFILL]>,
    emitted: UnsafeCell<[u32; MAX_WINDOW]>,
    emitted_count: UnsafeCell<usize>,
}

impl Verdict {
    pub(super) fn prepare<'a>(
        slot: &FlashSlot<'a>,
        round: &Round<'_>,
        serial: u64,
    ) -> Result<&'a Self> {
        if round.rows == 0 || round.rows > MAX_PREFILL || (!round.prompt && round.rows > MAX_WINDOW)
        {
            return Err(Error::Invalid);
        }
        let composition = slot.composition.ok_or(Error::State)?;
        let backing = composition.host(HostBuffer::MtpBatch)?;
        let cpu = unsafe { composition.host_pointer(HostBuffer::MtpBatch) };
        if backing.bytes() < core::mem::size_of::<Self>() as u64
            || cpu.is_null()
            || cpu as usize % core::mem::align_of::<Self>() != 0
        {
            return Err(Error::Capacity);
        }
        let draft = slot.model().live().draft;
        let mut ports = [core::ptr::null_mut(); 5];
        let kind = round.head.map_or(0, |(kind, _)| kind);
        if kind != 0 {
            let max_t = u64::from(draft.max_rows);
            let sizes = [
                max_t * 4,
                2 * max_t * 16,
                2 * max_t * u64::from(draft.heads) * 4,
                8,
                u64::from(draft.max_drafts) * 4,
            ];
            if max_t == 0 || round.span > max_t {
                return Err(Error::Invalid);
            }
            for (i, ((target, port), bytes)) in
                ports.iter_mut().zip(draft.ports).zip(sizes).enumerate()
            {
                if port.bytes < bytes {
                    return Err(Error::Invalid);
                }
                if i < 3 || kind == 3 {
                    *target = slot.port(port.va, bytes)?.cast();
                }
            }
        }
        let mut next = [0; MAX_PREFILL];
        let mut next_count = 0;
        if kind == 2 {
            let request = slot.requests[round.request].as_ref().ok_or(Error::State)?;
            for (t, target) in next.iter_mut().enumerate().take(round.rows) {
                let at = round.position as usize + t + 1;
                if at >= request.count {
                    break;
                }
                *target = request.prompt[at];
                next_count += 1;
            }
        }
        let mut candidates = [0; MAX_WINDOW];
        if !round.prompt {
            candidates[..round.rows].copy_from_slice(&round.tokens[..round.rows]);
        }
        let task = Self {
            serial,
            rows: round.rows,
            position: round.position,
            prompt: round.prompt,
            last: round.last,
            span: round.span as usize,
            kind,
            candidates,
            output: slot
                .port(slot.output_address, round.rows as u64 * 4)?
                .cast(),
            commit: slot.port(slot.model().live().roles.commit.va, 40)?.cast(),
            draft,
            context: slot.model().image().description().context,
            ports,
            next_count,
            next: UnsafeCell::new(next),
            picks: UnsafeCell::new([0; MAX_PREFILL]),
            emitted: UnsafeCell::new([0; MAX_WINDOW]),
            emitted_count: UnsafeCell::new(0),
        };
        // This scratch is not reused until the whole captured Step drains;
        // native/prompt controllers are mutually exclusive with Slot.round.
        unsafe {
            cpu.cast::<Self>().write(task);
            Ok(&*cpu.cast::<Self>())
        }
    }

    /// Caller holds the successful whole-Step retirement proof; the exact
    /// CPU ticket has completed and no worker can write these cells again.
    pub(super) unsafe fn results(&self, serial: u64) -> Result<(&[u32], &[u32])> {
        if serial != self.serial {
            return Err(Error::Stale);
        }
        unsafe {
            Ok((
                &(&*self.picks.get())[..self.rows],
                &(&*self.emitted.get())[..*self.emitted_count.get()],
            ))
        }
    }

    unsafe fn run(&self, rows: modelos_core::resources::Rows) -> Result<()> {
        if rows.first != 0 || rows.count as usize != self.rows {
            return Err(Error::Invalid);
        }
        unsafe {
            let picks = &mut *self.picks.get();
            for (t, pick) in picks.iter_mut().enumerate().take(self.rows) {
                *pick = self.output.add(t).read_volatile() as u32;
            }
            let keep = if self.prompt {
                self.rows
            } else {
                let mut a = 0;
                while a + 1 < self.rows && self.candidates[a + 1] == picks[a] {
                    a += 1;
                }
                a + 1
            };
            let emitted = &mut *self.emitted.get();
            let count = &mut *self.emitted_count.get();
            *count = 0;
            if !self.prompt {
                emitted[..keep].copy_from_slice(&picks[..keep]);
                *count = keep;
            } else if self.last {
                emitted[0] = picks[self.rows - 1];
                *count = 1;
            }
            self.commit.write_volatile(keep as i32);
            self.commit.add(1).write_volatile(keep as i32 - 1);
            for t in 0..8 {
                self.commit.add(2 + t).write_volatile(if t < keep {
                    (self.position as usize + t) as i32
                } else {
                    -1
                });
            }
            if self.kind != 0 {
                let next = &mut *self.next.get();
                if self.kind == 2 {
                    next[self.next_count..self.rows].fill(picks[self.rows - 1]);
                } else {
                    next[..self.rows].copy_from_slice(&picks[..self.rows]);
                }
                let [tok, step, pos, row, drafts] = self.ports;
                let max_t = self.draft.max_rows as usize;
                let heads = self.draft.heads as usize;
                let put = |r: usize, cell: u64| {
                    for (k, v) in [cell, cell + 1, (cell + 1) / 4, cell + 1]
                        .into_iter()
                        .enumerate()
                    {
                        step.add(r * 4 + k).write_volatile(v as i32);
                    }
                    for h in 0..heads {
                        pos.add(r * heads + h).write_volatile(cell as i32);
                    }
                };
                for r in 0..self.span {
                    tok.add(r).write_volatile(next[r.min(self.rows - 1)] as i32);
                    put(r, u64::from(self.position) + r as u64);
                }
                if self.kind == 3 {
                    let a = keep - 1;
                    let start = u64::from(self.position) + a as u64;
                    let steps = (self.draft.max_drafts as usize)
                        .min(max_t - 1)
                        .min(self.context.saturating_sub(start) as usize);
                    put(2 * max_t - 1, start);
                    for j in 1..steps {
                        put(max_t + j - 1, start + j as u64);
                    }
                    for j in 0..self.draft.max_drafts as usize {
                        drafts.add(j).write_volatile(-1);
                    }
                    row.write_volatile(a as i32);
                    row.add(1).write_volatile(0);
                }
            }
            core::sync::atomic::fence(core::sync::atomic::Ordering::SeqCst);
        }
        Ok(())
    }
}

impl FlashSlot<'_> {
    /// The existing dispatcher invokes only its accepted ticket's descriptor.
    pub(crate) fn run_verdict(args: u64, rows: modelos_core::resources::Rows) -> Result<()> {
        if args == 0 || args as usize % core::mem::align_of::<Verdict>() != 0 {
            return Err(Error::Invalid);
        }
        unsafe { (&*(args as *const Verdict)).run(rows) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::sync::atomic::{AtomicU32, Ordering};
    use modelos_core::{
        engine::{CpuKernels, CpuQueue},
        step::{Device, Producer, Release, Rows, Status, Step},
    };

    #[test]
    fn accepted_verdict_waits_for_picks_and_releases_commit_through_original_queue() {
        struct Kernel;
        impl CpuKernels for Kernel {
            fn run(&mut self, kernel: u64, args: u64, rows: Rows) -> core::task::Poll<Result<()>> {
                assert_eq!(kernel, super::super::super::walk::VERDICT);
                core::task::Poll::Ready(FlashSlot::run_verdict(args, rows))
            }
        }
        for (prompt, last, mismatch, cancel, invalid) in [
            (false, false, true, false, false),
            (false, false, false, true, false),
            (true, false, false, false, false),
            (true, true, false, true, false),
            (false, false, false, false, true),
        ] {
            let output = [12, 13, 14];
            let mut commit = [-99; 10];
            let mut tok = [-99; 4];
            let mut metadata = [-99; 32];
            let mut pos = [-99; 16];
            let mut row = [-99; 2];
            let mut drafts = [27; 3];
            let draft = super::super::super::live::Draft {
                ports: [super::super::super::live::Role { va: 0, bytes: 0 }; 6],
                context: 64,
                window: 4,
                heads: 2,
                max_rows: 4,
                max_drafts: 3,
                min_p_bits: 0,
                hc: 0,
                embedding: 0,
            };
            let mut next = [0; MAX_PREFILL];
            next[..2].copy_from_slice(&[42, 43]);
            let task = Verdict {
                serial: 7,
                rows: 3,
                position: 10,
                prompt,
                last,
                span: 4,
                kind: if prompt { 2 } else { 3 },
                candidates: [11, 12, if mismatch { 99 } else { 13 }, 0, 0, 0, 0, 0],
                output: output.as_ptr(),
                commit: commit.as_mut_ptr(),
                draft,
                context: 64,
                ports: [
                    tok.as_mut_ptr(),
                    metadata.as_mut_ptr(),
                    pos.as_mut_ptr(),
                    row.as_mut_ptr(),
                    drafts.as_mut_ptr(),
                ],
                next_count: 2,
                next: UnsafeCell::new(next),
                picks: UnsafeCell::new([0; MAX_PREFILL]),
                emitted: UnsafeCell::new([0; MAX_WINDOW]),
                emitted_count: UnsafeCell::new(0),
            };
            let forward = AtomicU32::new(0);
            let verdict = AtomicU32::new(0);
            let mut queue = CpuQueue::<1>::new();
            let (mut device, mut worker) = queue.split().unwrap();
            let mut step = Step::<1>::open(7, &[]).unwrap();
            step.append(Node {
                device: 0,
                after: &[],
                op: Op::Cpu {
                    kernel: super::super::super::walk::VERDICT,
                    args: &task as *const Verdict as u64,
                    rows: Rows {
                        first: 0,
                        count: if invalid { 2 } else { 3 },
                    },
                    producer: unsafe { Producer::after_prepare(&forward, 7).unwrap() },
                    release: unsafe { Release::after_prepare(&verdict, 7).unwrap() },
                },
            })
            .unwrap();
            step.seal().unwrap();
            assert_eq!(step.post_ready(&mut [&mut device]), Ok(1));
            if cancel {
                step.cancel();
            }
            assert!(!worker.run_one(&mut Kernel));
            assert!(device.poll().unwrap().is_none());
            assert_eq!(commit, [-99; 10]);
            assert_eq!(verdict.load(Ordering::Acquire), 0);
            forward.store(7, Ordering::Release);
            assert!(worker.run_one(&mut Kernel));
            assert_eq!(verdict.load(Ordering::Acquire), 7);
            assert!(!step.is_drained());
            step.complete(0, device.poll().unwrap().unwrap()).unwrap();
            assert_eq!(
                step.status(),
                if invalid {
                    Status::Failed(Error::Invalid)
                } else if cancel {
                    Status::Cancelled
                } else {
                    Status::Complete
                }
            );
            assert!(step.is_drained());
            assert!(device.poll().unwrap().is_none());
            assert!(!worker.run_one(&mut Kernel));
            if invalid {
                assert_eq!(commit, [-99; 10]);
                assert_eq!(tok, [-99; 4]);
                continue;
            }
            let (picks, emitted) = unsafe { task.results(7).unwrap() };
            assert_eq!(picks, &[12, 13, 14]);
            assert!(unsafe { task.results(8) }.is_err());
            let keep = if mismatch { 2 } else { 3 };
            assert_eq!(
                emitted,
                if prompt {
                    if last {
                        &[14][..]
                    } else {
                        &[][..]
                    }
                } else {
                    &picks[..keep]
                }
            );
            assert_eq!(&commit[..2], &[keep as i32, keep as i32 - 1]);
            assert_eq!(
                &commit[2..],
                if mismatch {
                    &[10, 11, -1, -1, -1, -1, -1, -1]
                } else {
                    &[10, 11, 12, -1, -1, -1, -1, -1]
                }
            );
            assert_eq!(
                tok,
                if prompt {
                    [42, 43, 14, 14]
                } else {
                    [12, 13, 14, 14]
                }
            );
            assert_eq!(&metadata[..4], &[10, 11, 2, 11]);
            assert_eq!(&pos[..8], &[10, 10, 11, 11, 12, 12, 13, 13]);
            if prompt {
                assert_eq!(row, [-99; 2]);
                assert_eq!(drafts, [27; 3]);
            } else {
                assert_eq!(row, [keep as i32 - 1, 0]);
                assert_eq!(drafts, [-1; 3]);
                assert_eq!(metadata[28], 10 + keep as i32 - 1);
            }
        }
    }
}
