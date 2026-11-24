// SPDX-License-Identifier: MIT
//! Per-slot row data on the existing native round and Memory Commit path.
use super::*;
use modelos_core::memory::state::{self, Commit};

#[derive(Clone, Copy)]
pub(super) struct Group {
    pub work: Work,
    pub index: usize,
    pub request: usize,
    pub bank: usize,
    pub first: u32,
    pub rows: u32,
    pub known: bool,
    pub answer: Option<u32>,
    pub reset: bool,
    pub checkpoint: bool,
}
#[derive(Clone, Copy)]
pub(in crate::flash::runtime) struct NativeBatch {
    pub(super) groups: [Option<Group>; MAX_REQUESTS],
    pub(super) count: usize,
    pub(super) rows: u32,
    pub(super) tokens: [u32; MAX_WINDOW],
    pub(super) positions: [u32; MAX_WINDOW],
    pub(super) previous: [[i32; 2]; MAX_WINDOW],
    pub(super) answers: [u32; MAX_REQUESTS],
    pub(super) cursor: usize,
    pub(super) front: u32,
}
impl NativeBatch {
    pub(super) fn first(&self) -> Group {
        self.groups[0].unwrap()
    }
    pub(super) fn select(&self, r: &mut PromptRound<'_>, index: usize) {
        let g = self.groups[index].unwrap();
        r.request = g.request;
        r.bank = g.bank;
        r.position = g.work.position;
        r.reset = g.reset;
    }
}
impl<'a> FlashSlot<'a> {
    pub(in crate::flash::runtime) fn native_batch_plan(
        &self,
        batch: &[Work],
    ) -> Result<Option<NativeBatch>> {
        let Some(_) = self.native_execution.as_ref() else {
            return Ok(None);
        };
        if batch.is_empty()
            || batch.len() > MAX_REQUESTS
            || self.composition.is_none()
            || self.resident.is_none()
            || self.cpu.is_none()
            || self.filler.is_none()
        {
            return Ok(None);
        }
        if batch.len() == 1
            && self.requests.iter().flatten().count() == 1
            && self.planned != modelos_core::engine::policy::StepRound::Slots
        {
            return Ok(None);
        }
        if self.model().native_state().is_none() {
            return Ok(None);
        }
        self.native_row_plan(batch)
    }
    // Planning reads retained inputs only; execution readiness is checked by
    // native_batch_plan before the ordinary controller enters this path.
    fn native_row_plan(&self, batch: &[Work]) -> Result<Option<NativeBatch>> {
        let frame = self.native_execution.as_ref().ok_or(Error::State)?;
        if batch.is_empty() || batch.len() > MAX_REQUESTS {
            return Err(Error::Invalid);
        }
        let mut plan = NativeBatch {
            groups: [None; MAX_REQUESTS],
            count: 0,
            rows: 0,
            tokens: [0; MAX_WINDOW],
            positions: [0; MAX_WINDOW],
            previous: [[-1; 2]; MAX_WINDOW],
            answers: [0; MAX_REQUESTS],
            cursor: 0,
            front: 0,
        };
        let mut used = [false; MAX_REQUESTS];
        for r in self.requests.iter().flatten() {
            if let Some(bank) = r.bank {
                if bank >= frame.layout().banks as usize {
                    return Err(Error::State);
                }
                used[bank] = true;
            }
        }
        let mut assigned = [false; MAX_REQUESTS];
        for (index, &work) in batch.iter().enumerate() {
            let request = self.slot(work)?;
            let r = self.requests[request].as_ref().ok_or(Error::State)?;
            let known = (work.position as usize) < r.count;
            let needed = work
                .position
                .checked_add(if known { work.count } else { 1 })
                .ok_or(Error::Capacity)?;
            if work.count == 0 || r.packet_cursor != 0 {
                return Err(Error::Invalid);
            }
            if r.frontier >= needed {
                plan.answers[index] = *r.prompt.get(needed as usize).ok_or(Error::State)?;
                continue;
            }
            if work.position != r.frontier || !known && work.count != 1 {
                return Err(Error::State);
            }
            let rows = if known { work.count } else { 1 };
            let end = work.position.checked_add(rows).ok_or(Error::Capacity)?;
            if known && end as usize > r.count
                || end as u64 > self.model().image().description().context
            {
                return Err(Error::Invalid);
            }
            let bank = if let Some(bank) = r.bank {
                bank
            } else {
                used[..frame.layout().banks as usize]
                    .iter()
                    .position(|&v| !v)
                    .ok_or(Error::Capacity)?
            };
            if assigned[bank] {
                return Err(Error::State);
            }
            assigned[bank] = true;
            used[bank] = true;
            self.state_bank(bank).ok_or(Error::State)?;
            if r.bank.is_some() {
                let v = frame
                    .saved_for(bank as u32)
                    .map(|s| s.version)
                    .or_else(|| frame.version(bank as u32))
                    .ok_or(Error::State)?;
                if v.position != u64::from(work.position) {
                    return Err(Error::Stale);
                }
            } else if work.position != 0 {
                return Err(Error::State);
            }
            let first = plan.rows;
            plan.rows = plan.rows.checked_add(rows).ok_or(Error::Capacity)?;
            if plan.rows > frame.layout().window.capacity.min(MAX_WINDOW as u32) {
                return Err(Error::Capacity);
            }
            let mut previous = core::array::from_fn(|i| {
                work.position
                    .checked_sub(2 - i as u32)
                    .map_or(-1, |at| r.prompt[at as usize] as i32)
            });
            for j in 0..rows {
                let row = (first + j) as usize;
                let token = *r
                    .prompt
                    .get((work.position + j) as usize)
                    .ok_or(Error::Capacity)?;
                plan.tokens[row] = token;
                plan.positions[row] = work.position + j;
                plan.previous[row] = previous;
                previous = [previous[1], token as i32];
            }
            plan.groups[plan.count] = Some(Group {
                work,
                index,
                request,
                bank,
                first,
                rows,
                known,
                answer: if known && (end as usize) < r.count {
                    Some(r.prompt[end as usize])
                } else {
                    None
                },
                reset: r.bank.is_none(),
                checkpoint: (end as usize) < r.count && r.checkpoints.due(end as usize),
            });
            plan.count += 1;
        }
        Ok((plan.count != 0).then_some(plan))
    }
    pub(in crate::flash::runtime) fn prepare_native_batch(
        &mut self,
        plan: NativeBatch,
        batch: &'a [Work],
        serial: u64,
        nodes: &mut [Node<'static>],
    ) -> Result<usize> {
        // Only the tracked main-session chain is rewritten here. Other slot
        // state does not grant authority to clear that chain's retained keys.
        let tracked = self.conversation.as_ref().and_then(|c| c.bank());
        let selected = tracked
            .and_then(|bank| {
                plan.groups[..plan.count]
                    .iter()
                    .flatten()
                    .find(|g| g.bank as u32 == bank)
                    .copied()
            })
            .or_else(|| tracked.is_none().then_some(plan.first()));
        if let Some(g) = selected {
            self.conversation_writing(g.request, g.bank, g.work.position)?;
        }
        for g in plan.groups[..plan.count].iter().flatten() {
            if selected.is_none_or(|selected| selected.bank != g.bank) {
                self.conversation_inputs(g.request, g.bank, g.work.position)?;
            }
        }
        let frame = self.native_execution.as_ref().ok_or(Error::State)?;
        let window = unsafe {
            frame.window_rows(
                self.model(),
                &plan.tokens[..plan.rows as usize],
                &plan.positions[..plan.rows as usize],
                false,
                true,
            )
        }?;
        let count = unsafe {
            self.prepare_native_body_grouped(window, batch, serial, nodes, true, Some(plan))
        }?;
        self.filler.ok_or(Error::State)?.open_round(
            false,
            plan.groups[..plan.count].iter().flatten().any(|g| !g.known),
        );
        Ok(count)
    }
    pub(super) fn native_batch_saved(
        &mut self,
        r: &mut PromptRound<'a>,
        nodes: &mut [Node<'static>],
    ) -> Result<RoundStage> {
        let frame = self.native_execution.as_ref().ok_or(Error::State)?;
        let mut plan = r.banked.ok_or(Error::State)?;
        let group = plan.groups[plan.cursor].unwrap();
        let version = unsafe { frame.version_record(group.bank as u32)?.read() };
        version.checkpoint().map_err(|_| Error::State)?;
        frame.remember(group.bank as u32, version)?;
        plan.cursor += 1;
        if plan.cursor < plan.count {
            plan.select(r, plan.cursor);
            r.banked = Some(plan);
            return self.native_state_prelude(r, nodes);
        }
        plan.cursor = 0;
        plan.select(r, 0);
        r.banked = Some(plan);
        r.copied = 0;
        r.phase = Phase::Route;
        self.prompt_program(
            r,
            (1 << S::ATTENTION) | (1 << S::ROUTE) | (1 << S::INPUT) | (1 << S::SHARED),
            &[],
            nodes,
        )
    }
    pub(super) fn native_batch_front(
        &mut self,
        r: &mut PromptRound<'a>,
        nodes: &mut [Node<'static>],
    ) -> Result<RoundStage> {
        let mut plan = r.banked.ok_or(Error::State)?;
        loop {
            if plan.cursor >= plan.count {
                r.banked = Some(plan);
                r.native_tail = None;
                r.phase = Phase::NativeComplete;
                return Ok(RoundStage::COMPLETE);
            }
            let group = plan.groups[plan.cursor].unwrap();
            if plan.front >= group.rows {
                plan.cursor += 1;
                plan.front = 0;
                continue;
            }
            let retained = r.native_tail.as_mut().and_then(|tail| tail.frame.take());
            let Some(mut frame) = (match retained {
                Some(frame) => Some(frame),
                None => unsafe {
                    self.native_execution
                        .as_ref()
                        .ok_or(Error::State)?
                        .mtp(self.model(), group.work)
                }?,
            }) else {
                plan.cursor = plan.count;
                continue;
            };
            plan.select(r, plan.cursor);
            let window = r.window.ok_or(Error::State)?;
            let row = group.first + plan.front;
            let (position, input) = NativeMtpInput::from_target(&window, row)?;
            // Known next inputs are frozen in the window when present. A
            // final prompt row may also carry its prevalidated known answer.
            let known = if group.known && plan.front + 1 < group.rows {
                Some(plan.tokens[(row + 1) as usize])
            } else {
                group.answer
            };
            let token = known.unwrap_or(
                unsafe { window.target_tokens(self.model().image().description().vocab) }?
                    [row as usize],
            );
            frame = unsafe {
                frame.advance(
                    self.model(),
                    Work {
                        position,
                        token,
                        count: 1,
                        ..group.work
                    },
                    0,
                )
            }?;
            let input = if known.is_some() {
                frame.seed_input(input.residual)?
            } else {
                input
            };
            r.native_tail = Some(window::NativeTail {
                frame: Some(frame),
                input: Some(input),
                drafts: 0,
                keep: group.rows,
                caught: 0,
                generated: 0,
                known: group.known,
                lookup: None,
                started: 0,
            });
            r.banked = Some(plan);
            r.phase = Phase::NativeFront;
            return self.prompt_program(r, u32::MAX, &[], nodes);
        }
    }
    pub(super) fn publish_native_batch(&mut self, out: &mut [u32]) -> Result<()> {
        let r = self.native.as_ref().ok_or(Error::State)?;
        let plan = r.banked.ok_or(Error::State)?;
        let window = r.window.ok_or(Error::State)?;
        let frame = self.native_execution.as_ref().ok_or(Error::State)?;
        if out.len() != r.batch.len() {
            return Err(Error::State);
        }
        let target = unsafe { window.target_tokens(self.model().image().description().vocab) }?;
        let tokens = window.inputs().tokens();
        let mut answers = plan.answers;
        let mut commits = [Commit {
            version: core::ptr::null_mut(),
            tokens: core::ptr::null(),
            rows: 0,
            keep: 0,
            position: 0,
        }; MAX_REQUESTS];
        let mut keys = [const { None }; MAX_REQUESTS];
        // Validate every destination and live Request before Memory's single
        // all-record validation/write. Released Requests still consume inputs.
        for (index, group) in plan.groups[..plan.count].iter().flatten().enumerate() {
            let saved = frame.saved_for(group.bank as u32).ok_or(Error::State)?;
            let record = unsafe { frame.version_record(group.bank as u32) }?;
            if saved.version.position != u64::from(group.work.position)
                || unsafe { record.read() } != saved.version
            {
                return Err(Error::Stale);
            }
            let end = group
                .work
                .position
                .checked_add(group.rows)
                .ok_or(Error::Capacity)? as usize;
            if let Ok(request) = self.slot(group.work) {
                if end >= self.requests[request].as_ref().unwrap().prompt.len() {
                    return Err(Error::Capacity);
                }
            }
            answers[group.index] = group
                .answer
                .unwrap_or(target[(group.first + group.rows - 1) as usize]);
            commits[index] = Commit {
                version: record,
                tokens: tokens[group.first as usize..].as_ptr().cast(),
                rows: group.rows,
                keep: group.rows,
                position: u64::from(group.work.position),
            };
            if let Some(cache) = self.conversation.as_ref() {
                keys[index] = Some(unsafe {
                    cache.consumed_inputs(
                        group.bank as u32,
                        saved.version,
                        &tokens[group.first as usize..(group.first + group.rows) as usize],
                    )
                }?);
            }
        }
        if unsafe { state::commit_batch(commits.as_ptr(), plan.count as u32) } != 0 {
            return Err(Error::Invalid);
        }
        if let Some(cache) = self.conversation.as_mut() {
            for key in keys.into_iter().flatten() {
                cache.consumed(key);
            }
        }
        for group in plan.groups[..plan.count].iter().flatten() {
            if let Ok(index) = self.slot(group.work) {
                let request = self.requests[index].as_mut().unwrap();
                let end = (group.work.position + group.rows) as usize;
                if group.answer.is_none() {
                    request.prompt[end] = answers[group.index];
                }
                request.bank = Some(group.bank);
                request.frontier = end as u32;
                request.draft_count = 0;
                request.drafts_at = end as u32;
            }
            frame.release_saved(group.bank as u32);
            frame.published(group.bank as u32);
        }
        out.copy_from_slice(&answers[..out.len()]);
        Ok(())
    }
}

pub(super) fn projected(
    group: Group,
    window: &NativeWindowFrame<'_>,
    frame: &NativeExecutionFrame<'_>,
) -> Result<modelos_core::memory::Version> {
    let saved = frame.saved_for(group.bank as u32).ok_or(Error::State)?;
    if saved.version.position != u64::from(group.work.position)
        || unsafe { frame.version_record(group.bank as u32)?.read() } != saved.version
    {
        return Err(Error::Stale);
    }
    let mut version = saved.version;
    let item = Commit {
        version: &mut version,
        tokens: window.inputs().tokens()[group.first as usize..]
            .as_ptr()
            .cast(),
        rows: group.rows,
        keep: group.rows,
        position: u64::from(group.work.position),
    };
    if unsafe { state::commit_batch(&item, 1) } != 0 {
        return Err(Error::Invalid);
    }
    Ok(version)
}

#[cfg(test)]
#[path = "native_batch_tests.rs"]
pub(in crate::flash::runtime) mod tests;
