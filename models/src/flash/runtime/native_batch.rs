// SPDX-License-Identifier: MIT
//! Per-slot row data on the existing native round and Memory Commit path.
use super::*;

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
}
#[derive(Clone, Copy)]
pub(in crate::flash::runtime) struct NativeBatch {
    pub(super) groups: [Option<Group>; MAX_REQUESTS],
    pub(super) count: usize,
    pub(in crate::flash::runtime) rows: u32,
    pub(super) tokens: [u32; MAX_WINDOW],
    pub(super) positions: [u32; MAX_WINDOW],
    pub(super) previous: [[i32; 2]; MAX_WINDOW],
    pub(super) answers: [u32; MAX_REQUESTS],
    pub(super) cursor: usize,
    pub(super) drafts: u32,
    pub(super) lookup: Option<usize>,
}
impl NativeBatch {
    pub(super) fn select(&self, r: &mut PromptRound<'_>, index: usize) {
        let g = self.groups[index].unwrap();
        r.request = g.request;
        r.bank = g.bank;
        r.position = g.work.position;
        r.reset = g.reset;
    }
}
impl<'a> FlashSlot<'a> {
    /// Plan one shared native row table for a window or a slots round.
    pub(in crate::flash::runtime) fn native_row_plan(
        &self,
        batch: &[Work],
        solo: bool,
        target_rows: u32,
    ) -> Result<Option<NativeBatch>> {
        if batch.is_empty()
            || batch.len() > MAX_REQUESTS
            || !solo && self.model().native_state().is_none()
        {
            return Ok(None);
        }
        let frame = self.native_execution.ok_or(Error::State)?;
        let mut plan = NativeBatch {
            groups: [None; MAX_REQUESTS],
            count: 0,
            rows: 0,
            tokens: [0; MAX_WINDOW],
            positions: [0; MAX_WINDOW],
            previous: [[-1; 2]; MAX_WINDOW],
            answers: [0; MAX_REQUESTS],
            cursor: 0,
            drafts: 0,
            lookup: None,
        };
        let capacity = frame.layout().window.capacity.min(MAX_WINDOW as u32);
        let capacity = if solo {
            capacity.min(self.model().live().max_tokens)
        } else {
            capacity
        };
        let mut used = [false; MAX_REQUESTS];
        for r in self.requests.iter().flatten() {
            if let Some(bank) = r.bank {
                used[bank] = true;
            }
        }
        for (index, &work) in batch.iter().enumerate() {
            let request = self.slot(work)?;
            let r = self.requests[request].as_ref().ok_or(Error::State)?;
            let known = (work.position as usize) < r.count;
            let needed = work
                .position
                .checked_add(if known { work.count } else { 1 })
                .ok_or(Error::Capacity)?;
            if self.request_version(r).position >= u64::from(needed) {
                plan.answers[index] = *r.prompt.get(needed as usize).ok_or(Error::State)?;
                continue;
            }
            let rows = if known { work.count } else if solo { target_rows } else { 1 };
            let bank = if let Some(bank) = r.bank {
                bank
            } else {
                used[..frame.layout().banks as usize]
                    .iter()
                    .position(|&v| !v)
                    .ok_or(Error::Capacity)?
            };
            if solo {
                if self.state_bank(bank).is_none() || work.count == 0
                {
                    return Ok(None);
                }
            }
            let lookup = if solo
                && !known
                && u64::from(work.position) + 2 * MAX_WINDOW as u64
                    <= self.model().image().description().context
            {
                plan.drafts = self.model().live().draft.max_drafts;
                self.lookup.filter(|l| l.request == request && l.at == work.position && rows > 1)
            } else {
                None
            };
            plan.lookup = lookup.map(|l| l.matched);
            let end = work.position.checked_add(rows).ok_or(Error::Capacity)?;
            if solo && known && end as usize > r.count {
                return Ok(None);
            }
            used[bank] = true;
            let first = plan.rows;
            plan.rows = plan.rows.checked_add(rows).ok_or(Error::Capacity)?;
            if plan.rows > capacity {
                return Err(Error::Capacity);
            }
            let mut previous = core::array::from_fn(|i| {
                work.position
                    .checked_sub(2 - i as u32)
                    .map_or(-1, |at| r.prompt[at as usize] as i32)
            });
            for j in 0..rows {
                let row = (first + j) as usize;
                let token = if solo && !known && j != 0 {
                    lookup.map_or(r.drafts[j as usize - 1], |l| l.tokens[j as usize - 1])
                } else {
                    *r.prompt
                        .get((work.position + j) as usize)
                        .ok_or(Error::Capacity)?
                };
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
            });
            plan.count += 1;
        }
        Ok((plan.count != 0).then_some(plan))
    }

    pub(super) fn native_batch_saved(
        &mut self,
        r: &mut PromptRound<'a>,
        nodes: &mut [Node<'static>],
    ) -> Result<RoundStage> {
        let frame = self.native_execution.ok_or(Error::State)?;
        let mut plan = r.banked.ok_or(Error::State)?;
        let group = plan.groups[plan.cursor].unwrap();
        let version = unsafe { frame.version_record(group.bank as u32).read() };
        version.checkpoint().map_err(|_| Error::State)?;
        frame.remember(group.bank as u32, version);
        plan.cursor += 1;
        if plan.cursor < plan.count {
            plan.select(r, plan.cursor);
            r.banked = Some(plan);
            return self.native_bank_state(r, nodes);
        }
        plan.cursor = 0;
        plan.select(r, 0);
        r.banked = Some(plan);
        r.copied = 0;
        self.native_body(r, nodes)
    }
}

#[cfg(test)]
#[path = "native_batch_tests.rs"]
pub(in crate::flash::runtime) mod tests;
