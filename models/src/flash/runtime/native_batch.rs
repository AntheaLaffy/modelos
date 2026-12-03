// SPDX-License-Identifier: MIT
//! Per-slot row data on the existing native round and Memory Commit path.
use super::*;

#[derive(Clone, Copy)]
pub(super) struct Group {
    pub work: Work,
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
    pub(in crate::flash::runtime) rows: u32,
    pub(super) tokens: [u32; MAX_WINDOW],
    pub(super) positions: [u32; MAX_WINDOW],
    pub(super) previous: [[i32; 2]; MAX_WINDOW],
    pub(super) drafts: u32,
    pub(super) lookup: Option<usize>,
}
impl<'a> FlashSlot<'a> {
    /// Fill the owner-planned native row table for a window or slots round.
    /// The Planner has admitted these input intervals and total row capacity.
    pub(in crate::flash::runtime) fn native_row_plan(
        &self,
        batch: &[Work],
        round: modelos_core::engine::policy::StepRound,
        target_rows: u32,
        drafts: u32,
    ) -> Result<NativeBatch> {
        let solo = round == modelos_core::engine::policy::StepRound::Window;
        let prompt = round == modelos_core::engine::policy::StepRound::Prefill;
        let mut plan = NativeBatch {
            groups: [None; MAX_REQUESTS],
            rows: 0,
            tokens: [0; MAX_WINDOW],
            positions: [0; MAX_WINDOW],
            previous: [[-1; 2]; MAX_WINDOW],
            drafts,
            lookup: None,
        };
        let mut used = [false; MAX_REQUESTS];
        for bank in self.requests.iter().flatten().filter_map(|r| r.bank)
            .chain(self.native.iter().flat_map(|r| r.groups.iter().flatten().map(|g| g.bank))) {
            used[bank] = true;
        }
        for (index, &work) in batch.iter().enumerate() {
            let request = work.handle.slot as usize;
            let r = self.requests[request].as_ref().ok_or(Error::State)?;
            let known = (work.position as usize) < r.count;
            let rows = if known { work.count } else if solo { target_rows } else { 1 };
            let preceding = self.native.as_ref().and_then(|r| r.groups.iter().flatten().find(|g| g.work.handle == work.handle));
            let bank = preceding.map(|g| g.bank).or_else(|| r.select_bank(self.native_execution.layout().banks as usize, |bank| used[bank]))
                .ok_or(Error::Capacity)?;
            let lookup = if solo && !known {
                self.lookup.filter(|l| l.request == request && l.at == work.position && rows > 1)
            } else {
                None
            };
            plan.lookup = lookup.map(|l| l.matched);
            let end = work.position + rows;
            used[bank] = true;
            let first = plan.rows;
            plan.rows += rows;
            let mut previous = core::array::from_fn(|i| {
                work.position
                    .checked_sub(2 - i as u32)
                    .map_or(-1, |at| r.prompt[at as usize] as i32)
            });
            for j in 0..if prompt { 0 } else { rows } {
                let row = (first + j) as usize;
                let token = if solo && !known && j != 0 {
                    if lookup.is_none() && self.next_drafts(work).is_some() { 0 } else { lookup.map_or(r.drafts[j as usize - 1], |l| l.tokens[j as usize - 1]) }
                } else if !known { work.token } else {
                    r.prompt[(work.position + j) as usize]
                };
                plan.tokens[row] = token;
                plan.positions[row] = work.position + j;
                plan.previous[row] = previous;
                previous = [previous[1], token as i32];
            }
            plan.groups[index] = Some(Group {
                work,
                bank,
                first,
                rows,
                known,
                answer: if known && (end as usize) < r.count {
                    Some(r.prompt[end as usize])
                } else {
                    None
                },
                reset: r.bank.is_none() && preceding.is_none(),
            });
        }
        Ok(plan)
    }
}

#[cfg(test)]
#[path = "native_batch_tests.rs"]
pub(in crate::flash::runtime) mod tests;
