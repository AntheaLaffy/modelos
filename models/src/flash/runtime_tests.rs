// SPDX-License-Identifier: MIT
//! Flash's OS runtime slot: requests it retains, and the round it publishes.
use super::*;
use modelos_core::engine::step::{
    Completion, Device, Op, Posted, Rows, Status, Step, Ticket,
};
use modelos_core::Handle;

extern crate std;

const MAX_PROMPT: usize = 8192;



fn work(handle: u32, request: u32) -> Work {
    Work {
        handle: Handle {
            slot: handle,
        },
        request,
        position: 0,
        token: 1,
        count: 1,
    }
}

impl<'a> FlashSlot<'a> {
    /// A slot with no Image device: request retention and the round's
    /// publication touch neither.
    pub(crate) fn device_less(model: Option<&'a Model<'a>>) -> Self {
        Self {
            composition: None,
            native_execution: None,
            state_banks: [None; MAX_REQUESTS],
            resident: None,
            model,
            device: None,
            requests: [const { None }; MAX_REQUESTS],
            sequences: core::array::from_fn(|_| {
                Some(std::boxed::Box::leak(std::vec![0; MAX_PROMPT].into_boxed_slice()))
            }),
            longest_prompt: MAX_PROMPT,
            request_capacity: MAX_REQUESTS,
            serial: 0,
            registry: modelos_core::image::modules::Registry { entries: &[], functions: &[] },
            storage: None,
            mappings: &[],
            pool_mappings: None,
            program: None,
            retained_programs: Vec::new(),
            command_pools: [const { prompt::ProgramCommands::Fresh }; 4],
            cached_program: None,
            uploaded: core::cell::Cell::new(false),
            native: None,
            draft_outcome: None,
            lookup: None,
            planned: modelos_core::engine::policy::StepRound::Window,
            alone_windows: 0,
            cpu: None,
            copy: None,
            copy_lease: None,
            workers: None,
            walk_round: 0,
            filler: None,
        }
    }
}

#[test]
fn a_request_is_retained_by_value_and_released_by_handle() {
    use modelos_core::model::Runtime as _;
    let mut slot = FlashSlot::device_less(None);
    let prompt = [5u32, 6, 7];
    let w = work(1, 2);
    slot.reserve(w, &prompt, 16).unwrap();
    assert_eq!(slot.prompt(w).unwrap(), &prompt[..], "the retained copy");
    // A prompt past the declared bound is refused.
    let long = [1u32; MAX_PROMPT + 1];
    assert!(slot.reserve(work(3, 4), &long, 16).is_err());
    assert!(slot.reserve(work(5, 6), &[], 16).is_err());
    assert!(slot.reserve(work(7, 8), &prompt, 0).is_err());
    slot.release(w).unwrap();
    assert!(
        slot.prompt(w).is_err(),
        "a released request is not readable"
    );
    assert!(slot.release(w).is_err());
}





struct One {
    ticket: Option<Ticket>,
}
impl Device for One {
    fn post(&mut self, ticket: Ticket, _: &Op<'_>, _: &[Work]) -> Result<Posted> {
        self.ticket = Some(ticket);
        Ok(Posted::Accepted)
    }
    fn poll(&mut self) -> Result<Option<Completion>> {
        Ok(self.ticket.take().map(|ticket| Completion {
            ticket,
            result: Ok(()),
            busy_ns: 0,
        }))
    }
}


/// The parts of the build's `MOSFLC01` container: the directory bytes the
/// graph Image parses. `None` when this host has no model disk.
mod paths {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../tests/support/paths.rs"
    ));
    extern crate std;

const MAX_PROMPT: usize = 8192;
}

pub(crate) fn physical_parts() -> Option<std::vec::Vec<u8>> {
    // `MODELOS_FLASH_PARTS` selects another disk, as the integration tests
    // do; the default is the one `paths.toml` names.
    let path = std::env::var("MODELOS_FLASH_PARTS")
        .unwrap_or_else(|_| paths::flash_parts().to_string_lossy().into_owned());
    physical_parts_from(path)
}

pub(crate) fn physical_parts_from(path: impl AsRef<std::path::Path>) -> Option<std::vec::Vec<u8>> {
    use std::io::{Read, Seek, SeekFrom};
    let mut file = std::fs::File::open(path).ok()?;
    let capacity = file.metadata().ok()?.len();
    let mut header = [0u8; 512];
    file.read_exact(&mut header).ok()?;
    let at = |at: usize| u64::from_le_bytes(header[at..at + 8].try_into().unwrap());
    let (directory, bytes) = (at(48), at(56));
    if &header[..8] != b"MOSFLC01" || directory > capacity || bytes > capacity - directory {
        return None;
    }
    let mut input = std::vec![0; usize::try_from(bytes).ok()?];
    file.seek(SeekFrom::Start(directory)).ok()?;
    file.read_exact(&mut input).ok()?;
    Some(input)
}

/// The G2 probe build, when this host has it: the one Image family with
/// `prefill` templates (505 and 512 rows) and no window wider than 8.





/// Several Requests run one slot round: each gets a state slot of its own,
/// its own row of the window, and - for a Request that has not run yet - a
/// reset of that slot. This is design piece B's "several requests share one
/// Program": the slot port and the window-slots template are the Image's,
/// and the assignment is `FlashSlot::slot_rows`.

#[test]
fn final_prompt_cell_uses_the_exact_one_row_window_after_composed_prefix() {
    let data = physical_parts().expect("Workspace Flash parts");
    let model = crate::flash::Model::parse(&data).unwrap();
    let mut slot = FlashSlot::device_less(Some(&model));
    slot.planned = modelos_core::engine::policy::StepRound::Prefill;
    if model.draft_input().unwrap().is_some() {
        assert!(
            model.facts().rows >= model.prompt().chunk(),
            "v5 admission charges the graph's widest supported prompt"
        );
    }
    assert_eq!(
        slot.composed_rows(),
        0,
        "missing source/bank/CPU bindings offer no graph capacity"
    );
    assert_eq!(slot.shape().prefill, slot.window_rows());
    // The already committed row is answered from the retained sequence.
    let cached = Work { position: 3, token: 17, count: 1, ..work(1, 1) };
    slot.reserve(cached, &[5, 6, 7], 4).unwrap();
    let request = slot.requests[0].as_mut().unwrap();
    request.frontier = 4;
    request.prompt[3..5].copy_from_slice(&[17, 18]);
    assert_eq!(slot.committed_output(cached), Ok(Some(18)));
}

#[test]
fn the_runtime_hands_the_policy_one_outcome_and_retains_its_lookup_drafts() {
    let data = physical_parts().unwrap();
    let model = Model::parse(&data).unwrap();
    let mut slot = FlashSlot::device_less(Some(&model));
    let w = work(1, 1);
    slot.reserve(w, &[5, 6, 7], 16).unwrap();
    let request = slot.requests[0].as_mut().unwrap();
    request.frontier = 3;
    request.prompt[3] = 17;
    slot.draft_outcome = Some(modelos_core::engine::policy::DraftOutcome {
        rows: 3, accepted: 2, ..Default::default()
    });
    assert_eq!(slot.take_outcome().unwrap().accepted, 2);
    assert!(slot.take_outcome().is_none());
    let (history, mtp, capacity) = slot.next_window().unwrap();
    assert_eq!(history, &[5, 6, 7, 17]);
    assert!(mtp.is_empty());
    assert_eq!(capacity, MAX_WINDOW - 1);
    slot.set_lookup(&[19, 23], 3);
    let lookup = slot.lookup.unwrap();
    assert_eq!((lookup.request, lookup.at, lookup.count, lookup.matched), (0, 3, 2, 3));
    assert_eq!(&lookup.tokens[..2], &[19, 23]);
}
