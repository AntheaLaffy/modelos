// SPDX-License-Identifier: MIT
//! Flash's OS runtime slot: requests it retains, and the round it publishes.
use super::*;
use crate::flash::forward::{Expert, Forward, Phase as ForwardPhase};
use crate::flash::prompt_step::{self, Stage};
use crate::flash::weights::Geometry;
use modelos_core::engine::prompt::{MAX_LAYERS, MAX_STAGES};
use modelos_core::engine::step::{
    Completion, Device, Op, Posted, Producer, Release, Rows, Status, Step, Ticket,
};
use modelos_core::Handle;

extern crate std;

#[path = "runtime/native_held_tests.rs"]
mod native_held;

fn geometry() -> Geometry {
    // Two layers, so the planner's stage list has a full-attention layer
    // and a recurrence, which is enough to prove the publication order.
    Geometry {
        layers: 2,
        n: 64,
        hc: 1,
        lr: 1,
        s: 1,
        hk: 1,
        hv: 1,
        zv: 1,
        conv: 1,
        experts: 2,
        top_k: 1,
        ff: 128,
        heads: 2,
        kv_heads: 1,
        head_dim: 32,
        idx_heads: 1,
        idx_dim: 16,
        idx_top_k: 1,
        attention_interval: 2,
        rope_dims: 32,
        eps: 1e-6,
        rope_base: 10000.0,
        ple_scale: 0,
        attn_scale: 0,
    }
}

fn work(handle: u32, request: u32) -> Work {
    Work {
        handle: Handle {
            slot: handle,
            generation: 1,
        },
        request,
        position: 0,
        token: 1,
        count: 1,
    }
}

fn slot<'a>() -> FlashSlot<'a> {
    // No Image and no device: request retention and the round's publication
    // are the parts that touch neither.
    FlashSlot {
        activation_id: 6,
        composition: None,
        native_execution: None,
        conversation: None,
        restore_needed: None,
        restore_step: None,
        join_writer: modelos_core::engine::policy::join_split,
        state_banks: [None; MAX_REQUESTS],
        resident: None,
        model: None,
        output: None,
        output_address: 0,
        device: None,
        requests: [const { None }; MAX_REQUESTS],
        longest_prompt: MAX_PROMPT,
        request_capacity: MAX_REQUESTS,
        prepared: None,
        stages: [Stage {
            layer: 0,
            program: 0,
            kind: crate::flash::Layer::Gdn,
        }; MAX_STAGES],
        walks: [Expert::EMPTY; MAX_LAYERS],
        serial: 0,
        registry: None,
        storage: None,
        mappings: &[],
        pool_mappings: None,
        program: None,
        mtp_programs: [None, None],
        mtp_storage: [None, None],
        passes: 0,
        uploaded: core::cell::Cell::new(false),
        round: None,
        native: None,
        draft_outcome: None,
        lookup: None,
        planned: modelos_core::engine::policy::StepRound::Window,
        alone_windows: 0,
        cpu: None,
        walk_round: 0,
        filler: None,
    }
}

#[test]
fn a_request_is_retained_by_value_and_released_by_handle() {
    use modelos_core::model::Runtime as _;
    let mut slot = slot();
    let prompt = [5u32, 6, 7];
    let w = work(1, 2);
    slot.reserve(w, &prompt, 16).unwrap();
    assert_eq!(slot.prompt(w).unwrap(), &prompt[..], "the retained copy");
    // The same handle twice is a different request's collision, not a re-add.
    assert!(slot.reserve(w, &prompt, 16).is_err());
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

#[test]
fn an_admitted_request_always_fits_the_storage() {
    use modelos_core::model::Runtime as _;
    // `reserve` copies the prompt into a fixed array and takes one slot of a
    // fixed table, so the limits it admits against can never exceed them. The
    // Image's own numbers are the input; the array is the ceiling.
    let mut slot = slot();
    slot.longest_prompt = usize::MAX;
    slot.request_capacity = usize::MAX;
    assert_eq!(slot.longest_prompt, usize::MAX, "the field is the limit");
    // A prompt one past the array is refused by the guard, not copied past it.
    assert!(slot
        .reserve(work(1, 1), &[1u32; MAX_PROMPT + 1], 4)
        .is_err());
    for i in 0..MAX_REQUESTS as u32 {
        slot.reserve(work(i, i), &[1u32], 4).unwrap();
    }
    assert!(slot.reserve(work(50, 50), &[1u32], 4).is_err());
}

#[test]
fn the_slot_holds_exactly_its_declared_requests() {
    use modelos_core::model::Runtime as _;
    let mut slot = slot();
    for i in 0..MAX_REQUESTS as u32 {
        slot.reserve(work(i, i), &[1u32], 4).unwrap();
    }
    assert!(
        slot.reserve(work(99, 99), &[1u32], 4).is_err(),
        "the bound holds"
    );
    slot.release(work(0, 0)).unwrap();
    slot.reserve(work(99, 99), &[1u32], 4).unwrap();
}

#[test]
fn a_round_publishes_one_node_per_stage_in_order() {
    use modelos_core::model::{Round, Runtime as _};
    let g = geometry();
    let mut stages = [prompt_step::Stage {
        layer: 0,
        program: 0,
        kind: crate::flash::Layer::Gdn,
    }; 32];
    let count = prompt_step::stages(&g, 0, &mut stages).unwrap();
    let stages = &stages[..count];
    let rows = Rows { first: 0, count: 1 };
    // One walk per Expert stage, which `Forward::new` requires.
    let walks = std::vec![
        Expert {
            kernel: 1,
            args: 0,
            producer: Producer::NONE,
            release: Release::NONE,
        };
        stages.iter().filter(|s| s.kind == crate::flash::Layer::Expert).count()
    ];
    let forward = Forward::new(g, stages, &walks, ForwardPhase::Decode, rows).unwrap();
    let mut slot = slot();
    let round = Round::borrow::<crate::flash::forward::FlashRound>(&forward);
    unsafe { slot.queue(round) }.unwrap();
    assert!(!slot.is_idle(), "a queued round is the slot's work");
    // Queueing twice before a prepare is a state error, not a silent replace.
    let again = Round::borrow::<crate::flash::forward::FlashRound>(&forward);
    assert!(unsafe { slot.queue(again) }.is_err());

    let batch = [work(1, 2)];
    let mut nodes: [Node<'static>; 32] = [Node {
        device: 0,
        op: Op::Gpu {
            program: 0,
            segment: 0,
            bindings: 0,
        },
        after: &[],
    }; 32];
    let published = slot
        .prepare(Phase::Decode, &batch, 1, &mut nodes)
        .expect("the model's own round is published");
    assert_eq!(
        published, count,
        "one node per stage, in the planner's order"
    );
    for index in 0..published {
        let expected_gpu = !matches!(stages[index].kind, crate::flash::Layer::Expert);
        assert_eq!(
            matches!(nodes[index].op, Op::Gpu { .. }),
            expected_gpu,
            "stage {index} keeps its kind"
        );
        assert_eq!(
            nodes[index].device,
            usize::from(!expected_gpu),
            "an Expert stage is the CPU queue"
        );
        if index == 0 {
            assert!(
                nodes[index].after.is_empty(),
                "the first Op waits on nothing"
            );
        } else {
            assert_eq!(nodes[index].after, &[(index - 1) as u16], "the chain");
        }
        if let Op::Gpu { program, .. } = nodes[index].op {
            assert_eq!(
                program,
                u64::from(stages[index].program),
                "the stage's own program"
            );
        }
    }
    assert!(
        slot.is_idle(),
        "a published round leaves the slot's staging empty"
    );
}

#[test]
fn a_round_drains_only_when_it_is_fenced_and_the_batch_matches() {
    use modelos_core::model::Runtime as _;
    let nodes = [Node {
        device: 0,
        op: Op::Gpu {
            program: 0,
            segment: 0,
            bindings: 0,
        },
        after: &[],
    }];
    let batch = [work(1, 2)];
    let mut step = Step::<1>::new(4, &nodes, &batch).unwrap();
    let mut slot = slot();
    let mut out = [0u32; 1];
    // Before the device fence there is no retirement proof.
    assert!(unsafe { step.retirement() }.is_none());
    device_post_and_complete(&mut step);
    assert_eq!(step.status(), Status::Complete);
    // Draining with an output of the wrong length is refused.
    let mut short = [0u32; 2];
    let collected = || unsafe { step.retirement() }.unwrap().ok().unwrap();
    assert!(slot.retire(Err(collected().reject(Error::Invalid)), &mut short).is_err());
    // Not publishing is a clean drain; publishing needs the output cells,
    // which a slot built without an Image behind it does not have.
    slot.retire(Err(collected().reject(Error::Invalid)), &mut out).unwrap();
    assert!(slot.retire(Ok(collected()), &mut out).is_err());
}

#[test]
fn publishing_is_refused_without_the_os_output_cells() {
    use modelos_core::model::Runtime as _;
    // The cells are the OS's: bound at `initialize_output` and handed to the
    // slot at bind time. A slot without them can drain a round but cannot
    // report a token, which is the state between activation and bind.
    let nodes = [Node {
        device: 0,
        op: Op::Gpu {
            program: 0,
            segment: 0,
            bindings: 0,
        },
        after: &[],
    }];
    let batch = [work(1, 2)];
    let mut step = Step::<1>::new(11, &nodes, &batch).unwrap();
    device_post_and_complete(&mut step);
    let mut slot = slot();
    let mut out = [0u32; 1];
    let proof = unsafe { step.retirement() }.unwrap();
    assert!(
        slot.retire(proof, &mut out).is_err(),
        "no cells to publish"
    );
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

fn device_post_and_complete(step: &mut Step<'_, 1>) {
    let mut one = One { ticket: None };
    step.post_ready(&mut [&mut one]).unwrap();
    let completion = one.poll().unwrap().unwrap();
    step.complete(0, completion).unwrap();
}

/// The parts of the build's `MOSFLC01` container: the directory bytes the
/// graph Image parses. `None` when this host has no model disk.
mod paths {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../tests/support/paths.rs"
    ));
    extern crate std;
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
fn probe_g2_parts() -> Option<std::vec::Vec<u8>> {
    std::fs::read(
        "/workspaces/core/g2-probe/cold-w8-slots-prefill-r10/strata-model-initialization.bin",
    )
    .ok()
}

#[test]
fn a_prompt_wider_than_every_window_selects_the_prefill_template() {
    use modelos_core::model::Runtime as _;
    // A Family with `prefill` templates must reach them: the window kinds
    // stop at 8 rows, so a longer prompt's round is only servable if the
    // selection and the round's own bound both see the prefill kind.
    let Some(input) = probe_g2_parts() else {
        std::eprintln!("no G2 probe Image; the prefill selection case did not run");
        return;
    };
    let model = Model::parse(&input).expect("the probe Image is admitted");
    let slot = FlashSlot::device_less(6, &model);
    // This Image's Live port carries 8 token rows (tok 32 B), so a *window*
    // round is 8 rows wide: `stage_inputs` stages it into that port. That is
    // not a prefill's bound — a prefill's rows are the copies the runtime
    // stages itself — so `largest_window` reports the widest round the Image
    // can run, which is its 512-row prefill.
    assert_eq!(model.live().roles.tok.bytes / 4, 8, "the probe port's rows");
    assert_eq!(slot.largest_window().expect("a round shape exists"), 512);
    // 512 rows has its own template, and anything between 9 and 505 takes
    // the 505-row one rather than failing at the window's 8.
    for (rows, expected) in [(9u32, 505u32), (505, 505), (512, 512)] {
        let index = slot
            .template_for(rows)
            .expect("a template holds these rows");
        let template = model
            .image()
            .graphs
            .get(index)
            .expect("the index is a template");
        assert_eq!(
            template.kind(),
            modelos_core::image::TEMPLATE_PREFILL,
            "rows {rows}"
        );
        assert_eq!(
            template.rows(),
            expected,
            "the fewest rows that holds {rows}"
        );
    }
    // One row past the widest template still refuses.
    assert!(
        slot.template_for(513).is_err(),
        "no template holds 513 rows"
    );
}

#[test]
fn a_prefill_round_is_wider_than_the_port_it_never_writes() {
    use modelos_core::model::Runtime as _;
    // The boot's own defect: a 128-token prompt walked 93 four-row window
    // rounds and timed out (`…1795115974227958649`, `ROLE_GRAPH_ROUND
    // template=3 rows=4`). A prefill round's rows go through the template's
    // own packets into its own roles, so the port's 8 rows bound a window and
    // nothing else. This asserts the two numbers that make that round legal:
    // the selected template is wider than the port, and the round storage
    // holds it.
    let Some(input) = probe_g2_parts() else {
        std::eprintln!("no G2 probe Image; the prefill width case did not run");
        return;
    };
    let model = Model::parse(&input).expect("the probe Image is admitted");
    let slot = FlashSlot::device_less(6, &model);
    let port = model.live().roles.tok.bytes / 4;
    let index = slot.template_for(128).expect("a 128-row round is servable");
    let template = model
        .image()
        .graphs
        .get(index)
        .expect("the index is a template");
    assert_eq!(template.kind(), modelos_core::image::TEMPLATE_PREFILL);
    assert!(
        u64::from(template.rows()) > port,
        "the prefill is wider than the port: {} vs {}",
        template.rows(),
        port
    );
    assert!(
        template.rows() as usize <= MAX_PREFILL,
        "the round storage holds it"
    );
}

#[test]
fn the_admitted_prompt_is_the_images_own_context() {
    use modelos_core::model::Runtime as _;
    // The Image declares the positions it can hold, which is the whole of
    // what a prompt may fill. A storage-length clamp would shorten it
    // silently, admitting a prompt the Image allows only up to the array's
    // old 4096 and refusing the rest.
    let Some(input) = physical_parts() else {
        std::eprintln!("no Flash model disk; the context case did not run");
        return;
    };
    let model = Model::parse(&input).expect("the build's own Flash Image is admitted");
    let facts = model.facts();
    let bounds = modelos_core::engine::objects::Envelope::declared(
        &modelos_core::image::Envelope {
            key: facts.key,
            bytes: facts.bytes,
            layers: facts.layers,
            hidden: facts.hidden,
            kv_heads: facts.kv_heads,
            vocab: facts.vocab,
            family: facts.family,
            programs: facts.programs,
            sequence: facts.sequence,
            output: facts.output,
            batch: facts.batch,
            rows: facts.rows,
        },
        0,
    )
    .expect("the declared envelope");
    let image = Image::graph(&facts, bounds.weights_device).expect("a graph Image identity");
    let declared =
        usize::try_from(model.image().description().context).expect("a declared context");
    let mut slot = FlashSlot::device_less(6, &model);
    slot.load(&image).expect("the build's own Image loads");
    assert_eq!(
        slot.longest_prompt,
        declared - 1,
        "every declared position but the next token's"
    );
    assert_eq!(
        slot.request_capacity,
        model.live().slots.count as usize,
        "the Live port's own slots"
    );
    // The last row the Image admits is a prompt this slot stores and hands back.
    let longest = std::vec![7u32; slot.longest_prompt];
    slot.reserve(work(1, 1), &longest, 4)
        .expect("the Image's own longest prompt is admitted");
    assert_eq!(
        slot.prompt(work(1, 1)).expect("the retained copy").len(),
        longest.len()
    );
    slot.release(work(1, 1)).unwrap();
    assert!(
        slot.reserve(work(2, 2), &std::vec![7u32; slot.longest_prompt + 1], 4)
            .is_err(),
        "one position past the Image's context is refused"
    );
}

#[test]
fn the_slots_image_is_the_one_the_model_parsed() {
    use modelos_core::model::Runtime as _;
    let Some(input) = physical_parts() else {
        std::eprintln!("no Flash model disk; the format case still ran");
        return;
    };
    let model = Model::parse(&input).expect("the build's own Flash Image is admitted");
    let facts = model.facts();
    let bounds = modelos_core::engine::objects::Envelope::declared(
        &modelos_core::image::Envelope {
            key: facts.key,
            bytes: facts.bytes,
            layers: facts.layers,
            hidden: facts.hidden,
            kv_heads: facts.kv_heads,
            vocab: facts.vocab,
            family: facts.family,
            programs: facts.programs,
            sequence: facts.sequence,
            output: facts.output,
            batch: facts.batch,
            rows: facts.rows,
        },
        0,
    )
    .expect("the declared envelope");
    let image = Image::graph(&facts, bounds.weights_device).expect("a graph Image identity");
    let mut slot = FlashSlot::device_less(6, &model);
    slot.validate_image(&image)
        .expect("the Image the model parsed is its own");
    // `Identity` is placement-blind, so two placements of the same weights
    // share it: the format and the placement are both the runtime's to
    // compare, not something `identity()` names.
    let moved = Image::graph(&facts, bounds.weights_device + 4096).expect("a second placement");
    assert_eq!(moved.identity(), image.identity());
    assert_ne!(moved.bounds().weights_device, image.bounds().weights_device);
    slot.validate_image(&moved)
        .expect("an identity check alone accepts either placement");
}

/// Several Requests run one slot round: each gets a state slot of its own,
/// its own row of the window, and - for a Request that has not run yet - a
/// reset of that slot. This is design piece B's "several requests share one
/// Program": the slot port and the window-slots template are the Image's,
/// and the assignment is `FlashSlot::slot_rows`.
#[test]
fn several_requests_share_one_slot_round() {
    use modelos_core::model::Runtime as _;
    let Some(input) = physical_parts() else {
        std::eprintln!("no Flash model disk; the slot round did not run");
        return;
    };
    let model = Model::parse(&input).expect("the build's own Flash Image is admitted");
    let live = model.live();
    // The Image's own slots, and the window-slots template that runs one
    // row of each: a round of several Requests needs both.
    let slots = live.slots.count as usize;
    // Flash's canonical Image is Strata's baseline configuration, one slot
    // (STRATA_QSA_SLOTS=1); a multi-slot Image (MODELOS_FLASH_PARTS) runs it.
    if slots < 2 {
        std::eprintln!("this Image declares {slots} state slot(s); the slot round needs several");
        return;
    }
    let mut slot = FlashSlot::device_less(6, &model);
    // The capacity is read at `load`, from the Image it validates.
    let facts = model.facts();
    let bounds = modelos_core::engine::objects::Envelope::declared(
        &modelos_core::image::Envelope {
            key: facts.key,
            bytes: facts.bytes,
            layers: facts.layers,
            hidden: facts.hidden,
            kv_heads: facts.kv_heads,
            vocab: facts.vocab,
            family: facts.family,
            programs: facts.programs,
            sequence: facts.sequence,
            output: facts.output,
            batch: facts.batch,
            rows: facts.rows,
        },
        0,
    )
    .expect("the declared envelope");
    let image = Image::graph(&facts, bounds.weights_device).expect("a graph Image identity");
    slot.load(&image).expect("the model's own Image loads");
    assert_eq!(slot.request_capacity, slots, "the Image's own slots");
    // Two Requests with prompts, each wanting its first row.
    let first = work(1, 1);
    let second = work(2, 2);
    slot.reserve(first, &[5u32, 6, 7], 4).unwrap();
    slot.reserve(second, &[8u32, 9], 4).unwrap();
    // The rule itself: one row of every live Request, each in a slot of its
    // own, and a Request that has not run naming its slot for the reset.
    let mut banks = [None; MAX_SLOTS];
    let mut reset = [0usize; MAX_SLOTS];
    let mut resets = 0usize;
    slot.slot_rows(&mut banks, &mut reset, &mut resets)
        .expect("two Requests fit");
    let taken: std::vec::Vec<usize> = banks
        .iter()
        .enumerate()
        .filter(|(_, b)| b.is_some())
        .map(|(k, _)| k)
        .collect();
    assert_eq!(taken.len(), 2, "one row each");
    assert_ne!(taken[0], taken[1], "each Request is in its own slot");
    assert!(taken.iter().all(|&k| k < slots), "every slot is declared");
    assert_eq!(resets, 2, "both Requests are new, so both slots are reset");
    assert_eq!(
        &reset[..2],
        &taken[..],
        "each reset names the slot it clears"
    );
    // Each row is that Request's own first token, at its frontier.
    for (r, (_, at, token)) in banks.iter().flatten().copied().enumerate() {
        let expected = if r == 0 { 5 } else { 8 };
        assert_eq!(at, 0, "request {r} runs its first row");
        assert_eq!(token, expected, "request {r} stages its own first token");
    }
    // A Request past its own limit leaves no row: the slot window's row
    // count is the live Requests', and a Request with nothing left is not
    // one of them.
    for request in [first, second] {
        if let Some(held) = slot
            .requests
            .iter_mut()
            .flatten()
            .find(|r| r.work.handle == request.handle)
        {
            held.frontier = 1000;
        }
    }
    let mut banks = [None; MAX_SLOTS];
    let mut reset = [0usize; MAX_SLOTS];
    let mut resets = 0usize;
    slot.slot_rows(&mut banks, &mut reset, &mut resets)
        .expect("no live rows is not an error");
    assert!(
        banks.iter().all(|b| b.is_none()),
        "no Request has a row left"
    );
}

#[test]
fn a_slot_builds_the_round_itself_when_none_was_queued() {
    use modelos_core::model::Runtime as _;
    // The scheduler queues a round only when something else has already
    // built one. Flash's own build is what makes a request servable when
    // nothing did, so `prepare` must produce the same stage-for-stage list
    // from the geometry alone.
    let Some(input) = physical_parts() else {
        std::eprintln!("no Flash model disk; the automatic round did not run");
        return;
    };
    let model = Model::parse(&input).expect("the build's own Flash Image is admitted");
    let geometry = model
        .prompt()
        .weights()
        .geometry()
        .expect("a parsed geometry");
    let mut slot = FlashSlot::device_less(6, &model);
    let batch = [work(1, 2)];
    let mut nodes: [Node<'static>; MAX_STAGES] = [Node {
        device: 0,
        op: Op::Gpu {
            program: 0,
            segment: 0,
            bindings: 0,
        },
        after: &[],
    }; MAX_STAGES];
    let published = slot
        .prepare(Phase::Decode, &batch, 3, &mut nodes)
        .expect("the slot builds its own round");
    let mut planned = [Stage {
        layer: 0,
        program: 0,
        kind: crate::flash::Layer::Gdn,
    }; MAX_STAGES];
    let count = prompt_step::stages(&geometry, 1, &mut planned).unwrap();
    assert_eq!(published, count, "the planner's own stage count");
    // The stages are the planner's, in its order, with the same device split
    // and the same program ordinal for every GPU stage.
    for index in 0..published {
        let expert = matches!(planned[index].kind, crate::flash::Layer::Expert);
        match nodes[index].op {
            Op::Gpu { program, .. } => {
                assert!(!expert, "stage {index} is an Expert stage");
                assert_eq!(
                    program,
                    u64::from(planned[index].program),
                    "stage {index}'s program"
                );
            }
            Op::Cpu { kernel, .. } => {
                assert!(expert, "stage {index} is not an Expert stage");
                // The zero walk names kernel 0; resolution fills the real one.
                assert_eq!(kernel, 0, "the walk the slot has not resolved yet");
            }
            _ => panic!("stage {index} is neither a program nor a walk"),
        }
        assert_eq!(
            nodes[index].device,
            usize::from(expert),
            "stage {index}'s device"
        );
    }
    assert!(slot.is_idle(), "the staging is empty after publication");
}

#[test]
fn final_prompt_cell_uses_the_exact_one_row_window_after_composed_prefix() {
    let data = physical_parts().expect("Workspace Flash parts");
    let model = crate::flash::Model::parse(&data).unwrap();
    let mut slot = FlashSlot::device_less(73, &model);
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
    assert_eq!(slot.shape().prefill, slot.largest_window().unwrap());
    let index = slot.template_for(1).unwrap();
    let template = model.image().graphs.get(index).unwrap();
    assert_eq!(template.rows(), 1);
    assert_eq!(template.kind(), modelos_core::image::TEMPLATE_WINDOW);
}

/// `note` writes into one fixed buffer per line; `swapped=` is the twelfth
/// field of the widest line and item 15's F2 check reads it. At the 320 the
/// buffer held before, the value lost seven digits and the newline, so the
/// next line's text was glued onto the `checks` line.
#[test]
fn note_lines_fit_the_buffer_they_are_written_into() {
    let widest = |line: &mut [u8]| {
        let values = [
            (b"".as_slice(), u64::MAX),
            (b" bad_y=", 0),
            (b" reads=", u64::MAX),
            (b" refused=", 0),
            (b" plan_us=", u64::MAX),
            (b" fill_us=", u64::MAX),
            (b" compute_us=", u64::MAX),
            (b" gpu_us=", u64::MAX),
            (b" first_us=", 0),
            (b" gpu_share=", u64::MAX),
            (b" tail_skipped=", u64::MAX),
            (b" swapped=", u64::MAX),
        ];
        let at = note_line(line, b"ROLE_GRAPH_ROUND checks bad_x=", &values);
        assert!(at <= line.len(), "line needs {at} bytes of {}", line.len());
        assert_eq!(line[at - 1], b'\n', "a line always ends");
        at
    };
    // Sixteen digits for every value: the widest this call can be.
    let mut line = [0u8; NOTE_LINE];
    let at = widest(&mut line);
    assert_eq!(&line[..at], b"ROLE_GRAPH_ROUND checks bad_x=ffffffffffffffff bad_y=0000000000000000 reads=ffffffffffffffff refused=0000000000000000 plan_us=ffffffffffffffff fill_us=ffffffffffffffff compute_us=ffffffffffffffff gpu_us=ffffffffffffffff first_us=0000000000000000 gpu_share=ffffffffffffffff tail_skipped=ffffffffffffffff swapped=ffffffffffffffff\n");
    // The 320-byte buffer this replaced truncated `swapped` and ate the
    // newline: the same call into it must differ, so this test would have
    // caught that.
    let mut small = [0u8; 320];
    let at = widest(&mut small);
    assert_eq!(small[at - 1], b'\n', "the cut line still ends");
    assert!(at < NOTE_LINE, "the old size cut this line short");
}
