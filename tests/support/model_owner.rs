// SPDX-License-Identifier: MIT
//! Actual Engine load/compiler/Step/Channel path; flags/results are emulated.
use modelos_core::{
    engine::{CpuKernels, CpuQueue, ModelGpu},
    model::runtime::Binding,
    step::{Device, Node, Op, Producer, Release, Rows, Step},
    Engine, Error, Image, Work,
};
use modelos_models::qwen3::execution::Round;
use std::cell::UnsafeCell;
pub(crate) fn ready_batch(work: &[Work]) -> Vec<modelos_core::engine::policy::batch::ReadyRequest> {
    work.iter()
        .map(|work| {
            let prefill = work.position < work.count;
            modelos_core::engine::policy::batch::ReadyRequest {
                key: modelos_core::engine::policy::batch::RequestKey {
                    session: 1,
                    request: work.request,
                    slot: work.handle.slot,
                    generation: work.handle.generation,
                },
                phase: if prefill {
                    modelos_core::engine::policy::batch::ReadyPhase::Prefill
                } else {
                    modelos_core::engine::policy::batch::ReadyPhase::Decode
                },
                position: work.position,
                known_inputs: work.position,
                remaining_prompt: work.count.saturating_sub(work.position),
                remaining_output: 1,
                first_deadline: 0,
                token_interval: 0,
                ready_tokens: if prefill {
                    work.count.saturating_sub(work.position)
                } else {
                    1
                },
                max_proposals: 0,
                committed_version: modelos_core::memory::Version::default(),
            }
        })
        .collect()
}
pub fn activation() -> Step<'static, 1> {
    activation_with_id(9001)
}
fn activation_with_id(id: u64) -> Step<'static, 1> {
    struct Init;
    impl CpuKernels for Init {
        fn run(&mut self, k: u64, a: u64, r: Rows) -> modelos_core::Result<()> {
            assert_eq!((k, a, r.first, r.count), (91, 19, 0, 1));
            Ok(())
        }
    }
    let nodes = [Node {
        device: 0,
        op: Op::Cpu {
            kernel: 91,
            args: 19,
            rows: Rows { first: 0, count: 1 },
            producer: Producer::NONE,
            release: Release::NONE,
        },
        after: &[],
    }];
    let mut step = Step::new(id, &nodes, &[]).unwrap();
    let mut queue = CpuQueue::<1>::new();
    let (mut device, mut worker) = queue.split().unwrap();
    assert_eq!(step.post_ready(&mut [&mut device]), Ok(1));
    assert!(worker.run_one(&mut Init));
    step.complete(0, device.poll().unwrap().unwrap()).unwrap();
    step
}
// Activation's code/weights/initial values and CPU alias-to-Mapping relation
// are emulated by the caller. A completed CPU fixture Step is NOT a device
// initialization receipt. These cases qualify the Rust call path only.
pub fn prompt_length(w: Work, hidden: bool) -> u32 {
    if w.count == 1 && w.position > 0 {
        w.position
    } else {
        w.position + w.count + u32::from(hidden)
    }
}
pub fn drive<'a>(
    binding: impl Into<Binding<'a>>,
    image: Image,
    round: Round<'a>,
    kernels: u32,
    signal: &UnsafeCell<u32>,
    tokens: &[UnsafeCell<i64>],
) {
    drive_with_rejected(binding, image, round, kernels, signal, tokens, &[])
}
pub fn drive_with_rejected<'a>(
    binding: impl Into<Binding<'a>>,
    mut image: Image,
    round: Round<'a>,
    kernels: u32,
    signal: &UnsafeCell<u32>,
    tokens: &[UnsafeCell<i64>],
    rejected: &[Round<'a>],
) {
    drive_observe(
        binding, image, round, kernels, signal, tokens, rejected, false,
    )
}
/// Exercise the same bound model/Step with state projection after Commit.
/// This changes no production mode or export and emulates device bytes only.
pub fn drive_checkpoint<'a>(
    binding: impl Into<Binding<'a>>,
    image: Image,
    round: Round<'a>,
    kernels: u32,
    signal: &UnsafeCell<u32>,
    tokens: &[UnsafeCell<i64>],
) {
    drive_observe(binding, image, round, kernels, signal, tokens, &[], true)
}
fn drive_observe<'a>(
    binding: impl Into<Binding<'a>>,
    mut image: Image,
    round: Round<'a>,
    kernels: u32,
    signal: &UnsafeCell<u32>,
    tokens: &[UnsafeCell<i64>],
    rejected: &[Round<'a>],
    project: bool,
) {
    let sampled = round.plan.sample;
    if sampled
        && round.phase == modelos_core::Phase::Prefill
        && round.work.iter().all(|w| w.position == 0)
    {
        assert!(rejected.is_empty());
        drive_instance(binding, image, round, signal, tokens, false, 1, None);
        return;
    }
    let mut arena: Vec<Work> = vec![round.work[0]; image.bounds().max_batch];
    let key = image.identity();
    image.validate(key).unwrap();
    let mut gpu = ModelGpu::with_binding(binding);
    assert!(!gpu.is_native());
    let invalid = modelos_core::Image::candidate(
        modelos_core::Identity {
            layout: key.layout + 100,
            ..key
        },
        image.bounds(),
    );
    assert_eq!(Engine::load(&mut gpu, &invalid), Err(Error::Invalid));
    assert!(!gpu.is_native());
    Engine::load(&mut gpu, &image).unwrap();
    assert!(gpu.is_native());
    // Wrong architecture data is refused before any read of its payload or
    // mutation of the actual loaded compiler/channel. The next valid round
    // must remain usable through this same model-runtime trait.
    struct Foreign;
    impl modelos_core::model::runtime::RoundSchema for Foreign {
        type Data<'b> = (&'b [u32], u8);
    }
    let foreign = (&[7u32][..], 9u8);
    assert_eq!(
        unsafe {
            gpu.queue_round(modelos_core::model::runtime::Round::borrow::<Foreign>(
                &foreign,
            ))
        },
        Err(Error::Invalid)
    );
    assert!(gpu.current_program().is_none());
    assert_eq!(gpu.channel(), 37);
    unsafe { Engine::bind_batch_storage(&mut gpu, arena.as_mut_ptr(), arena.len()) };
    let hidden = !round.plan.sample;
    let mut scheduled = round.work.to_vec();
    let quantum = round.work.iter().map(|w| w.count).max().unwrap();
    for (w, scheduler) in round.work.iter().zip(scheduled.iter_mut()) {
        let len = prompt_length(*w, hidden);
        scheduler.count = len;
        let mut prompt: Vec<_> = (0..len).map(|i| (i + 7) % image.bounds().vocab).collect();
        let admission = Work {
            position: 0,
            count: len,
            ..*w
        };
        gpu.reserve(admission, &prompt, 1).unwrap();
        let owned = prompt.clone();
        prompt.fill(0);
        assert_eq!(gpu.owned_prompt(*w).unwrap(), &owned);
        assert_eq!(gpu.reserve(admission, &prompt, 1), Err(Error::State));
        if w.position > 0 {
            let n = w.position as usize;
            let version = modelos_core::memory::Version {
                epoch: 1,
                position: n as u64,
                history: [
                    if n < 2 { -1 } else { owned[n - 2] as i32 },
                    owned[n - 1] as i32,
                ],
                valid: 1,
                reserved: 0,
            };
            // Explicit simulated restore of prior KV rows; metadata never stands
            // in for a physical copy or the actual copy/MMU visibility fence.
            unsafe { gpu.restore_request_prefix(*w, &version, &activation()) }.unwrap();
        }
    }

    if round.phase == modelos_core::Phase::Prefill {
        assert_eq!(
            gpu.prefill_quantum(quantum, image.bounds().prefill_quantum, &scheduled),
            Ok(quantum)
        );
    }

    let unrelated = (image.bounds().max_batch > round.work.len()).then_some(Work {
        handle: modelos_core::Handle {
            slot: (image.bounds().max_batch - 1) as u32,
            generation: 1,
        },
        request: u32::MAX,
        position: 0,
        count: 1,
        token: 0,
    });
    if let Some(w) = unrelated {
        gpu.reserve(w, &[7], 1).unwrap();
    }
    let mut wrong_phase = round;
    wrong_phase.phase = if round.phase == modelos_core::Phase::Prefill {
        modelos_core::Phase::Decode
    } else {
        modelos_core::Phase::Prefill
    };
    assert_eq!(
        unsafe { gpu.queue_round(wrong_phase.borrowed()) },
        Err(Error::Invalid)
    );
    if !hidden {
        let mut no_sample = round;
        no_sample.plan.sample = false;
        assert_eq!(
            unsafe { gpu.queue_round(no_sample.borrowed()) },
            Err(Error::Invalid)
        );
    }
    let mut out = vec![u32::MAX; round.work.len()];
    if !project {
        let mut ready = ready_batch(&scheduled);
        assert_eq!(
            gpu.submit_batch(
                1,
                scheduled.len() as u32,
                round.phase,
                &scheduled,
                &mut out,
                &mut ready,
            ),
            Err(Error::State)
        );
    }
    for invalid in rejected {
        unsafe { gpu.queue_round(invalid.borrowed()) }.unwrap();
        let mut ready = ready_batch(&scheduled);
        assert_eq!(
            gpu.submit_batch(
                1,
                scheduled.len() as u32,
                round.phase,
                &scheduled,
                &mut out,
                &mut ready,
            ),
            Err(Error::Invalid)
        );
        assert!(gpu.current_program().is_none());
        assert!(out.iter().all(|&token| token == u32::MAX));
    }

    unsafe { gpu.queue_round(round.borrowed()) }.unwrap();
    let mut stale = scheduled.clone();
    stale[0].count += 1;
    if !project {
        let mut ready = ready_batch(&stale);
        assert_eq!(
            gpu.submit_batch(
                1,
                stale.len() as u32,
                round.phase,
                &stale,
                &mut out,
                &mut ready,
            ),
            Err(Error::Invalid)
        );
    }
    assert!(gpu.current_program().is_none());
    let initial: Vec<_> = round
        .work
        .iter()
        .map(|w| gpu.request_version(*w).unwrap())
        .collect();
    let mut previous = 0;
    // Cancelled whole Step, malformed final result, then a successful retry.
    // Every rejected attempt retains the same consumed prefix until drain.
    for pass in 0..if sampled { 3 } else { 2 } {
        if pass != 0 {
            unsafe { gpu.queue_round(round.borrowed()) }.unwrap();
        }
        let mut ready = ready_batch(&scheduled);
        assert_eq!(
            gpu.submit_batch(
                1,
                scheduled.len() as u32,
                round.phase,
                &scheduled,
                &mut out,
                &mut ready,
            ),
            Ok(false)
        );
        if project {
            assert_eq!(
                gpu.request_checkpoint_layout(round.work[0], modelos_core::model::StateCopy::Save),
                Err(Error::State)
            );
        }
        let info = gpu.current_program().unwrap();
        assert_eq!(info.kernels, kernels);
        assert_eq!(
            info.encoding_reused,
            round.phase == modelos_core::Phase::Decode && sampled && pass == 2,
            "only a drained, matching decode with a separate CPU source may reuse encoding"
        );
        assert_eq!(info.key.program, key.layout);
        assert!(info.key.bindings > previous);
        previous = info.key.bindings;
        assert!(gpu.descriptor_bytes().unwrap().len() > 384);
        if pass == 0 {
            // A transport can retire an unrelated finished Request while the
            // next batch is running. Only current/queued pins stay borrowed.
            assert_eq!(gpu.release(round.work[0]), Err(Error::State));
            if let Some(w) = unrelated {
                gpu.release(w).unwrap();
            }
            gpu.cancel_step().unwrap();
        }
        assert_eq!(gpu.poll_batch(&mut out), Ok(false));
        assert!(out.iter().all(|&t| t == u32::MAX));
        for (w, v) in round.work.iter().zip(&initial) {
            assert_eq!(gpu.request_version(*w).unwrap(), *v);
        }
        assert_eq!(Engine::unload(&mut gpu), Err(Error::State));
        assert_eq!(
            unsafe { gpu.queue_round(round.borrowed()) },
            Err(Error::State)
        );
        assert_ne!(unsafe { std::ptr::read_volatile(signal.get()) }, 91);
        for (i, cell) in tokens.iter().enumerate() {
            unsafe { std::ptr::write_volatile(cell.get(), (17 + i) as i64) }
        }
        if pass == 1 && sampled {
            unsafe {
                std::ptr::write_volatile(
                    tokens[round.work.len() - 1].get(),
                    i64::from(image.bounds().vocab),
                )
            };
        }
        unsafe { std::ptr::write_volatile(signal.get(), 91) };
        if pass == 0 || pass == 1 && sampled {
            assert_eq!(
                gpu.poll_batch(&mut out),
                Err(if pass == 0 {
                    Error::State
                } else {
                    Error::Engine
                })
            );
            assert!(out.iter().all(|&t| t == u32::MAX));
            for (w, v) in round.work.iter().zip(&initial) {
                assert_eq!(gpu.request_version(*w).unwrap(), *v);
            }
        } else {
            assert_eq!(gpu.poll_batch(&mut out), Ok(true));
            if hidden {
                assert!(out.iter().all(|&t| t == 0));
            } else {
                assert_eq!(
                    out,
                    (0..round.work.len())
                        .map(|i| 17 + i as u32)
                        .collect::<Vec<_>>()
                );
            }
            for (w, v) in round.work.iter().zip(&initial) {
                let committed = gpu.request_version(*w).unwrap();
                assert_eq!(committed.position, u64::from(w.position + w.count));
                assert_eq!(committed.epoch, v.epoch + 1);
                let prompt = gpu.owned_prompt(*w).unwrap();
                let n = (w.position + w.count) as usize;
                let expected = if w.position as usize >= prompt.len() {
                    [v.history[1], w.token as i32]
                } else {
                    [
                        if n < 2 { -1 } else { prompt[n - 2] as i32 },
                        prompt[n - 1] as i32,
                    ]
                };
                assert_eq!(committed.history, expected); // NOT sampled 17+i.
                if project {
                    use modelos_core::{memory::Region, model::StateCopy};
                    let layout = gpu
                        .request_checkpoint_layout(*w, StateCopy::Save)
                        .unwrap()
                        .unwrap();
                    assert_eq!(layout.version, committed);
                    let mut schema = vec![0xa5; layout.schema_bytes];
                    let mut regions =
                        vec![Region::default(); layout.space.region_capacity as usize];
                    let short = schema.len() - 1;
                    assert_eq!(
                        gpu.encode_request_checkpoint(
                            *w,
                            StateCopy::Save,
                            &mut schema[..short],
                            &mut regions
                        ),
                        Err(Error::Capacity)
                    );
                    assert!(schema.iter().all(|&b| b == 0xa5));
                    assert!(regions.iter().all(|r| r.bytes == 0));
                    assert_eq!(
                        gpu.encode_request_checkpoint(
                            *w,
                            StateCopy::Save,
                            &mut schema,
                            &mut regions
                        ),
                        Ok(layout)
                    );
                    let mut bytes = 0;
                    for region in regions {
                        assert_eq!(region.offset, bytes);
                        assert!(region.bytes > 0 && region.address != 0);
                        bytes += region.bytes;
                    }
                    assert_eq!(bytes, layout.space.payload_bytes);
                    // The full prompt sampled in one real native Program.
                    // A shorter reusable KV prefix is projected afterwards,
                    // without a second inference round or an earlier Commit.
                    let cut = (committed.position - 1) as u32;
                    assert_eq!(gpu.preferred_prefix_tokens(w.position, cut), Ok(None));
                    let prefix = gpu
                        .request_checkpoint_layout(*w, StateCopy::SavePrefix(cut))
                        .unwrap()
                        .unwrap();
                    assert_eq!(prefix.version.position, u64::from(cut));
                    assert_eq!(prefix.version.epoch, committed.epoch);
                    assert_eq!(
                        prefix.version.history,
                        [
                            prompt[cut as usize - 2] as i32,
                            prompt[cut as usize - 1] as i32
                        ]
                    );
                    assert!(prefix.space.payload_bytes < layout.space.payload_bytes);
                    let mut prefix_schema = vec![0; prefix.schema_bytes];
                    let mut prefix_regions =
                        vec![Region::default(); prefix.space.region_capacity as usize];
                    assert_eq!(
                        gpu.encode_request_checkpoint(
                            *w,
                            StateCopy::SavePrefix(cut),
                            &mut prefix_schema,
                            &mut prefix_regions
                        ),
                        Ok(prefix)
                    );
                    assert_eq!(
                        prefix_regions.iter().map(|r| r.bytes).sum::<u64>(),
                        prefix.space.payload_bytes
                    );
                    assert_eq!(gpu.request_version(*w).unwrap(), committed);
                    assert_eq!(
                        gpu.request_checkpoint_layout(*w, StateCopy::Restore(committed)),
                        Err(Error::State)
                    );
                    println!("actual Image checkpoint port: {} regions/{} KV bytes, committed position{}; no transfer/cache publication",layout.space.region_capacity,bytes,committed.position);
                }
            }
        }
        assert!(gpu.current_program().is_none());
        println!("actual Native Memory begin/drain/abort-or-batchCommit pass{pass}: Image-key{} batch{}; simulated device fence/output",key.layout,round.work.len());
    }
    assert_eq!(
        unsafe { gpu.queue_round(round.borrowed()) },
        Err(Error::Stale)
    );
    for w in round.work {
        gpu.release(*w).unwrap();
        assert!(gpu.owned_prompt(*w).is_err());
        let admission = Work {
            position: 0,
            count: 1,
            ..*w
        };
        assert_eq!(gpu.reserve(admission, &[7], 1), Err(Error::Stale));
    }
    Engine::unload(&mut gpu).unwrap();
    assert!(!gpu.is_native());
    drop(gpu);
}

/// The real Instance owns admission/generation, scheduler count semantics,
/// immutable posted Work, output events, two transport acknowledgements and
/// retirement. Device math/activation remain CPU-emulated, as above.
fn drive_instance<'a>(
    binding: impl Into<Binding<'a>>,
    mut image: Image,
    round: Round<'a>,
    signal: &UnsafeCell<u32>,
    tokens: &[UnsafeCell<i64>],
    automatic: bool,
    output_budget: u32,
    pressure: Option<bool>,
) {
    use modelos_core::{
        Admission, Instance, InstanceState, InstanceWorkspace, InstanceWorkspaceLayout, Policy,
        StepBudget,
    };
    let identity = image.identity();
    image.validate(identity).unwrap();
    let layout = InstanceWorkspaceLayout::for_image(&image).unwrap();
    let mut backing = vec![0u64; layout.bytes.div_ceil(8)];
    let workspace =
        unsafe { InstanceWorkspace::bind(&image, backing.as_mut_ptr().cast(), layout.bytes) }
            .unwrap();
    let gpu = ModelGpu::new();
    let mut cell = Box::<Instance<ModelGpu<'a>>>::new_uninit();
    unsafe { Instance::load_into(cell.as_mut_ptr(), image, gpu, Policy::Deadline, workspace) }
        .unwrap();
    let mut instance = unsafe { cell.assume_init() };
    assert_eq!(instance.state(), InstanceState::Activating);
    // Metadata registration has no native resources. Wrong activation identity
    // must return the SAME Binding and leave this Instance non-ready.
    let (error, binding) = instance
        .bind_model_activation(binding, &activation_with_id(9002))
        .err()
        .unwrap();
    assert_eq!(error, Error::State);
    assert_eq!(instance.state(), InstanceState::Activating);
    assert_eq!(instance.available_admissions(), 0);
    // This fixture's completed CPU Step stands for EMULATED activation only.
    instance
        .bind_model_activation(binding, &activation())
        .ok()
        .unwrap();
    assert_eq!(instance.state(), InstanceState::Ready);
    if let Some(expected_wait) = pressure {
        drive_waiting_cohort(
            &mut instance,
            round.work,
            signal,
            tokens,
            output_budget,
            expected_wait,
        );
        return;
    }
    if automatic && round.work.len() > 1 {
        drive_late_cohort(&mut instance, round.work, signal, tokens, output_budget);
        return;
    }
    let quantum = round.work.iter().map(|w| w.count).max().unwrap();
    instance
        .configure_step_budget(StepBudget {
            prefill_tokens: quantum,
            prefill_batch: round.work.len(),
            decode_batch: round.work.len(),
        })
        .unwrap();
    let mut handles = Vec::new();
    let mut connection = modelos_core::server::stage::Connection::EMPTY;
    for w in round.work {
        assert_eq!(w.token, 0);
        let mut prompt: Vec<_> = (0..w.count)
            .map(|i| (i + 7) % instance.image().bounds().vocab)
            .collect();
        let handle = if automatic {
            use modelos_core::server::{body, serve, stage::Phase as WirePhase};
            let head = b"POST /generate HTTP/1.1\r\n\r\n";
            let mut input = head.to_vec();
            let mut words = vec![
                body::MAGIC,
                body::VERSION,
                (12 + prompt.len() * 4) as u32,
                1,
                w.request,
                w.count,
                2,
            ];
            words.extend_from_slice(&prompt);
            for word in words {
                input.extend_from_slice(&word.to_le_bytes());
            }
            connection.used = true;
            connection.phase = WirePhase::Body;
            connection.session = 41;
            connection.length = head.len();
            connection.body = input.len() - head.len();
            connection.have = input.len();
            assert_eq!(
                connection.instance, 0,
                "start with unresolved/default route identity"
            );
            let mut requests = [body::Request {
                id: 0,
                tokens: 0,
                budget: 0,
                prompt: &[],
            }; 1];
            let mut aligned = vec![0u32; input.len().div_ceil(4)];
            let mut admitted = [modelos_core::Handle {
                slot: 0,
                generation: 0,
            }];
            assert_eq!(
                serve::admit_body(
                    (9, &mut instance),
                    41,
                    0,
                    &mut connection,
                    &mut input,
                    &mut requests,
                    &mut aligned,
                    &mut admitted
                ),
                Ok((1, 0))
            );
            assert_eq!(
                connection.instance, 9,
                "registry owner differs from both Image key and default ordinal0"
            );
            admitted[0]
        } else {
            instance
                .admit(
                    Admission {
                        session: 41,
                        sharing_scope: 0,
                        request: w.request,
                        output: if automatic { 2 } else { 1 },
                        first_deadline: 100,
                        token_interval: 1,
                    },
                    &prompt,
                )
                .unwrap()
        };
        assert_eq!(handle, w.handle);
        prompt.fill(0); // reserve owns the earlier known input.
        handles.push(handle);
    }
    use modelos_core::engine::owner_loop::{self, Candidate, Instance as OwnerInstance};
    let mut candidates = [Candidate {
        id: 1,
        state: 1,
        channel: 37,
        in_flight: 0,
    }];
    let mut owner_events = [None; owner_loop::EVENTS];
    let mut posted = [0; owner_loop::MAX_INSTANCES];
    let mut cursor = 0;
    let mut tick = |held: &mut Instance<ModelGpu<'a>>, now| {
        let pass = owner_loop::pass(
            &mut candidates,
            held,
            |held, id| {
                if id == 1 {
                    Some(held as &mut dyn OwnerInstance)
                } else {
                    None
                }
            },
            &mut owner_events,
            &modelos_core::gpu::runlist::Runlists::empty(),
            &mut posted,
            &mut cursor,
            now,
        )
        .unwrap();
        (pass, owner_events)
    };
    if !automatic {
        unsafe { instance.queue_model_round(round.borrowed()) }.unwrap();
    }
    if automatic {
        let (first, _) = tick(&mut instance, 1);
        assert_eq!((first.posted, first.polled, first.events), (1, 0, 0));
        assert!(instance.step_in_flight());
    } else {
        assert_eq!(instance.submit_step(), Ok(true));
    }
    assert_eq!(
        unsafe { instance.queue_model_round(round.borrowed()) },
        Err(Error::State)
    );
    let mut events = vec![None; round.work.len()];
    if automatic {
        let (p, e) = tick(&mut instance, 2);
        assert_eq!((p.polled, p.posted), (0, 0));
        events.copy_from_slice(&e[..round.work.len()]);
    } else {
        assert_eq!(instance.poll_step(&mut events), Ok(None));
    }
    assert!(events.iter().all(Option::is_none));
    for (i, token) in tokens.iter().enumerate() {
        unsafe { std::ptr::write_volatile(token.get(), 17 + i as i64) }
    }
    unsafe { std::ptr::write_volatile(signal.get(), 91) };
    if automatic {
        let (p, e) = tick(&mut instance, 100);
        assert_eq!(
            (p.polled, p.posted),
            (1, 1),
            "fenced prefill posts its decode through same owner"
        );
        events.copy_from_slice(&e[..round.work.len()]);
    } else {
        assert_eq!(instance.poll_step(&mut events), Ok(Some(round.work.len())));
    }
    for (i, event) in events.iter().enumerate() {
        let event = event.unwrap();
        assert_eq!(event.handle, handles[i]);
        assert_eq!(event.token, 17 + i as u32);
        assert_eq!(event.terminal, !automatic);
        assert!(!event.cancelled);
        assert_eq!(event.sequence, 1);
    }
    if automatic {
        assert_eq!(round.work.len(), 1);
        // The pass acknowledged the canonical first publication and posted
        // decode without queue_model_round or a direct submit_step call.
        assert!(instance.step_in_flight());
        let (p, _) = tick(&mut instance, 101);
        assert_eq!((p.polled, p.posted), (0, 0));
        unsafe {
            std::ptr::write_volatile(tokens[0].get(), 18);
            std::ptr::write_volatile(signal.get(), 91);
        }
        let (p, e) = tick(&mut instance, 102);
        assert_eq!((p.polled, p.posted), (1, 0));
        events.copy_from_slice(&e[..1]);
        let e = events[0].unwrap();
        assert_eq!(
            (e.token, e.sequence, e.terminal, e.cancelled),
            (18, 2, true, false)
        );
    }
    for i in 0..handles.len() {
        if !automatic {
            instance.acknowledge(41, handles[i], 101).unwrap();
        }
        assert_eq!(instance.accounting().live, (handles.len() - i) as u64);
        // The owner's final publication acknowledgement precedes the
        // transport release in both paths; it is never acknowledged twice.
        if automatic {
            // Exercise the production serving release seam, not a second
            // hand-written acknowledgement after the owner's publication.
            struct Transport;
            impl modelos_core::net::Transport for Transport {
                fn accept(&mut self) -> Option<u32> {
                    None
                }
                fn read(&mut self, _: u32, _: &mut [u8]) -> modelos_core::Result<usize> {
                    Ok(0)
                }
                fn write(&mut self, _: u32, bytes: &[u8]) -> modelos_core::Result<usize> {
                    Ok(bytes.len())
                }
                fn eof(&mut self, _: u32) -> bool {
                    false
                }
            }
            impl modelos_core::net::Flush for Transport {
                fn flush(&mut self) -> modelos_core::Result<()> {
                    Ok(())
                }
            }
            use modelos_core::server::serve;
            assert_eq!(connection.instance, 9);
            serve::drain(
                &mut Transport,
                &mut [connection],
                &mut [Vec::new()],
                &events,
                &mut vec![0u8; 1024],
                |_, _| Some(0),
                |id, event| {
                    assert_eq!(id, 9);
                    instance.acknowledge(event.session, event.handle, 103)
                },
            )
            .unwrap();
        } else {
            instance.acknowledge(41, handles[i], 103).unwrap();
        }
    }
    assert_eq!(instance.accounting().live, 0);
    if automatic {
        // Actual model runtime, without an Image/MMU owner in this CPU fixture:
        // detach returns the original Channel but cannot publish a parked state.
        assert_eq!(instance.park(), Err(Error::State));
        instance.quiesce().unwrap();
        assert_eq!(instance.state(), InstanceState::Drained);
        instance.park().unwrap();
        let operation = instance.placement_request().unwrap();
        assert!(!operation.resident);
        assert_eq!(instance.poll_placement(), Ok(false));
        let channel = instance.detach_placement_channel(operation.ticket).unwrap();
        assert!(!channel.in_flight());
        assert_eq!(instance.state(), InstanceState::Parking);
        assert_eq!(instance.available_admissions(), 0);
        assert_eq!(instance.poll_placement(), Ok(false));
    } else {
        instance.quiesce().unwrap();
        instance.retire().unwrap();
        assert_eq!(instance.state(), InstanceState::Retired);
    }
    println!(
        "actual Instance lifecycle: Image-key{} batch{} quantum{}; CPU-emulated device",
        identity.layout,
        round.work.len(),
        quantum
    );
    drop(instance);
    drop(backing);
}

/// Same automatic owner, with the supplied functional completion budget.
pub fn drive_automatic<'a>(
    binding: impl Into<Binding<'a>>,
    image: Image,
    round: Round<'a>,
    signal: &UnsafeCell<u32>,
    tokens: &[UnsafeCell<i64>],
    output_budget: u32,
) {
    drive_instance(
        binding,
        image,
        round,
        signal,
        tokens,
        true,
        output_budget,
        None,
    );
}

/// The real automatic owner handles a new prompt admitted while older rows
/// are in flight. Math and the release word alone are emulated. No manual
/// round or guessed shape is queued after activation.
fn drive_late_cohort<'a>(
    instance: &mut modelos_core::Instance<ModelGpu<'a>>,
    work: &[Work],
    signal: &UnsafeCell<u32>,
    tokens: &[UnsafeCell<i64>],
    output_budget: u32,
) {
    use modelos_core::{
        engine::owner_loop::{self, Candidate, Instance as OwnerInstance},
        Admission,
    };
    let mut handles = Vec::new();
    let admit = |instance: &mut modelos_core::Instance<ModelGpu<'a>>, w: &Work| {
        let prompt: Vec<_> = (0..w.count)
            .map(|i| (i + 7) % instance.image().bounds().vocab)
            .collect();
        instance
            .admit(
                Admission {
                    session: 41,
                    sharing_scope: 0,
                    request: w.request,
                    output: output_budget,
                    first_deadline: 100,
                    token_interval: 1,
                },
                &prompt,
            )
            .unwrap()
    };
    for w in &work[..work.len() - 1] {
        handles.push(admit(instance, w));
    }
    let mut candidates = [Candidate {
        id: 1,
        state: 1,
        channel: 37,
        in_flight: 0,
    }];
    let mut events = vec![None; work.len()];
    let mut posted = [0; owner_loop::MAX_INSTANCES];
    let mut cursor = 0;
    let mut tick = |instance: &mut modelos_core::Instance<ModelGpu<'a>>, now| {
        owner_loop::pass(
            &mut candidates,
            instance,
            |held, id| {
                if id == 1 {
                    Some(held as &mut dyn OwnerInstance)
                } else {
                    None
                }
            },
            &mut events,
            &modelos_core::gpu::runlist::Runlists::empty(),
            &mut posted,
            &mut cursor,
            now,
        )
        .map(|pass| (pass, events.to_vec()))
    };
    let (first, _) = tick(instance, 1).unwrap();
    assert_eq!((first.posted, first.events), (1, 0));
    assert!(instance.step_in_flight());
    handles.push(admit(instance, work.last().unwrap()));
    let mut sequences = vec![0u32; work.len()];
    let mut terminal = vec![false; work.len()];
    let mut mixed = false;
    let mut widest = 0;
    for now in 2..100 {
        for token in tokens {
            unsafe {
                std::ptr::write_volatile(token.get(), 17);
            }
        }
        unsafe {
            std::ptr::write_volatile(signal.get(), 91);
        }
        let (pass, events) =
            tick(instance, now).expect("automatic successor accepts late prefill alongside decode");
        widest = widest.max(pass.events);
        let mut this_terminals = Vec::new();
        for event in events[..pass.events].iter().flatten() {
            let i = handles.iter().position(|h| *h == event.handle).unwrap();
            assert!(!terminal[i]);
            assert!(!event.cancelled);
            assert_eq!(event.token, 17);
            sequences[i] += 1;
            assert_eq!(event.sequence, sequences[i]);
            if event.terminal {
                assert_eq!(event.sequence, output_budget);
                terminal[i] = true;
                this_terminals.push(event.handle);
            }
        }
        // A pass that finished older requests also produced the late prompt's
        // first token: both classes shared the same actual automatic Step.
        mixed |=
            sequences.last() == Some(&1) && sequences[..sequences.len() - 1].iter().any(|n| *n > 1);
        for h in this_terminals {
            instance.acknowledge(41, h, now).unwrap();
        }
        if terminal.iter().all(|done| *done) {
            break;
        }
    }
    assert!(
        terminal.iter().all(|done| *done),
        "every admitted request finishes"
    );
    assert!(mixed, "late prefill is not serialized behind older decodes");
    assert_eq!(
        widest,
        work.len(),
        "one automatic Step publishes the whole declared cohort"
    );
    assert_eq!(instance.accounting().live, 0);
    assert!(!instance.step_in_flight());
    instance.quiesce().unwrap();
    instance.retire().unwrap();
}

/// Use the same native factory/Instance, with the same HTTP admission below.
pub fn drive_automatic_pressure<'a>(
    binding: impl Into<Binding<'a>>,
    image: Image,
    round: Round<'a>,
    signal: &UnsafeCell<u32>,
    tokens: &[UnsafeCell<i64>],
    output_budget: u32,
    expected_wait: bool,
) {
    drive_instance(
        binding,
        image,
        round,
        signal,
        tokens,
        true,
        output_budget,
        Some(expected_wait),
    );
}

fn drive_waiting_cohort<'a>(
    instance: &mut modelos_core::Instance<ModelGpu<'a>>,
    work: &[Work],
    signal: &UnsafeCell<u32>,
    tokens: &[UnsafeCell<i64>],
    budget: u32,
    expected_wait: bool,
) {
    use modelos_core::{
        engine::owner_loop::{self, Candidate, Instance as OwnerInstance},
        server::{
            body, serve,
            stage::{Connection, Phase},
        },
    };
    // The initial compiled shape only describes the first resident wave.
    // Submit the Image's full HTTP cohort through the owner, which chooses
    // every later shape from actual admitted backing, never this template.
    let work: Vec<_> = (0..instance.image().bounds().max_batch)
        .map(|i| Work {
            request: i as u32 + 1,
            ..work[i % work.len()]
        })
        .collect();
    let mut connections = vec![Connection::EMPTY; work.len()];
    let mut inputs = Vec::new();
    for (index, w) in work.iter().enumerate() {
        let mut words = vec![
            body::MAGIC,
            body::VERSION,
            (3 + w.count) * 4,
            1,
            w.request,
            w.count,
            budget,
        ];
        words.extend((0..w.count).map(|i| (i + 7) % instance.image().bounds().vocab));
        let mut input = vec![0u8; 1 + 4 * words.len()];
        input[0] = b'H';
        for (at, word) in words.iter().enumerate() {
            input[1 + at * 4..1 + at * 4 + 4].copy_from_slice(&word.to_le_bytes());
        }
        let c = &mut connections[index];
        c.used = true;
        c.phase = Phase::Body;
        c.length = 1;
        c.body = input.len() - 1;
        c.have = input.len();
        c.session = 1000 + index as u64;
        c.arrival = 1;
        inputs.push(input);
    }
    let original = inputs.clone();
    let mut requests = [body::Request {
        id: 0,
        tokens: 0,
        budget: 0,
        prompt: &[],
    }; 1];
    let mut scratch = vec![0u32; work.iter().map(|w| w.count as usize + 7).max().unwrap()];
    let mut handles = [modelos_core::Handle {
        slot: 0,
        generation: 0,
    }; 1];
    let mut candidates = [Candidate {
        id: 1,
        state: 1,
        channel: 37,
        in_flight: 0,
    }];
    let mut events = vec![None; work.len()];
    let mut posted = [0; owner_loop::MAX_INSTANCES];
    let mut cursor = 0;
    let mut sequences = vec![0u32; work.len()];
    let mut admitted = 0;
    let mut completed = 0;
    let mut waited = false;
    let mut widest = 0;
    let steps = work
        .iter()
        .map(|w| u64::from(w.count) + u64::from(budget))
        .sum::<u64>()
        + 2;
    for now in 1..steps {
        for index in 0..connections.len() {
            if !matches!(connections[index].phase, Phase::Body | Phase::Adopt) {
                continue;
            }
            scratch.fill(0xdeadbeef);
            let (n, refused) = serve::admit_body(
                (1, instance),
                connections[index].session,
                now,
                &mut connections[index],
                &mut inputs[index],
                &mut requests,
                &mut scratch,
                &mut handles,
            )
            .unwrap();
            admitted += n;
            waited |= refused != 0;
            if n == 0 {
                assert_eq!(connections[index].phase, Phase::Adopt);
            }
        }
        for token in tokens {
            unsafe {
                std::ptr::write_volatile(token.get(), 17);
            }
        }
        unsafe {
            std::ptr::write_volatile(signal.get(), 91);
        }
        let pass = owner_loop::pass(
            &mut candidates,
            instance,
            |held, id| {
                if id == 1 {
                    Some(held as &mut dyn OwnerInstance)
                } else {
                    None
                }
            },
            &mut events,
            &modelos_core::gpu::runlist::Runlists::empty(),
            &mut posted,
            &mut cursor,
            now,
        )
        .unwrap();
        widest = widest.max(pass.events);
        for event in events[..pass.events].iter().flatten() {
            let index = (event.session - 1000) as usize;
            assert_eq!(connections[index].phase, Phase::Stream);
            assert_eq!(event.request, work[index].request);
            sequences[index] += 1;
            assert_eq!(event.sequence, sequences[index]);
            assert!(!event.cancelled);
            assert_eq!(event.token, 17);
            if event.terminal {
                assert_eq!(event.sequence, budget);
                instance
                    .acknowledge(event.session, event.handle, now)
                    .unwrap();
                connections[index].phase = Phase::Response;
                connections[index].live = 0;
                completed += 1;
            }
        }
        if completed == work.len() {
            break;
        }
    }
    assert_eq!(
        waited, expected_wait,
        "reservation pressure follows selected physical capacity"
    );
    if !expected_wait {
        assert_eq!(
            widest,
            work.len(),
            "the actual owner publishes the full resident cohort"
        );
    }
    assert_eq!(admitted, work.len());
    assert_eq!(completed, work.len());
    assert_eq!(sequences, vec![budget; work.len()]);
    assert_eq!(inputs, original);
    assert_eq!(instance.accounting().live, 0);
    assert!(!instance.step_in_flight());
    println!("actual Image HTTP pressure: admitted={admitted} completed={completed} outputs={} widest={widest}; math/MMU emulated",sequences.iter().sum::<u32>());
    instance.quiesce().unwrap();
    instance.retire().unwrap();
}

/// Repeated real automatic Native submissions over fresh logical Requests.
/// GPU execution/results alone are emulated; input ownership, metadata,
/// original commands, serials and Version commits use the production owner.
pub fn drive_prefill_replays<'a>(
    binding: impl Into<Binding<'a>>,
    mut image: Image,
    round: Round<'a>,
    signal: &UnsafeCell<u32>,
    tokens: &[UnsafeCell<i64>],
    rows: &[u32],
) {
    assert_eq!(round.work.len(), 1);
    image.validate(image.identity()).unwrap();
    let mut arena = vec![round.work[0]; image.bounds().max_batch];
    let mut gpu = ModelGpu::with_binding(binding);
    Engine::load(&mut gpu, &image).unwrap();
    unsafe { Engine::bind_batch_storage(&mut gpu, arena.as_mut_ptr(), arena.len()) };
    let mut previous_key = 0;
    for (index, &count) in rows.iter().enumerate() {
        let work = Work {
            handle: modelos_core::Handle {
                slot: 0,
                generation: index as u32 + 1,
            },
            request: index as u32 + 1,
            position: 0,
            token: 0,
            count,
        };
        let prompt: Vec<u32> = (0..count)
            .map(|n| (n + index as u32 + 7) % image.bounds().vocab)
            .collect();
        gpu.reserve(work, &prompt, 1)
            .unwrap_or_else(|e| panic!("replay {index}, {count} prompt tokens: {e:?}"));
        assert_eq!(gpu.owned_prompt(work).unwrap(), prompt.as_slice());
        let before = gpu.request_version(work).unwrap();
        assert_eq!(
            gpu.prefill_quantum(count, image.bounds().prefill_quantum, &[work]),
            Ok(count)
        );
        let mut output = [u32::MAX];
        let mut ready = ready_batch(&[work]);
        assert_eq!(
            gpu.submit_batch(
                1,
                1,
                modelos_core::Phase::Prefill,
                &[work],
                &mut output,
                &mut ready,
            ),
            Ok(false)
        );
        let info = gpu.current_program().unwrap();
        if index == 0 || index > 0 && rows[index - 1] != count {
            assert!(
                !info.encoding_reused,
                "a new shape rebuilds the original command program"
            );
        } else if index >= 2 {
            assert!(
                info.encoding_reused,
                "same drained automatic prefill reuses immutable encoding"
            );
        }
        assert!(info.key.bindings > previous_key);
        previous_key = info.key.bindings;
        assert!(
            info.copies > 0,
            "descriptor/input upload still belongs to this Program"
        );
        assert_eq!(gpu.poll_batch(&mut output), Ok(false));
        assert_eq!(output, [u32::MAX]);
        assert_eq!(gpu.request_version(work).unwrap(), before);
        assert_eq!(Engine::unload(&mut gpu), Err(Error::State));
        unsafe {
            std::ptr::write_volatile(tokens[0].get(), 17 + index as i64);
            std::ptr::write_volatile(signal.get(), 91);
        }
        assert_eq!(gpu.poll_batch(&mut output), Ok(true));
        assert_eq!(output, [17 + index as u32]);
        let committed = gpu.request_version(work).unwrap();
        assert_eq!(committed.position, u64::from(count));
        assert_eq!(committed.epoch, before.epoch + 1);
        assert_eq!(
            committed.history,
            [
                prompt[count as usize - 2] as i32,
                prompt[count as usize - 1] as i32
            ]
        );
        gpu.release(work).unwrap();
        assert!(gpu.owned_prompt(work).is_err());
        assert!(gpu.current_program().is_none());
    }
    Engine::unload(&mut gpu).unwrap();
}
