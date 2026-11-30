// SPDX-License-Identifier: MIT
//! Registry metadata ownership only. The allocation port is the boot's own
//! typed `platform::objects` pool; a test provisions one RAM range and gets
//! the same object numbers, the same `Capacity`/`Busy` refusals and the same
//! direct-map alias a guest sees.
use super::*;
extern crate std;
use self::std::boxed::Box;
/// The registry is one process-wide list and `NEXT`, so a test that publishes
/// an Entry and a test that asserts the list is empty cannot interleave. It is
/// the pool's lock too: both hold live objects in the same table.
use crate::platform::objects::SERIAL;
/// The pool is one table too, and its ranges may not overlap, so each test
/// names its own range. 16 MiB holds every Entry and workspace here.
const RAM_BYTES: usize = 16 << 20;
/// The pool stores physical addresses and the caller adds the boot's direct
/// map base, so a host range is registered at `pointer - DIRECT`: the alias
/// the pool hands back is the host allocation itself.
fn provision() {
    use crate::memory::Range;
    extern crate std;
    use self::std::{sync::Mutex, vec, vec::Vec};
    /// One range per test, kept alive: the pool does not own the host bytes,
    /// and a dropped range would leave a live object pointing at freed pages.
    static RANGES: Mutex<Vec<usize>> = Mutex::new(Vec::new());
    unsafe {
        let mut ranges = RANGES.lock().unwrap_or_else(|e| e.into_inner());
        let bytes = vec![0u64; RAM_BYTES / 8].into_boxed_slice();
        let pointer = bytes.as_ptr() as u64;
        core::mem::forget(bytes);
        // A host test's base is zero, so a host pointer IS a physical
        // address and the pool hands back the allocation it was given.
        ranges.push(pointer as usize);
        crate::platform::objects::add_ram(Range {
            address: pointer,
            bytes: RAM_BYTES as u64,
        })
        .unwrap();
    }
}
fn image() -> Image {
    use crate::{Envelope, Identity};
    let id = Identity {
        weights: [1; 32],
        code: [2; 32],
        layout: 1,
        platform: 1,
        adapter: 0,
    };
    let b = Envelope {
        host: 2590,
        device: 2590,
        weights_host: 20,
        weights_device: 20,
        request_host: 10,
        request_device: 10,
        max_prompt: 16,
        max_output: 16,
        max_sequence: 32,
        vocab: 100,
        max_batch: 257,
        prefill_quantum: 16,
    };
    let mut image = Image::candidate(id, b);
    image.validate(id).unwrap();
    image
}

#[cfg(feature = "kernel")]
#[test]
fn resource_facts_follow_the_same_logical_instance_and_clear_without_state_change() {
    unsafe {
        use crate::image::activation::resources::{Dependencies, ReadyFacts};

        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        provision();
        let img = image();
        let id = prepare(1, Policy::Deadline, move |engine| {
            engine.load(&img)?;
            Ok((1, img))
        })
        .unwrap();
        let facts = ReadyFacts {
            instance: id,
            instance_generation: id,
            activation_generation: 9,
            grant: None,
            unmet: Dependencies::ACTIVATION,
        };
        let before = get(id).unwrap().state();
        assert_eq!(resource_facts(id), Ok(None));
        assert_eq!(publish_resource_facts(id, Some(facts)), Ok(()));
        assert_eq!(resource_facts(id), Ok(Some(facts)));
        assert_eq!(get(id).unwrap().state(), before);

        let wrong = ReadyFacts {
            instance: id + 1,
            ..facts
        };
        assert_eq!(publish_resource_facts(id, Some(wrong)), Err(Error::Stale));
        assert_eq!(resource_facts(id), Ok(Some(facts)));
        // The same retirement refusal that can retain an AP's runtime must
        // retain its actual resource publication. It is still this Instance.
        assert_eq!(crate::engine::stop_for(id), Err(Error::State));
        assert_eq!(get(id).unwrap().state(), before);
        assert_eq!(resource_facts(id), Ok(Some(facts)));

        struct Fenced;
        impl crate::engine::objects::ActivationStep for Fenced {
            fn activation_id(&self) -> u64 {
                9
            }
            fn activation_batch_empty(&self) -> bool {
                true
            }
            fn activation_state(&self) -> crate::ActivationState {
                crate::ActivationState::Complete
            }
        }
        get(id).unwrap().complete_activation(&Fenced).unwrap();
        crate::engine::stop_for(id).unwrap();
        assert_eq!(get(id).unwrap().state(), InstanceState::Retired);
        assert_eq!(resource_facts(id), Ok(None));
        destroy(id).unwrap();
    }
}

#[test]
fn activation_uses_the_model_owner_pass_and_preserves_its_ready_instances() {
    unsafe {
        use std::{cell::RefCell, rc::Rc, vec::Vec};
        let activation = |id: u64, turns: Rc<RefCell<Vec<u64>>>| -> Box<dyn FnMut(u64) -> bool> {
            Box::new(move |now| {
                assert_eq!(get(id).unwrap().state(), InstanceState::Ready);
                let mut turns = turns.borrow_mut();
                turns.push(now);
                turns.len() == 1
            })
        };
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        provision();
        let img = image();
        let id = prepare(1, Policy::Deadline, move |engine| {
            engine.load(&img)?;
            Ok((1, img))
        })
        .unwrap();
        struct Fenced;
        impl crate::engine::objects::ActivationStep for Fenced {
            fn activation_id(&self) -> u64 {
                1
            }
            fn activation_batch_empty(&self) -> bool {
                true
            }
            fn activation_state(&self) -> crate::engine::objects::ActivationState {
                crate::engine::objects::ActivationState::Complete
            }
        }
        // Host execution uses an explicit completed activation proof, as do the
        // original Instance tests; registration itself must never imply Ready.
        get(id).unwrap().complete_activation(&Fenced).unwrap();
        let turns = Rc::new(RefCell::new(Vec::new()));
        let mut live = crate::engine::OwnerLive::new();
        let mut turn = activation(id, turns.clone());
        let actual = crate::gpu::runlist::Runlists::of(
            [
                crate::gpu::channel::Engine::Compute,
                crate::gpu::channel::Engine::Copy,
            ]
            .into_iter(),
        )
        .with_preemption(|_| Some(crate::gpu::runlist::Preemption::Fence));
        assert!(live
            .install_activation_with_scheduling(Box::new(move |now, runlists, copy, schedule| {
                assert_eq!(copy.preferred, if now == 10 { None } else { Some(1) });
                assert_eq!(
                    schedule.priority,
                    now == 10 && !cfg!(feature = "no-runlist-priority")
                );
                assert_eq!(
                    schedule.preemption,
                    now == 10 && !cfg!(feature = "no-compute-preemption")
                );
                assert_eq!(
                    copy.independent,
                    now == 10 && !cfg!(feature = "no-copy-engines")
                );
                *runlists = actual;
                turn(now)
            }))
            .is_ok());
        // A replacement cannot discard the owner of an accepted activation.
        let mut replacement = activation(id, turns.clone());
        let rejected = live
            .install_activation_with_scheduling(Box::new(move |now, _, _, _| replacement(now)))
            .err()
            .unwrap();
        drop(rejected);
        let first = crate::engine::pass_once(&mut live, 10).unwrap();
        assert!(first.activation && first.active());
        assert_eq!(
            live.runlists.get(0).unwrap().preemption,
            crate::gpu::runlist::Preemption::Fence
        );
        assert_eq!(
            live.runlists.get(1).unwrap().engine,
            crate::gpu::runlist::Engine::Copy(0)
        );
        assert!(
            live.runlists.get(2).is_none(),
            "same activation supplies actual channel count before dispatch"
        );
        assert_eq!((first.events, first.posted, first.lost), (0, 0, 0));
        assert!(live.published(&first).is_empty());
        assert_eq!(live.copy_table.preferred, first.free_copy);
        assert_eq!(first.free_copy, Some(1));
        live.copy_table.independent = false;
        live.schedule_table = crate::engine::policy::schedule::Table {
            priority: false,
            preemption: false,
        };
        let next = crate::engine::pass_once(&mut live, 20).unwrap();
        assert!(!next.activation && !next.active());
        assert_eq!(&*turns.borrow(), &[10, 20]);
        assert_eq!(get(id).unwrap().state(), InstanceState::Ready);
        get(id).unwrap().quiesce().unwrap();
        get(id).unwrap().retire().unwrap();
        destroy(id).unwrap();
    }
}

#[test]
fn copies_and_load_of_an_unheld_image_register_before_the_actual_activation_fence() {
    unsafe {
        use crate::engine::owner::loading::{Queue, Select, State};
        struct Fenced;
        impl crate::engine::objects::ActivationStep for Fenced {
            fn activation_id(&self) -> u64 {
                11
            }
            fn activation_batch_empty(&self) -> bool {
                true
            }
            fn activation_state(&self) -> crate::ActivationState {
                crate::ActivationState::Complete
            }
        }
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        provision();
        assert!(next(0).unwrap().is_none());
        let header = crate::image::Envelope {
            key: 17,
            bytes: 1 << 20,
            layers: 8,
            hidden: 512,
            kv_heads: 2,
            vocab: 1000,
            family: 1,
            programs: 12,
            sequence: 32,
            output: 16,
            batch: 2,
            rows: 4,
        };
        let mut queue = Queue::new();
        queue.publish(7, 17, b"runtime-image").unwrap();
        queue.publish(3, 18, b"other-image").unwrap();
        let before = crate::platform::objects::free_bytes();
        assert_eq!(queue.load(Select::Key(99)), Err(Error::Stale));
        assert_eq!(
            queue.copy_configured(
                Some(99),
                crate::engine::policy::schedule::Class::default(),
                None
            ),
            Err(Error::Stale)
        );
        assert_eq!(crate::platform::objects::free_bytes(), before);
        for copy in [false, true] {
            // No registry Instance holds this published Image at entry.
            assert!(next(0).unwrap().is_none());
            let op = if copy {
                queue
                    .copy_configured(
                        None,
                        crate::engine::policy::schedule::Class::Batch,
                        Some(u64::MAX),
                    )
                    .unwrap()
            } else {
                queue.load(Select::Name(b"runtime-image")).unwrap()
            };
            assert_eq!(
                op.source, 7,
                "default source is catalogue order, not device or newest registry id"
            );
            assert_eq!(op.state, State::Queued);
            assert_eq!(op.instance, 0);
            if !copy {
                assert_eq!(queue.load(Select::Key(17)).unwrap().operation, op.operation);
            }
            queue.begin(op.operation).unwrap();
            let id = queue
                .register(
                    op.operation,
                    super::super::Header::Native(&header),
                    b"runtime-image",
                    1 << 18,
                    Policy::Deadline,
                )
                .unwrap();
            assert_eq!(image_key(id).unwrap(), 17);
            assert_eq!(is_copy(id), copy);
            assert_eq!(workload_class(id), Ok(op.class));
            assert_eq!(op.vram_share, copy.then_some(u64::MAX));
            assert_eq!(vram_share(id), Ok(if copy { u64::MAX } else { 0 }));
            // A share set at creation is the operator's.
            assert_eq!(explicit_vram_share(id), Ok(copy.then_some(u64::MAX)));
            assert_eq!(
                op.class,
                if copy {
                    crate::engine::policy::schedule::Class::Batch
                } else {
                    crate::engine::policy::schedule::Class::Latency
                }
            );
            assert_eq!(get(id).unwrap().state(), InstanceState::Activating);
            assert_eq!(queue.get(op.operation).unwrap().state, State::Loading);
            assert_eq!(queue.complete(op.operation), Err(Error::State));
            assert_eq!(
                queue.register(
                    op.operation,
                    super::super::Header::Native(&header),
                    b"runtime-image",
                    1 << 18,
                    Policy::Deadline
                ),
                Err(Error::State)
            );
            get(id).unwrap().complete_activation(&Fenced).unwrap();
            queue.complete(op.operation).unwrap();
            let done = queue.get(op.operation).unwrap();
            assert_eq!(done.state, State::Ready);
            assert_eq!(done.instance, id);
            if copy {
                let name = std::format!("native-copy-{id}");
                assert_eq!(id_by_name(name.as_bytes()), Ok(id));
            }
            get(id).unwrap().quiesce().unwrap();
            get(id).unwrap().retire().unwrap();
            destroy(id).unwrap();
        }
        let failed = queue
            .copy_configured(
                Some(3),
                crate::engine::policy::schedule::Class::default(),
                None,
            )
            .unwrap();
        queue.begin(failed.operation).unwrap();
        assert_eq!(
            queue.register(
                failed.operation,
                super::super::Header::Native(&header),
                b"runtime-image",
                1 << 18,
                Policy::Deadline
            ),
            Err(Error::Stale)
        );
        queue.fail(failed.operation, Error::Stale).unwrap();
        assert_eq!(queue.get(failed.operation).unwrap().state, State::Failed);
        assert!(next(0).unwrap().is_none());
    }
}
#[test]
fn workspace_charge_survives_a_refused_free() {
    unsafe {
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        provision();
        // Never construct/use an uninitialized Instance/Gpu; only the registry's
        // two explicitly initialized allocation fields participate in these ports.
        let mut entry = Box::new(MaybeUninit::<Entry>::zeroed());
        let p = entry.as_mut_ptr();
        (*p).workspace_bytes = 0;
        let image = image();
        let expected = InstanceWorkspaceLayout::for_image(&image).unwrap();
        assert_eq!(expected.slots, 257);
        let before = crate::platform::objects::free_bytes();
        let storage = workspace(p, &image).unwrap();
        assert_eq!((*p).workspace_bytes, expected.bytes as u64);
        // The pool charged exactly the layout and nothing else: the entry is the
        // only object this call created, and the charge is its own bytes.
        assert_eq!(
            crate::platform::objects::free_bytes() + expected.bytes as u64,
            before
        );
        drop(storage);
        // Release the Entry's own RAM so the free is the only owner left, then
        // free the same workspace twice: the second one is a no-op, not a second
        // release of a live object.
        free_workspace(p).unwrap();
        assert_eq!((*p).workspace_bytes, 0);
        free_workspace(p).unwrap();
        // The pool refuses an object larger than what is left; the registry
        // reports the pool's own refusal class, and charges nothing.
        let left = crate::platform::objects::free_bytes();
        assert_eq!(allocate(left + 4096, 8), Err(Error::Engine));
        assert_eq!((*p).workspace_bytes, 0);
        // Actual prepare/destroy: a live Instance's Entry is released whole.
        let img = self::image();
        let id = prepare(1, Policy::Deadline, move |engine| {
            engine.load(&img)?;
            Ok((1, img))
        })
        .unwrap();
        let _p = find(id).unwrap();
        get(id).unwrap().quiesce().unwrap();
        get(id).unwrap().retire().unwrap();
        destroy(id).unwrap();
        assert!(next(0).unwrap().is_none());
    }
}

#[test]
fn a_typed_instance_is_created_with_no_context_at_all() {
    // The engine has no C context. Everything the registry needs - format,
    // envelope, name - must come from the Image itself.
    unsafe {
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        provision();
        let img = image();
        let identity = img.identity();
        let img = img.named(b"typed-image").unwrap();
        assert!(img.publishes_prefix());
        let id = prepare(0, Policy::Deadline, |_engine| Ok((identity.layout, img)))
            .expect("a typed Instance must be creatable");
        let instance = get(id).expect("it is ready, not quarantined");
        assert!(instance.engine.publishes_prefix);
        let entry = find(id).unwrap();
        let name = core::slice::from_raw_parts(core::ptr::addr_of!((*entry).name) as *const u8, 12);
        assert_eq!(name, b"typed-image\0");
        // The registry is process-wide, so leave it as this test found it:
        // with no live Requests a typed Instance drains at once, then retires.
        let instance = get(id).unwrap();
        // Registered, not ready: no activation Step has fenced yet.
        assert_eq!(instance.state(), InstanceState::Activating);
        let _ = instance;
        assert_eq!(
            super::super::manage(id, super::super::Management::FlushPrefix).err(),
            Some(Error::State)
        );
        // A management refusal did not activate or otherwise change this owner.
        assert_eq!(get(id).unwrap().state(), InstanceState::Activating);
        get(id).unwrap().quiesce().unwrap();
        get(id).unwrap().retire().unwrap();
        destroy(id).expect("a retired typed Instance is destroyable");
    }
}

#[test]
fn an_instance_created_from_an_image_alone_awaits_its_activation() {
    // The boot's typed path: header, name and weight bytes in; a registered
    // Instance out, with no context anywhere in between - and no claim of
    // readiness, which needs an activation fence this path does not run.
    let header = crate::image::Envelope {
        key: 17,
        bytes: 1 << 20,
        layers: 8,
        hidden: 512,
        kv_heads: 2,
        vocab: 1000,
        family: 1,
        programs: 12,
        sequence: 32,
        output: 16,
        batch: 2,
        rows: 4,
    };
    unsafe {
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        provision();
        let id = crate::engine::owner::create_from_image(
            crate::engine::owner::Header::Native(&header),
            b"typed-from-image",
            1 << 18,
            Policy::Deadline,
        )
        .expect("the Image alone must be enough");
        let instance = get(id).unwrap();
        assert_eq!(instance.image().bounds().max_batch, 2);
        assert!(instance.image().publishes_prefix());
        assert_eq!(instance.policy(), Policy::Deadline);
        instance.quiesce().unwrap();
        instance.retire().unwrap();
        destroy(id).unwrap();
        assert!(
            next(0).unwrap().is_none(),
            "the typed Instance left nothing behind"
        );
    }
}

#[test]
fn the_control_port_attaches_a_loaded_object_to_the_instance_it_names() {
    // The route's whole path but the HTTP framing: bytes of a built object
    // in, the named Instance's own table out. The Instance is registered but
    // not Ready, which is a state the attachment does not depend on; what it
    // refuses is a Flight, and there is none.
    let header = crate::image::Envelope {
        key: 19,
        bytes: 1 << 20,
        layers: 8,
        hidden: 512,
        kv_heads: 2,
        vocab: 1000,
        family: 1,
        programs: 12,
        sequence: 32,
        output: 16,
        batch: 2,
        rows: 4,
    };
    unsafe {
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        provision();
        let id = crate::engine::owner::create_from_image(
            crate::engine::owner::Header::Native(&header),
            b"typed-with-policy",
            1 << 18,
            Policy::Lru,
        )
        .expect("the Image alone must be enough");
        let attached = crate::engine::attach_policy(id, crate::engine::policy::loaded::sample())
            .expect("the built sample attaches");
        assert_eq!(attached.instance, id);
        assert_eq!(attached.version, crate::engine::policy::abi::VERSION);
        assert!(attached.bytes >= crate::engine::policy::loaded::sample().len() as u64);
        // The sample's table, on the Instance the route named, at the
        // attachment and not at a later Step.
        assert_eq!(attached.placement.lru, true);
        assert_eq!(attached.placement.pcie_num, Some(3));
        let instance = get(id).unwrap();
        assert_eq!(instance.policy_table(), attached.placement);
        // An unregistered Instance and a body that is no object are both
        // refusals, and neither touches a live Instance's table.
        assert_eq!(
            crate::engine::attach_policy(id + 100, crate::engine::policy::loaded::sample()).err(),
            Some(Error::Stale)
        );
        assert_eq!(
            crate::engine::attach_policy(id, b"not an object").err(),
            Some(Error::Invalid)
        );
        assert_eq!(get(id).unwrap().policy_table(), attached.placement);
        get(id).unwrap().quiesce().unwrap();
        get(id).unwrap().retire().unwrap();
        destroy(id).unwrap();
        assert!(
            next(0).unwrap().is_none(),
            "the typed Instance left nothing behind"
        );
    }
}

#[test]
fn workload_class_belongs_to_the_logical_instance_and_survives_owner_passes() {
    use crate::engine::policy::schedule::Class;
    unsafe {
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        provision();
        let img = image();
        let id = prepare(1, Policy::Deadline, move |engine| {
            engine.load(&img)?;
            Ok((1, img))
        })
        .unwrap();
        assert_eq!(workload_class(id), Ok(Class::Latency));
        crate::engine::owner::set_instance_class(id, Class::Batch).unwrap();
        assert_eq!(crate::engine::owner::instance_class(id), Ok(Class::Batch));
        assert_eq!(
            get(id).unwrap().engine.channel(),
            -1,
            "declaring a class cannot manufacture a bound channel"
        );
        let mut live = crate::engine::OwnerLive::new();
        live.runlists = crate::gpu::runlist::Runlists::empty();
        crate::engine::pass_once(&mut live, 10).unwrap();
        assert_eq!(
            workload_class(id),
            Ok(Class::Batch),
            "refreshing live hardware metadata cannot overwrite Instance intent"
        );
        // The same management path freezes intent plus the actual queue even
        // if transport blocks and another owner turn updates the policy.
        struct Short {
            bytes: std::vec::Vec<u8>,
            again: bool,
        }
        impl crate::net::Transport for Short {
            fn accept(&mut self) -> Option<u32> {
                None
            }
            fn read(&mut self, _: u32, _: &mut [u8]) -> crate::Result<usize> {
                Err(Error::State)
            }
            fn write(&mut self, _: u32, bytes: &[u8]) -> crate::Result<usize> {
                if core::mem::take(&mut self.again) {
                    return Err(Error::State);
                }
                let n = bytes.len().min(7);
                self.bytes.extend_from_slice(&bytes[..n]);
                Ok(n)
            }
            fn eof(&mut self, _: u32) -> bool {
                false
            }
        }
        let mut c = [crate::server::stage::Connection::EMPTY];
        c[0].used = true;
        c[0].phase = crate::server::stage::Phase::Body;
        crate::engine::set_instance_vram_share(id, 9 << 30).unwrap();
        let line = std::format!("POST /modelos/control/class/{id}/batch HTTP/1.1");
        c[0].route = crate::server::http::route(line.as_bytes());
        let mut t = Short {
            bytes: std::vec::Vec::new(),
            again: true,
        };
        let mut input = [std::vec::Vec::new()];
        let mut out = [0; 512];
        assert_eq!(
            crate::server::serve::control_reply(&mut t, &mut c, &mut input, &mut out),
            Ok(0)
        );
        assert_eq!(c[0].class_reply.unwrap().class, Some(Class::Batch));
        assert_eq!(c[0].class_reply.unwrap().vram_share, Some(9 << 30));
        crate::engine::set_instance_vram_share(id, 8 << 30).unwrap();
        crate::engine::owner::set_instance_class(id, Class::Latency).unwrap();
        for _ in 0..200 {
            crate::server::serve::control_reply(&mut t, &mut c, &mut input, &mut out).unwrap();
            if c[0].phase == crate::server::stage::Phase::Head {
                break;
            }
        }
        let text = std::string::String::from_utf8(t.bytes).unwrap();
        assert!(text.contains("\"class\":\"batch\""));
        assert!(text.contains("\"channel\":-1"));
        assert!(text.contains("\"applies\":\"new-channel\""));
        assert!(text.contains("\"vram_share\":9663676416"));
        assert_eq!(crate::engine::instance_vram_share(id), Ok(8 << 30));
        assert_eq!(
            workload_class(id),
            Ok(Class::Latency),
            "a partial reply must not apply its old intent again"
        );
        c[0] = crate::server::stage::Connection::EMPTY;
        c[0].used = true;
        c[0].phase = crate::server::stage::Phase::Body;
        let line = std::format!("GET /modelos/control/class/{id} HTTP/1.1");
        c[0].route = crate::server::http::route(line.as_bytes());
        let mut read = Short {
            bytes: std::vec::Vec::new(),
            again: false,
        };
        for _ in 0..200 {
            crate::server::serve::control_reply(&mut read, &mut c, &mut input, &mut out).unwrap();
            if c[0].phase == crate::server::stage::Phase::Head {
                break;
            }
        }
        let text = std::string::String::from_utf8(read.bytes).unwrap();
        assert!(text.contains("\"class\":\"latency\""));
        assert_eq!(workload_class(id), Ok(Class::Latency));
        assert!(text.contains("\"vram_share\":8589934592"));
        // Share updates freeze the same class/share snapshot across blocked
        // writes, without applying old control data again on a later pass.
        c[0] = crate::server::stage::Connection::EMPTY;
        c[0].used = true;
        c[0].phase = crate::server::stage::Phase::Body;
        c[0].route = crate::server::http::route(
            std::format!("POST /modelos/control/vram-share/{id}/2147483648 HTTP/1.1").as_bytes(),
        );
        let mut share = Short {
            bytes: std::vec::Vec::new(),
            again: true,
        };
        assert_eq!(
            crate::server::serve::control_reply(&mut share, &mut c, &mut input, &mut out),
            Ok(0)
        );
        assert_eq!(crate::engine::instance_vram_share(id), Ok(2 << 30));
        crate::engine::set_instance_vram_share(id, 1 << 30).unwrap();
        for _ in 0..200 {
            crate::server::serve::control_reply(&mut share, &mut c, &mut input, &mut out).unwrap();
            if c[0].phase == crate::server::stage::Phase::Head {
                break;
            }
        }
        let text = std::string::String::from_utf8(share.bytes).unwrap();
        assert!(text.contains("\"vram_share\":2147483648"));
        assert!(text.contains("\"class\":\"latency\""));
        assert!(text.contains("\"applies\":\"placement\""));
        assert_eq!(crate::engine::instance_vram_share(id), Ok(1 << 30));
        for (verb, expected) in [("GET", 1 << 30), ("POST", 0)] {
            c[0] = crate::server::stage::Connection::EMPTY;
            c[0].used = true;
            c[0].phase = crate::server::stage::Phase::Body;
            let suffix = if verb == "POST" { "/0" } else { "" };
            c[0].route = crate::server::http::route(
                std::format!("{verb} /modelos/control/vram-share/{id}{suffix} HTTP/1.1").as_bytes(),
            );
            let mut reply = Short {
                bytes: std::vec::Vec::new(),
                again: false,
            };
            for _ in 0..200 {
                crate::server::serve::control_reply(&mut reply, &mut c, &mut input, &mut out)
                    .unwrap();
                if c[0].phase == crate::server::stage::Phase::Head {
                    break;
                }
            }
            let text = std::string::String::from_utf8(reply.bytes).unwrap();
            assert!(text.contains(&std::format!("\"vram_share\":{expected}")));
            assert_eq!(crate::engine::instance_vram_share(id), Ok(expected));
            assert_eq!(workload_class(id), Ok(Class::Latency));
        }
        get(id).unwrap().quiesce().unwrap();
        get(id).unwrap().retire().unwrap();
        destroy(id).unwrap();
        assert_eq!(workload_class(id), Err(Error::Stale));
        assert_eq!(set_workload_class(id, Class::Latency), Err(Error::Stale));
    }
}

#[test]
fn vram_share_belongs_to_the_logical_instance() {
    unsafe {
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        provision();
        let img = image();
        let id = prepare(1, Policy::Deadline, move |engine| {
            engine.load(&img)?;
            Ok((1, img))
        })
        .unwrap();
        assert_eq!(vram_share(id), Ok(0), "no share until a policy writes one");
        crate::engine::owner::set_instance_vram_share(id, 3 << 30).unwrap();
        assert_eq!(crate::engine::owner::instance_vram_share(id), Ok(3 << 30));
        let mut live = crate::engine::OwnerLive::new();
        live.runlists = crate::gpu::runlist::Runlists::empty();
        crate::engine::pass_once(&mut live, 10).unwrap();
        assert_eq!(vram_share(id), Ok(3 << 30), "an owner pass keeps the table");
        get(id).unwrap().quiesce().unwrap();
        get(id).unwrap().retire().unwrap();
        destroy(id).unwrap();
        assert_eq!(vram_share(id), Err(Error::Stale));
        assert_eq!(set_vram_share(id, 1), Err(Error::Stale));
    }
}

#[test]
fn the_policy_writes_a_share_only_where_the_operator_set_none() {
    unsafe {
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        provision();
        let img = image();
        let id = prepare(1, Policy::Deadline, move |engine| {
            engine.load(&img)?;
            Ok((1, img))
        })
        .unwrap();
        assert_eq!(explicit_vram_share(id), Ok(None));
        assert_eq!(write_policy_vram_share(id, 5 << 30), Ok(true));
        assert_eq!(vram_share(id), Ok(5 << 30));
        assert_eq!(write_policy_vram_share(id, 6 << 30), Ok(true));
        assert_eq!(vram_share(id), Ok(6 << 30));
        assert_eq!(
            explicit_vram_share(id),
            Ok(None),
            "a policy share is not the operator's"
        );
        // The control route's share is the operator's: the policy leaves it.
        crate::engine::owner::set_instance_vram_share(id, 3 << 30).unwrap();
        assert_eq!(explicit_vram_share(id), Ok(Some(3 << 30)));
        assert_eq!(write_policy_vram_share(id, 7 << 30), Ok(false));
        assert_eq!(vram_share(id), Ok(3 << 30));
        // An explicit 0, no cap, is his too.
        set_vram_share(id, 0).unwrap();
        assert_eq!(write_policy_vram_share(id, 7 << 30), Ok(false));
        assert_eq!(vram_share(id), Ok(0));
        get(id).unwrap().quiesce().unwrap();
        get(id).unwrap().retire().unwrap();
        destroy(id).unwrap();
        assert_eq!(explicit_vram_share(id), Err(Error::Stale));
        assert_eq!(write_policy_vram_share(id, 1), Err(Error::Stale));
    }
}
