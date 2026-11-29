// SPDX-License-Identifier: MIT
//! Row budgets are shared by all Requests selected for one native Step.
use super::*;
extern crate std;
fn gpu() -> ModelGpu<'static> {
    let mut gpu = ModelGpu::new();
    gpu.bounds = Some(Envelope {
        host: 100,
        device: 100,
        weights_host: 20,
        weights_device: 20,
        request_host: 10,
        request_device: 10,
        max_prompt: 8192,
        max_output: 128,
        max_sequence: 8320,
        vocab: 152064,
        max_batch: 16,
        prefill_quantum: 128,
    });
    gpu
}
fn work(slot: u32, position: u32) -> Work {
    Work {
        handle: Handle {
            slot,
            generation: 1,
        },
        request: slot + 1,
        position,
        count: 128,
        token: 17,
    }
}
/// The owner plans each Step (`plan_step`, the `batch` hook) before it
/// asks for the Step's quantum.
fn quantum(gpu: &mut ModelGpu<'static>, requested: u32, work: &[Work]) -> crate::Result<u32> {
    Engine::plan_step(gpu, work.len() as u32, work)?;
    Engine::prefill_quantum(gpu, requested, 128, work)
}

#[test]
#[cfg(feature = "kernel")]
fn compatibility_readiness_keeps_activation_and_resource_dependencies_explicit() {
    use crate::image::activation::resources::{Dependencies, RequirementIdentity};
    let gpu = gpu();
    let facts = gpu
        .resource_ready_facts(7, InstanceState::Activating, None)
        .unwrap();
    assert_eq!((facts.instance, facts.instance_generation), (7, 7));
    assert_eq!(facts.activation_generation, 0);
    assert!(facts.unmet.contains(Dependencies::ACTIVATION));
    assert!(facts.unmet.contains(Dependencies::RESOURCES));
    assert!(!facts.covers(RequirementIdentity::new(1).unwrap()));
}

#[test]
#[cfg(feature = "kernel")]
fn live_ready_resource_facts_override_only_the_compatibility_ready_view() {
    use crate::image::activation::resources::{Dependencies, ReadyFacts};
    let gpu = gpu();
    let published = ReadyFacts {
        instance: 7,
        instance_generation: 7,
        activation_generation: 9,
        grant: None,
        unmet: Dependencies::IO,
    };
    assert_eq!(
        gpu.resource_ready_facts(7, InstanceState::Ready, Some(published)),
        Ok(published)
    );
    assert_ne!(
        gpu.resource_ready_facts(7, InstanceState::Activating, Some(published)),
        Ok(published),
        "a non-Ready Instance must not expose an old registry snapshot"
    );
}

#[test]
fn prompts_share_the_images_total_rows() {
    let mut gpu = gpu();
    for batch in [1, 2, 3, 15, 16] {
        let work: std::vec::Vec<_> = (0..batch).map(|slot| work(slot, 0)).collect();
        assert_eq!(quantum(&mut gpu, u32::MAX, &work), Ok(128 / batch));
        assert!(work.iter().all(|w| w.count == 128));
    }
}
#[test]
fn decode_rows_leave_the_remainder_for_prompts() {
    let mut gpu = gpu();
    let mut batch: std::vec::Vec<_> = (0..15).map(|slot| work(slot, 128)).collect();
    batch.push(work(15, 0));
    assert_eq!(quantum(&mut gpu, u32::MAX, &batch), Ok(113));
    assert_eq!(quantum(&mut gpu, 8, &batch), Ok(8));
    batch[14].position = 0;
    assert_eq!(quantum(&mut gpu, u32::MAX, &batch), Ok(57));
}
