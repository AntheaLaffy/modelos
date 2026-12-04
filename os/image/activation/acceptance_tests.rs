// SPDX-License-Identifier: MIT
//! Actual Binding/Instance handoff and unload lifecycle. Device work and the
//! completed activation fence are emulated; no GPU or MMU completion is claimed.
use super::*;

pub(super) fn preparation_fixture() -> Acceptance {
    Acceptance {
        metadata: None,
        arguments: 0,
        slots: ptr::null_mut(),
        refs: ptr::null_mut(),
        compute_units: 0,
        mapped: 0,
        map: Default::default(),
        preparation_initialized: false,
        upstream: &[],
        execution: ExecutionLayout {
            frame: core::alloc::Layout::new::<()>(),
            workspace_bytes: 0,
        },
        binding: None,
        refused_channel: None,
        failed: None,
        instance: 1,
        image_key: 1,
        image_object: crate::memory::ObjectId {
            namespace: 11,
            slot: 2,
        },
        done: false,
        weights_done: false,
        input: None,
        input_va: None,
    }
}
#[test]
fn weight_preparation_fences_precede_acceptance_and_are_polled_once() {
    let mut stage = preparation_fixture();
    for _ in 0..2 {
        assert_eq!(stage.prepare_weights(|| Ok(false)), Ok(false));
        assert_eq!(stage.mapped, 0);
        assert!(!stage.is_prepared());
        assert!(matches!(stage.take_binding(), Err(Error::State)));
    }
    assert_eq!(stage.prepare_weights(|| Ok(true)), Ok(true));
    assert!(!stage.is_prepared());
    stage.mapped = 1;
    assert_eq!(stage.prepare_weights(|| panic!("source already fenced")), Ok(true));
}
#[test]
fn acceptance_admits_its_argument_frame_before_consuming_room() {
    let mut memory = crate::memory::ObjectMemory::<3, 32>::new(1);
    memory.add_range(Tier::Ram, crate::memory::Range { address: 2 << 20, bytes: 12 << 20 }).unwrap();
    memory.add_range(Tier::Vram, crate::memory::Range { address: 2 << 20, bytes: 8 << 20 }).unwrap();
    let execution = ExecutionLayout { frame: Layout::from_size_align(4 << 20, 4096).unwrap(), workspace_bytes: 2 << 20 };
    let layout = Acceptance::metadata_layout(execution, 5, 2).unwrap();
    let asks = [(Tier::Ram, (layout.allocation.size() as u64, layout.allocation.align() as u64).into()), (Tier::Vram, layout.workspace)];
    let hole = memory.allocate(Kind::Program, Tier::Ram, 4 << 20, 4096).unwrap();
    let held = memory.allocate(Kind::Program, Tier::Ram, 4 << 20, 4096).unwrap();
    memory.free(hole).unwrap();
    use super::super::resources::{resource_plan, ResourcePlan};
    assert_eq!(resource_plan(&memory, 1, None, asks[1..].iter().copied()).unwrap(), ResourcePlan::Ready);
    assert_eq!(resource_plan(&memory, 0, None, asks.into_iter()).unwrap(), ResourcePlan::NeedsRoom(Tier::Ram));
    memory.free(held).unwrap();
    assert_eq!(resource_plan(&memory, 0, None, asks.into_iter()).unwrap(), ResourcePlan::Ready);
}
