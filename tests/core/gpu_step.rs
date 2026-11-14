// SPDX-License-Identifier: MIT
//! Execute the actual production GPU adapter against a copied-descriptor C
//! boundary. These are ownership/fence tests, not device arithmetic.
use modelos_core::{step, Error, Phase, Result, Work};
use std::sync::Mutex;
fn checked(status: i32) -> Result<()> {
    if status == 0 {
        Ok(())
    } else {
        Err(Error::Engine)
    }
}
#[path = "../../serve/gpu-l1/generic/gpu-step.rs"]
mod gpu_step;
struct Backend {
    work: Option<std::vec::Vec<Work>>,
    ready: bool,
    fail: bool,
    phase: u32,
    context: usize,
    placement: Option<(u64, u32)>,
}
static BACKEND: Mutex<Backend> = Mutex::new(Backend {
    work: None,
    ready: false,
    fail: false,
    phase: 0,
    context: 0,
    placement: None,
});
#[no_mangle]
unsafe extern "C" fn mos_engine_instance_submit(context: *mut core::ffi::c_void, phase: u32, count: u32, work: *const Work) -> i32 {
    let mut backend = BACKEND.lock().unwrap();
    if backend.fail {
        return -5;
    }
    assert!(count > 0);
    if backend.work.is_some() || backend.placement.is_some() { return -16; }
    backend.context = context as usize;
    backend.phase = phase;
    backend.work = Some(core::slice::from_raw_parts(work, count as usize).to_vec());
    backend.ready = false;
    0
}
#[no_mangle]
unsafe extern "C" fn mos_engine_instance_poll(context: *mut core::ffi::c_void, output: *mut u32) -> i32 {
    let mut backend = BACKEND.lock().unwrap();
    assert_eq!(context as usize, backend.context);
    if !backend.ready {
        return 0;
    }
    let work = backend.work.take().unwrap();
    for (i, item) in work.iter().enumerate() {
        output.add(i).write(item.token);
    }
    backend.ready = false;
    1
}
#[no_mangle]
unsafe extern "C" fn mos_engine_instance_placement_post(context: *mut core::ffi::c_void, resident: u32, step: u64) -> i32 {
    let mut backend = BACKEND.lock().unwrap();
    assert!(step != 0 && resident <= 1);
    if backend.fail {
        return -5;
    }
    if backend.work.is_some() || backend.placement.is_some() {
        return -16;
    }
    backend.context = context as usize;
    backend.placement = Some((step, resident));
    backend.ready = false;
    0
}
#[no_mangle]
unsafe extern "C" fn mos_engine_instance_placement_poll(context: *mut core::ffi::c_void, step: u64) -> i32 {
    let mut backend = BACKEND.lock().unwrap();
    if backend.placement.map(|v| v.0) != Some(step) {
        return -116;
    }
    if backend.fail {
        return -5;
    }
    assert_eq!(context as usize, backend.context);
    if !backend.ready {
        return 0;
    }
    backend.placement = None;
    backend.ready = false;
    1
}
impl modelos_core::Engine for gpu_step::Gpu {
    unsafe fn bind_batch_storage(&mut self,p:*mut Work,n:usize){gpu_step::Gpu::bind_batch_storage(self,p,n);}
    fn load(&mut self, _: &modelos_core::Image) -> Result<()> {
        self.context = 7usize as *mut core::ffi::c_void;
        Ok(())
    }
    fn reserve(&mut self, _: Work, _: &[u32], _: u32) -> Result<()> {
        Err(Error::State)
    }
    fn run_batch(&mut self, _: Phase, _: &[Work], _: &mut [u32]) -> Result<()> {
        Err(Error::State)
    }
    fn release(&mut self, _: Work) -> Result<()> {
        Ok(())
    }
    fn prefix(&mut self, _: modelos_core::PrefixOp, _: Work) -> Result<()> {
        Ok(())
    }
    fn unload(&mut self) -> Result<()> {
        Ok(())
    }
    fn post_placement(&mut self, resident: bool) -> Result<u64> {
        self.post_placement_step(resident)
    }
    fn poll_placement(&mut self, ticket: u64) -> Result<bool> {
        self.poll_placement_step(ticket)
    }
}
fn placement_lifecycle() {
    use modelos_core::{Envelope, Identity, Image, Instance, InstanceState, Policy};
    let id = Identity {
        weights: [1; 32],
        code: [2; 32],
        layout: 1,
        platform: 1,
        adapter: 0,
    };
    let mut image = Image::candidate(
        id,
        Envelope {
            host: 100,
            device: 100,
            weights_host: 20,
            weights_device: 20,
            request_host: 10,
            request_device: 10,
            max_prompt: 16,
            max_output: 16,
            max_sequence: 32,
            vocab: 100,
            max_batch: 8,
            prefill_quantum: 16,
        },
    );
    image.validate(id).unwrap();
    let layout=modelos_core::InstanceWorkspaceLayout::for_image(&image).unwrap();
    let mut arena=vec![0u64;(layout.bytes+7)/8];
    let workspace=unsafe{modelos_core::InstanceWorkspace::bind(&image,arena.as_mut_ptr().cast(),arena.len()*8).unwrap()};
    let mut backing = Box::<Instance<gpu_step::Gpu>>::new_uninit();
    let mut instance = unsafe {
        Instance::load_into(backing.as_mut_ptr(), image, gpu_step::Gpu::new(), Policy::Deadline,workspace).unwrap();
        backing.assume_init()
    };
    assert_eq!(instance.park(), Err(Error::State));
    instance.quiesce().unwrap();
    instance.park().unwrap();
    assert_eq!(instance.state(), InstanceState::Parking);
    assert_eq!(BACKEND.lock().unwrap().placement, Some((1, 0)));
    assert_eq!(instance.activate(), Err(Error::State));
    assert_eq!(instance.retire(), Err(Error::State));
    assert_eq!(instance.poll_placement(), Ok(false));
    BACKEND.lock().unwrap().ready = true;
    assert_eq!(instance.poll_placement(), Ok(true));
    assert_eq!(instance.state(), InstanceState::Retained);
    assert_eq!(instance.poll_placement(), Err(Error::State));
    instance.activate().unwrap();
    assert_eq!(instance.state(), InstanceState::Restoring);
    assert_eq!(BACKEND.lock().unwrap().placement, Some((2, 1)));
    let fake = step::Step::<0>::new(2, &[], &[]).unwrap();
    assert_eq!(instance.poll_restore(&fake), Err(Error::Stale));
    assert_eq!(instance.poll_placement(), Ok(false));
    BACKEND.lock().unwrap().ready = true;
    assert_eq!(instance.poll_placement(), Ok(true));
    assert_eq!(instance.state(), InstanceState::Ready);
    instance.quiesce().unwrap();
    instance.park().unwrap();
    BACKEND.lock().unwrap().fail = true;
    assert_eq!(instance.poll_placement(), Err(Error::Quarantined));
    assert_eq!(instance.state(), InstanceState::Failed);
    assert_eq!(instance.retire(), Err(Error::State));
    let mut backend = BACKEND.lock().unwrap();
    backend.fail = false;
    backend.placement = None;
    backend.ready = false;
}
#[test]
fn actual_adapter_owns_each_round_and_retains_uncertain_tasks() {
    use modelos_core::Handle;
    placement_lifecycle();
    let mut a = gpu_step::Gpu::new();
    let mut b = gpu_step::Gpu::new();
    let mut a_arena=vec![core::mem::MaybeUninit::<Work>::uninit();2];
    let mut b_arena=vec![core::mem::MaybeUninit::<Work>::uninit();2];
    unsafe {a.bind_batch_storage(a_arena.as_mut_ptr().cast(),a_arena.len());b.bind_batch_storage(b_arena.as_mut_ptr().cast(),b_arena.len());}
    a.context = 8usize as *mut core::ffi::c_void;
    b.context = 9usize as *mut core::ffi::c_void;
    let mut work = [Work {
        handle: Handle {
            slot: 0,
            generation: 1,
        },
        request: 7,
        position: 0,
        token: 11,
        count: 1,
    }];
    let mut output = [0];
    assert_eq!(a.post_gpu(Phase::Prefill, &work), Ok(false));
    work[0].token = 22;
    assert_eq!(b.post_gpu(Phase::Decode, &work), Ok(false));
    assert_eq!(b.poll_gpu(&mut output), Ok(false));
    assert_eq!(a.post_gpu(Phase::Decode, &work), Err(Error::State));
    assert_eq!(a.poll_gpu(&mut output), Ok(false));
    assert_eq!(a.poll_gpu(&mut []), Err(Error::Invalid));
    BACKEND.lock().unwrap().ready = true;
    assert_eq!(a.poll_gpu(&mut output), Ok(true));
    assert_eq!(output, [11]);
    assert_eq!(b.poll_gpu(&mut output), Ok(false));
    assert_eq!(BACKEND.lock().unwrap().phase, 1);
    work[0].token = 33;
    BACKEND.lock().unwrap().ready = true;
    assert_eq!(b.poll_gpu(&mut output), Ok(true));
    assert_eq!(output, [22]);
    assert_eq!(a.post_gpu(Phase::Prefill, &work), Ok(false));
    BACKEND.lock().unwrap().ready = true;
    assert_eq!(a.poll_gpu(&mut output), Ok(true));
    assert_eq!(output, [33]);
    // A dynamically charged Task arena carries more than the former limit.
    let mut many=gpu_step::Gpu::new();many.context=11usize as *mut core::ffi::c_void;
    let mut many_arena=vec![core::mem::MaybeUninit::<Work>::uninit();257];
    unsafe{many.bind_batch_storage(many_arena.as_mut_ptr().cast(),many_arena.len());}
    let mut rows=vec![work[0];257];for (i,row) in rows.iter_mut().enumerate(){row.token=i as u32;}
    assert_eq!(many.post_gpu(Phase::Prefill,&rows),Ok(false));rows.fill(work[0]);
    let mut many_output=vec![0;257];BACKEND.lock().unwrap().ready=true;
    assert_eq!(many.poll_gpu(&mut many_output),Ok(true));assert_eq!(many_output,(0..257).collect::<Vec<u32>>());
    BACKEND.lock().unwrap().fail = true;
    assert_eq!(a.post_gpu(Phase::Decode, &work), Err(Error::Quarantined));
    BACKEND.lock().unwrap().fail = false;
    assert_eq!(a.post_gpu(Phase::Decode, &work), Err(Error::State));
}
