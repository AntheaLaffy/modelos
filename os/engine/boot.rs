// SPDX-License-Identifier: MIT
//! The boot, as stages the owner loop polls.
//!
//! `entry` is the driver: it builds one `Owner` and calls `poll` until the
//! machine stops moving. The stages live here because each has its own
//! lifetime - the disk it opened, the System over it, the Image on it - and
//! the one that finishes hands its result to the next.
//!
//! It was `os::image::boot_stages`, filed beside the activations it builds
//! while naming no image type of its own: a stage fills a body, maps a
//! residency and binds a Code, which are the image's operations, and it owns
//! the engine's and the platform's too, which is why it belongs to this
//! tree. Every `image::` name below is one of those.

use crate::platform::envelope;
use crate::image;


/// A graph Image's class arenas, mapped whole after its banks and cache:
/// tensors, then controls. The model finds each as its arena Object's
/// mapping from offset 0 (`flash::runtime::staging`).
const STAGING: usize = 2;
/// The model's table of VRAM copies (`cache_placed`): the cache's chunks
/// and the program banks together.
const fn cache_vram_limit() -> usize {
    64
}

/// Where a graph Image's VRAM-tier banks go: packed in class and bank order,
/// each at a 2 MiB multiple, into groups of at most 1 GiB, so no single VRAM
/// extent is larger than that. `each(class, bank, group, offset)` sees every
/// placed bank; the result is each group's bytes and the group count.
fn vram_groups(
    classes: &[(usize, &image::Tensors<'_>); 2],
    mut each: impl FnMut(usize, u32, usize, u64),
) -> crate::Result<([u64; 16], usize)> {
    const GROUP: u64 = 1 << 30;
    const ALIGN: u64 = 2 << 20;
    let mut sizes = [0u64; 16];
    let mut groups = 0usize;
    for (n, (_, tensors)) in classes.iter().enumerate() {
        for b in 0..tensors.banks() {
            let bank = tensors.bank(b).map_err(|_| crate::Error::Invalid)?;
            if bank.tier != 1 {
                continue;
            }
            let bytes = bank.bytes.checked_add(ALIGN - 1).ok_or(crate::Error::Capacity)? & !(ALIGN - 1);
            if groups == 0 || (sizes[groups - 1] != 0 && sizes[groups - 1] + bytes > GROUP) {
                if groups == sizes.len() {
                    return Err(crate::Error::Capacity);
                }
                groups += 1;
            }
            each(n, b, groups - 1, sizes[groups - 1]);
            sizes[groups - 1] += bytes;
        }
    }
    Ok((sizes, groups))
}

/// Print one NUL-terminated static to the serial line.
fn puts(text: &core::ffi::CStr) {
    // Safety: `text` is a static, terminated string; the envelope reads it.
    unsafe { envelope::write_str(text.as_ptr().cast()) }
}

/// One boot, as the owner polls it.
///
/// Every stage is a field rather than a local, because the stage that
/// finishes hands its result to the next: the disk's registered Instance
/// is what the image stage reads, and the image's directory is what the
/// model stage binds. Keeping them here is what makes `poll` one pass the
/// driver can re-enter, instead of a body the driver has to stay inside.

/// The boot, as one ordered list: each entry is one stage's whole
/// lifetime, and the order is the C boot log's. `poll` walks it, and a
/// stage that has finished does nothing, so the list stays one pass.
const STAGES: [unsafe fn(&mut Owner); 15] = [
    Owner::disk,
    Owner::payloads,
    Owner::gpu_restore,
    Owner::native_image,
    Owner::native_body,
    Owner::graph_body,
    Owner::graph_residency,
    Owner::native_upload_start,
    Owner::native_upload,
    Owner::native_code_start,
    Owner::native_code,
    Owner::native_resources_start,
    Owner::native_resources,
    Owner::native_acceptance_start,
    Owner::native_acceptance,
];

/// Whether a pass moved anything: a boot stage advanced, or the serving
/// pass carried a connection. The driver spins on the answer; the rule is
/// kept here, next to `progress`, because it is a statement about `poll`.
pub fn moved(serving: bool, before: u32, after: u32) -> bool {
    serving || after != before
}

/// Every stage's position, as one number: one bit per flag, in stage
/// order. A pass that leaves it unchanged moved nothing, so the driver
/// spins instead of re-polling devices that are idle.
///
/// `flags` is exactly the list `Owner::progress` supplies, and
/// `each_stage_owns_its_own_bit` holds it to `STAGES.len()`, so a stage
/// added without a flag cannot make the driver's answer lie.
fn positions(flags: &[bool]) -> u32 {
    flags
        .iter()
        .enumerate()
        .fold(0u32, |bits, (bit, moved)| bits | (u32::from(*moved) << bit))
}

pub struct Owner {
    models: &'static dyn crate::model::activation::Factory,
    stage_cursor: usize,
    boot: crate::platform::boot::Boot,
    disk_startup: Option<core::result::Result<crate::disk::nvme_device::Startup, crate::disk::Refusal>>,
    disk_done: bool,
    /// The catalogue/Scope must not move after `parts` borrows it, so the
    /// system lives in the driver's pinned stack and this names it.
    system_ptr: *mut crate::platform::system::System<crate::disk::nvme_device::Disk>,
    initialization: Option<core::result::Result<
        crate::platform::system::Initialize<'static, crate::disk::nvme_device::Disk>,
        (crate::engine::objects::Error, crate::platform::system::Initialize<'static, crate::disk::nvme_device::Disk>),
    >>,
    payloads_done: bool,
    restore: Option<core::result::Result<
        crate::gpu::device::Restore<'static, crate::disk::nvme_device::Disk>,
        (crate::engine::objects::Error, crate::gpu::device::Restore<'static, crate::disk::nvme_device::Disk>),
    >>,
    restore_done: bool,
    gpu_space: Option<core::result::Result<
        crate::gpu::device::space::Space<'static>,
        (crate::resources::Error, Option<crate::gpu::device::space::Space<'static>>),
    >>,
    native_channels: Option<core::result::Result<
        crate::gpu::device::channels::Channels<'static>,
        (crate::gpu::Error, Option<crate::gpu::device::channels::Channels<'static>>),
    >>,
    native_sources: image::loading::NativeSources,
    current_source: Option<u64>,
    runtime_operation: Option<u64>,
    next_activation_step: u64,
    retained_activations: Option<crate::engine::Retained>,
    cache_probed:bool,
    prefix_cache:Option<crate::memory::tier::Medium<crate::disk::virtio_blk::ModelDisk>>,
    prefix_disk_bytes:u64,
    prefix_cache_after:u64,
    refused_activation: Option<crate::engine::Completed>,
    native_catalogue_done: bool,
    native_image: Option<core::result::Result<
        image::activation::Activation,
        (crate::engine::objects::Error, Option<image::activation::Activation>),
    >>,
    native_image_done: bool,
    native_tokenizer: Option<&'static [u8]>,
    /// The Image's loaded parts, whichever format it named itself in: both
    /// read the same plan through the same reader and Step.
    body: Option<core::result::Result<
        image::activation::body::Body,
        (crate::engine::objects::Error, image::activation::body::Body),
    >>,
    body_done: bool,
    /// Whether that body was a graph Image's, which the residency and
    /// programs stages below belong to.
    graph_body: bool,
    graph_body_done: bool,
    /// The last step graph_code_start reached, beside its refusal.
    graph_code_site: u8,
    /// The Image's kernel bindings the graph form bound, for its log line.
    graph_code_bindings: usize,
    /// The graph body's tensor and control arenas, mapped for the GPU in
    /// place; they stand where a native Image's uploaded parts stand.
    graph_residency: Option<core::result::Result<
        image::activation::residency::Residency,
        crate::Error,
    >>,
    graph_residency_done: bool,
    /// The VRAM that holds a graph Image's VRAM-tier banks (`vram_groups`).
    graph_vram: [Option<crate::memory::ObjectId>; 16],
    /// The cache's chunks the activation placed in VRAM, in slot order.
    graph_cache_vram: [Option<crate::memory::ObjectId>; 64],
    /// The program banks' VRAM copy, the program arena's layout.
    graph_program_vram: Option<crate::memory::ObjectId>,
    /// The program list the graph model binds, in charged RAM that
    /// outlives the Code reading it.
    graph_programs: Option<crate::platform::objects::RamBuffer>,
    native_upload: Option<core::result::Result<
        image::activation::upload::Upload<'static>,
        (crate::engine::objects::Error, Option<image::activation::upload::Upload<'static>>, Option<crate::gpu::device::channels::Taken<'static>>),
    >>,
    native_upload_started: bool,
    native_upload_done: bool,
    native_code: Option<core::result::Result<
        image::activation::code::Code<'static>,
        (crate::engine::objects::Error, Option<image::activation::code::Code<'static>>),
    >>,
    native_code_started: bool,
    native_code_done: bool,
    native_resources: Option<core::result::Result<
        image::activation::resources::Resources<'static>,
        (crate::engine::objects::Error, Option<image::activation::resources::Resources<'static>>),
    >>,
    native_resources_started: bool,
    native_resources_done: bool,
    native_acceptance: Option<core::result::Result<
        image::activation::acceptance::Acceptance,
        (crate::engine::objects::Error, Option<image::activation::acceptance::Acceptance>),
    >>,
    native_acceptance_started: bool,
    native_acceptance_done: bool,
}

impl crate::engine::owner::ActivationStep for Owner {
    unsafe fn poll_activation(&mut self, _now: u64) -> bool {
        self.poll()
    }
}

impl Owner {
    /// The one boot: the disk, then each native stage in order.
    pub unsafe fn new(system_ptr: *mut crate::platform::system::System<crate::disk::nvme_device::Disk>, models: &'static dyn crate::model::activation::Factory) -> Self {
        Self {
            models,
            stage_cursor: 0,
            boot: crate::platform::boot::Boot::new(envelope::role_now_ns()),
            disk_startup: Some(crate::disk::nvme_device::Disk::begin(envelope::role_now_ns())),
            disk_done: false,
            system_ptr,
            initialization: None,
            payloads_done: false,
            restore: None,
            restore_done: false,
            gpu_space: None,
            native_channels: None,
            native_sources: image::loading::NativeSources::new(),
            current_source: None,
            runtime_operation: None,
            next_activation_step: 1,
            retained_activations: None,
            cache_probed:false,prefix_cache:None,prefix_disk_bytes:0,prefix_cache_after:0,
            refused_activation: None,
            native_catalogue_done: false,
            native_image: None,
            native_image_done: false,
            native_tokenizer: None,
            body: None,
            body_done: false,
            graph_body: false,
            graph_body_done: false,
            graph_code_site: 0,
            graph_code_bindings: 0,
            graph_residency: None,
            graph_residency_done: false,
            graph_vram: [None; 16],
            graph_cache_vram: [None; 64],
            graph_program_vram: None,
            graph_programs: None,
            native_upload: None,
            native_upload_started: false,
            native_upload_done: false,
            native_code: None,
            native_code_started: false,
            native_code_done: false,
            native_resources: None,
            native_resources_started: false,
            native_resources_done: false,
            native_acceptance: None,
            native_acceptance_started: false,
            native_acceptance_done: false,
        }
    }

    /// One pass: the next boot stage in catalogue order. Whether it moved is the
    /// driver's to combine with the serving pass it runs beside this one.
    ///
    /// The order is the C boot log's, and each stage is its own method
    /// because each owns one owner for its whole life: the disk it opened,
    /// the System over that disk, the Image on it. A stage that has
    /// finished is not polled again, and a stage that failed never
    /// advances.
    pub unsafe fn poll(&mut self) -> bool {
        let before = self.progress();
        let requested = self.service_creation();
        // The driver serves and polls model work between these calls. A
        // stage can post/poll its bounded Step, but cannot monopolize a whole
        // startup chain before an already Ready Instance gets another pass.
        let stage = STAGES[self.stage_cursor];
        self.stage_cursor = (self.stage_cursor + 1) % STAGES.len();
        unsafe { stage(self) };
        let failed = self.creation_failure();
        self.bind_prefix_cache();
        let placed=match(self.retained_activations.as_mut(),self.gpu_space.as_mut()){
            (Some(images),Some(Ok(space)))=>unsafe{images.poll(space,envelope::role_now_ns())},
            _=>false,
        };
        moved(placed || requested || failed, before, self.progress())
    }

    /// Feed runtime work into these SAME stages after catalogue activation.
    unsafe fn service_creation(&mut self)->bool {
        use crate::engine::owner::loading;
        if !self.native_catalogue_done { return false; }
        if let Some(current)=self.runtime_operation {
            // A failed stage still owns its possibly accepted device work.
            // Do not overwrite it with a queued request or leave that client
            // waiting forever on an activation that cannot currently start.
            if loading::load_operation(current).is_ok_and(|op|op.state==loading::State::Failed) {
                if let Some(op)=loading::next() {loading::fail(op.operation,crate::Error::Quarantined);return true;}
            }
            return false;
        }
        if self.native_image.is_some() {return false;}
        let Some(op)=loading::next() else{return false};
        if loading::begin(op.operation).is_err(){return false;}
        let Some(retained)=self.retained_activations.as_ref() else {
            loading::fail(op.operation,crate::Error::State);return true;
        };
        let image=retained.fork_source(op.source,self.next_activation_step,envelope::role_now_ns());
        if let Err((error,None))=&image {loading::fail(op.operation,*error);return true;}
        self.current_source=Some(op.source);
        self.runtime_operation=Some(op.operation);
        self.native_image=Some(image);
        self.reset_image_stages();
        true
    }
    unsafe fn creation_failure(&mut self)->bool {
        use crate::engine::owner::loading;
        let Some(id)=self.runtime_operation else{return false};
        if !loading::load_operation(id).is_ok_and(|op|op.state==loading::State::Loading) {return false;}
        let error=self.native_image.as_ref().and_then(|r|r.as_ref().err()).map(|(e,_)|*e)
            .or_else(||self.body.as_ref().and_then(|r|r.as_ref().err()).map(|(e,_)|*e))
            .or_else(||self.native_upload.as_ref().and_then(|r|r.as_ref().err()).map(|(e,_,_)|*e))
            .or_else(||self.native_code.as_ref().and_then(|r|r.as_ref().err()).map(|(e,_)|*e))
            .or_else(||self.native_resources.as_ref().and_then(|r|r.as_ref().err()).map(|(e,_)|*e))
            .or_else(||self.native_acceptance.as_ref().and_then(|r|r.as_ref().err()).map(|(e,_)|*e))
            .or_else(||self.boot.stopped().map(|_|crate::Error::State));
        if let Some(error)=error {loading::fail(id,error);return true;}
        false
    }
    fn reset_image_stages(&mut self) {
        self.native_image_done=false;self.body_done=false;
        self.native_upload_started=false;self.native_upload_done=false;
        self.native_code_started=false;self.native_code_done=false;
        self.native_resources_started=false;self.native_resources_done=false;
        self.native_acceptance_started=false;self.native_acceptance_done=false;
        self.graph_body=false;self.graph_body_done=false;self.graph_residency_done=false;
    }

    // Catalogue descriptors use one-based model/source disk ordinals. The
    // job appends its writable state volume after all of those immutable disks.
    // Probe once and route that same queue between original Stores only after
    // its users drain. No Image sector is offered as cache capacity.
    unsafe fn bind_prefix_cache(&mut self) {
        if !self.cache_probed && self.retained_activations.is_some() && !self.system_ptr.is_null() {
            if let Ok(catalogue)=(&*self.system_ptr).catalogue() {
                let mut after=0;
                for index in 0..catalogue.segment_count() {
                    if let Ok(segment)=catalogue.segment(index){after=after.max(segment.device).max(segment.source_device);}
                }
                self.cache_probed=true;
                let cache=match u16::try_from(after).map_err(|_|crate::Error::Invalid)
                    .and_then(|ordinal|crate::disk::virtio_blk::ModelDisk::appended_cache(ordinal)) {
                    Ok(cache)=>cache,
                    Err(error)=>{puts(c"ROLE_PREFIX_CACHE probe_failed code=");envelope::role_hex(error as u64);puts(c"\n");None},
                };
                if let Some(queue)=cache {
                    let bytes=queue.bytes();
                    match crate::platform::objects::with_memory(|memory|
                        crate::memory::tier::Medium::admit(queue,crate::memory::Range{address:2<<48,bytes},memory,4<<20)) {
                        Ok(medium)=>{self.prefix_disk_bytes=bytes;self.prefix_cache=Some(medium);puts(c"ROLE_PREFIX_CACHE admitted bytes=");envelope::role_hex(bytes);puts(c"; original_writable_queue\n");},
                        Err(error)=>{puts(c"ROLE_PREFIX_CACHE refused code=");envelope::role_hex(error as u64);puts(c"\n");},
                    }
                }
            }
        }
        let mut after=0;
        while let Ok(Some(info))=crate::engine::owner::registry::next(after) {
            after=info.id;
            let Ok(instance)=crate::engine::owner::registry::get(info.id)else{continue};
            if !instance.engine.prefix.enabled(){continue}
            if instance.state()==crate::InstanceState::Ready && !instance.prefix_ram_granted() {
                let available=crate::platform::objects::free_bytes();
                match instance.grant_prefix_ram(available) {
                    Ok(true)=>{puts(c"ROLE_PREFIX_RAM grant instance=");envelope::role_hex(info.id);puts(c" bytes=");envelope::role_hex(available);puts(c"; original_object_pool_ceiling\n");},
                    Ok(false)=>{},
                    Err(error)=>{puts(c"ROLE_PREFIX_RAM refused code=");envelope::role_hex(error as u64);puts(c"\n");},
                }
            }
            instance.engine.prefix.disk_budget(self.prefix_disk_bytes);
            if self.prefix_cache.is_none(){
                self.prefix_cache=instance.engine.prefix.lend_cache();
            }
        }
        if self.prefix_cache.is_none(){return}
        // Round-robin only among Stores asking for this medium. A Store can
        // retain disk Snapshots while another uses the same admitted namespace;
        // the canonical ObjectMemory still owns every distinct disk extent.
        let selected=next_prefix_store(self.prefix_cache_after,
            |after|crate::engine::owner::registry::next(after).ok().flatten().map(|info|info.id),
            |id|crate::engine::owner::registry::get(id).is_ok_and(|instance|instance.engine.prefix.needs_cache()));
        if let Some(id)=selected {
            let Ok(instance)=crate::engine::owner::registry::get(id)else{return};
            let Some(medium)=self.prefix_cache.take()else{return};
            match instance.engine.prefix.bind_cache(medium,id) {
                Ok(())=>{self.prefix_cache_after=id;puts(c"ROLE_PREFIX_CACHE bound instance=");envelope::role_hex(id);puts(c"\n");},
                Err((_,medium))=>self.prefix_cache=Some(medium),
            }
        }
    }

    /// Every stage's position, as one number: which stages have started,
    /// which have finished. A pass that leaves it unchanged moved nothing,
    /// so the driver spins instead of re-polling devices that are idle.
    fn progress(&self) -> u32 {
        positions([
            self.disk_done,
            self.payloads_done,
            self.restore_done,
            self.native_image_done,
            self.body_done,
            self.graph_body_done,
            self.graph_residency_done,
            self.native_upload_started,
            self.native_upload_done,
            self.native_code_started,
            self.native_code_done,
            self.native_resources_started,
            self.native_resources_done,
            self.native_acceptance_started,
            self.native_acceptance_done,
        ].as_slice())
    }

    /// Poll the disk; open the System over it once it is ready.
    unsafe fn disk(&mut self) {
        if !self.disk_done {
            let polled = match self.disk_startup.as_mut().unwrap() {
                Ok(startup) => startup.poll(envelope::role_now_ns()),
                Err(code) => Err(*code),
            };
            match polled {
                Ok(None) => {}
                Err(code) => {
                    self.disk_done = true;
                    self.payloads_done = true;
                    self.boot.fail(envelope::role_now_ns());
                    puts(c"ROLE_DISK_ERROR code=");
                    envelope::role_hex(code.code());
                    puts(c"\n");
                }
                Ok(Some(disk)) => {
                    self.disk_done = true;
                    let _ = self.boot.enter(
                        crate::platform::boot::Stage::ImageMetadata,
                        envelope::role_now_ns(),
                    );
                    puts(c"ROLE_STARTUP phase=image_metadata\n");
                    let block_bytes = disk.block_bytes();
                    match crate::platform::system::System::open(disk, block_bytes) {
                        Ok(opened) => {
                            let catalogue =
                                opened.catalogue().expect("admitted system catalogue");
                            puts(c"ROLE_SYSTEM_IMAGE segments=");
                            envelope::role_hex(catalogue.segment_count() as u64);
                            puts(c" arenas=");
                            envelope::role_hex(catalogue.arena_count() as u64);
                            puts(c" bytes=");
                            envelope::role_hex(catalogue.capacity());
                            puts(c"\n");
                            // The model disk the header selects, before
                            // any device is claimed: the ordinal is the
                            // reader's, and the bytes are the capacity a
                            // bring-up must agree with.
                            match catalogue.model(0) {
                                Ok(image::ModelSource::Native { image }) => {
                                    puts(c"ROLE_MODEL_SOURCE device=");
                                    envelope::role_hex(image.device as u64);
                                    puts(c" bytes=");
                                    envelope::role_hex(image.bytes);
                                    puts(c"\n");
                                }
                                Ok(_) => puts(c"ROLE_MODEL_SOURCE graph\n"),
                                Err(code) => {
                                    puts(c"ROLE_MODEL_SOURCE none code=");
                                    envelope::role_hex(code as u64);
                                    puts(c"\n");
                                }
                            }
                            self.system_ptr.write(opened);
                            match (&mut *self.system_ptr).take_parts(u32::MAX) {
                                Ok(parts) => {
                                    self.initialization =
                                        Some(crate::platform::system::Initialize::new(parts, 1))
                                }
                                Err(code) => {
                                    self.payloads_done = true;
                                    self.boot.fail(envelope::role_now_ns());
                                    puts(c"ROLE_BOOT_PAYLOADS handoff_error=");
                                    envelope::role_hex(code as u64);
                                    puts(c"\n");
                                }
                            }
                        }
                        Err((code, failed)) => {
                            self.system_ptr.write(failed);
                            self.payloads_done = true;
                            self.boot.fail(envelope::role_now_ns());
                            puts(c"ROLE_SYSTEM_IMAGE_ERROR code=");
                            envelope::role_hex(code.code());
                            puts(c"\n");
                        }
                    }
                }
            }
    }
    }

    /// Fence the System's own payloads and take its parts once.
    unsafe fn payloads(&mut self) {
        if !self.payloads_done {
            if let Some(Ok(loads)) = self.initialization.as_mut() {
                match loads.poll() {
                    Ok(true) => {
                        self.payloads_done = true;
                        puts(c"ROLE_BOOT_PAYLOADS fenced_crc_complete\n");
                        let initialized = self.initialization
                            .take()
                            .unwrap()
                            .ok()
                            .unwrap()
                            .finish()
                            .ok()
                            .unwrap();
                        let _ = self.boot.enter(
                            crate::platform::boot::Stage::GpuBootRestore,
                            envelope::role_now_ns(),
                        );
                        puts(c"ROLE_STARTUP phase=gpu_boot_restore\n");
                        // The selected model disk's header and directory
                        // are read here, before any GPU owner exists: its
                        // reader needs the disk and the catalogue, not
                        // the GPU. Its step id is the one the sealed
                        // payload owner leaves free.
                        let free_step = initialized.next_step_id();
                        self.native_tokenizer = initialized.tokenizer().ok();
                        self.restore = Some(crate::gpu::device::Restore::new(initialized));
                        let start=(||{
                            let catalogue=(&*self.system_ptr).catalogue().map_err(|_|crate::Error::Invalid)?;
                            self.retained_activations=Some(crate::engine::Retained::new(&catalogue)?);
                            self.start_next_image(free_step.checked_add(1).ok_or(crate::Error::Capacity)?)
                        })();
                        if let Err(code)=start {
                            self.native_image_done=true;
                            self.boot.fail(envelope::role_now_ns());
                            puts(c"ROLE_NATIVE_IMAGE source_error code=");envelope::role_hex(code as u64);
                            puts(c"; owners_retained\n");
                        }
                    }
                    Ok(false) => {}
                    Err(code) => {
                        self.payloads_done = true;
                        self.boot.fail(envelope::role_now_ns());
                        puts(c"ROLE_BOOT_PAYLOADS_ERROR code=");
                        envelope::role_hex(code as u64);
                        puts(c"\n");
                    }
                }
            } else if self.initialization.is_some() {
                self.payloads_done = true;
                self.boot.fail(envelope::role_now_ns());
                puts(c"ROLE_BOOT_PAYLOADS prepare_error; owners_retained\n");
            }
    }
    }

    /// Restore the GPU from the Image, or record that it is absent.
    unsafe fn gpu_restore(&mut self) {
        if !self.restore_done {
            match self.restore.as_mut() {
                Some(Ok(gpu)) => {
                    match gpu.poll() {
                        Ok(true) => {
                            self.restore_done = true;
                            puts(c"ROLE_GPU_BOOTSTRAP fenced_complete; model_activation_pending\n");
                            let _ = self.boot.enter(
                                crate::platform::boot::Stage::NativeAcceptance,
                                envelope::role_now_ns(),
                            );
                            self.gpu_space = Some(crate::gpu::device::space::Space::new(gpu));
                            if matches!(self.gpu_space, Some(Ok(_))) {
                                puts(c"ROLE_NATIVE_RESOURCES private_space_ready; model_image_pending\n");
                                // Number 10's ModelOS side, a record and not a gate:
                                // what each tier holds once the OS and the GPU are
                                // up, before any model activates.
                                let (vram, ram) = crate::platform::objects::with_memory(|m| {
                                    (m.stats(crate::memory::Tier::Vram), m.stats(crate::memory::Tier::Ram))
                                });
                                puts(c"ROLE_MEMORY before_models vram_total=");
                                envelope::role_hex(vram.total_bytes);
                                puts(c" vram_free=");
                                envelope::role_hex(vram.free_bytes);
                                puts(c" ram_total=");
                                envelope::role_hex(ram.total_bytes);
                                puts(c" ram_free=");
                                envelope::role_hex(ram.free_bytes);
                                puts(c"\n");
                                self.native_channels = Some(gpu.take_channels());
                                match self.native_channels.as_ref().unwrap() {
                                    Ok(channels) => {
                                        puts(c"ROLE_NATIVE_RESOURCES channels_ready count=");
                                        envelope::role_hex(channels.len() as u64);
                                        // The same selected reader opened
                                        // before the GPU is the one the
                                        // activation consumes; a second
                                        // open would claim the function
                                        // twice.
                                        puts(c"; model_image_pending\n");
                                        // The source cursor was started by the sealed
                                        // payload stage. Never open a second reader
                                        // for that source as a GPU fallback.
                                    }
                                    Err((code, _)) => {
                                        self.boot.fail(envelope::role_now_ns());
                                        puts(c"ROLE_NATIVE_RESOURCES channels_error code=");
                                        envelope::role_hex(*code as u64);
                                        puts(c"; owners_retained\n");
                                    }
                                }
                            } else {
                                self.boot.fail(envelope::role_now_ns());
                                puts(c"ROLE_NATIVE_RESOURCES private_space_error; owners_retained code=");
                                if let Some(Err((code, _))) = self.gpu_space.as_ref() {
                                    envelope::role_hex(*code as u64);
                                }
                                puts(c"\n");
                            }
                        }
                        Ok(false) => {}
                        Err(code) => {
                            self.restore_done = true;
                            self.boot.fail(envelope::role_now_ns());
                            puts(c"ROLE_GPU_BOOTSTRAP_ERROR code=");
                            envelope::role_hex(code as u64);
                            if let Some(refusal) = gpu.execution_refusal() {
                                for (name,value) in [(c" gpu_code=",refusal.error as u64),
                                    (c" tape_offset=",refusal.offset as u64),(c" part=",refusal.part as u64),
                                    (c" op=",refusal.kind as u64),(c" address=",refusal.address),
                                    (c" value=",refusal.value),(c" expected_bytes=",refusal.payload_bytes as u64)] {
                                    puts(name);envelope::role_hex(value);
                                }
                                if let Some(reply) = refusal.reply {
                                    puts(c" reply_kind=");envelope::role_hex(reply.kind as u64);
                                    puts(c" reply_bytes=");envelope::role_hex(reply.bytes as u64);
                                    if let Some((at,expected,actual)) = reply.difference {
                                        puts(c" first_byte=");envelope::role_hex(at as u64);
                                        puts(c" expected=");envelope::role_hex(expected as u64);
                                        puts(c" actual=");envelope::role_hex(actual as u64);
                                    }
                                }
                            }
                            puts(c"\n");
                        }
                    }
                }
                Some(Err((code, owner))) => {
                    self.restore_done = true;
                    puts(c"ROLE_GPU_PREPARE_ERROR core_code=");
                    envelope::role_hex(*code as u64);
                    if let Some(failure) = owner.claim_failure() {
                        puts(c" claim_code=");
                        envelope::role_hex(failure.error as u64);
                        if let Some(error) = failure.mapping_error {
                            puts(c" mapping_code=");
                            envelope::role_hex(error as u64);
                        }
                        if let Some(claim) = failure.claim.as_ref() {
                            for at in 0..6 {
                                if let Some(range) = claim.resource(at) {
                                    puts(c" bar=");
                                    envelope::role_hex(at as u64);
                                    puts(c" base=");
                                    envelope::role_hex(range.address);
                                    puts(c" bytes=");
                                    envelope::role_hex(range.bytes);
                                }
                            }
                        }
                    }
                    puts(c"\n");
                    self.boot.fail(envelope::role_now_ns());
                    if owner.gpu_absent() {
                        puts(c"ROLE_GPU_BOOTSTRAP not_present; control_plane_only\n");
                    } else {
                        puts(c"ROLE_GPU_BOOTSTRAP prepare_error; owners_retained\n");
                    }
                }
                None => {}
            }
    }
    }

    /// Start the next catalogue source with the same reader/stage pipeline.
    /// A fresh VA lease has no accepted users; earlier mappings and actual
    /// compiler/channel owners remain retained independently.
    unsafe fn start_next_image(&mut self,first_step:u64)->crate::Result<()> {
        let catalogue=(&*self.system_ptr).catalogue().map_err(|_|crate::Error::Invalid)?;
        match self.native_sources.next(&catalogue)? {
            Some((index,source))=>{
                self.current_source=Some(u64::from(index)+1);
                puts(c"ROLE_NATIVE_CATALOGUE source_index=");envelope::role_hex(index as u64);
                puts(c"; same_activation_owner\n");
                // Publish this source so the control plane can name it: a
                // copy request names `slot + 1`, and the row carries the
                // device and the admission the request will need.
                let (device, bytes) = match source {
                    image::ModelSource::Native { image } => (image.device, image.bytes),
                    image::ModelSource::Graph { initializer, .. } => (initializer.device, initializer.bytes),
                };
                unsafe { crate::engine::owner::publish_source(index as u64, u64::from(device), bytes) };
                self.native_image=Some(image::activation::Activation::open(source,first_step,envelope::role_now_ns(),self.models));
            },
            None=>{
                self.native_catalogue_done=true;
                puts(c"ROLE_NATIVE_CATALOGUE exhausted loaded=");
                envelope::role_hex(self.retained_activations.as_ref().map_or(0,|r|r.len()) as u64);
                puts(c"; unsupported_formats_unbound\n");
            },
        }
        Ok(())
    }
    /// Preserve every completed owner before progressing another Image. Static
    /// views target each owner's charged immovable frame, not these handles.
    unsafe fn continue_images(&mut self)->crate::Result<()> {
        // A graph Image's loaded parts are its body and in-place residency;
        // a native Image's are its body and upload. Code, Resources and
        // Acceptance are the same owners either way.
        let graph=self.graph_residency_done;
        let loaded=if graph {
            matches!(self.body,Some(Ok(_))) && matches!(self.graph_residency,Some(Ok(_))) && self.graph_programs.is_some()
        } else {
            matches!(self.body,Some(Ok(_))) && matches!(self.native_upload,Some(Ok(_)))
        };
        if self.retained_activations.is_none() || !loaded
            || !matches!(self.native_image,Some(Ok(_))) || !matches!(self.native_code,Some(Ok(_)))
            || !matches!(self.native_resources,Some(Ok(_))) || !matches!(self.native_acceptance,Some(Ok(_))) {
            return Err(crate::Error::State);
        }
        let first_step=self.native_resources.as_ref().and_then(|r|r.as_ref().ok())
            .ok_or(crate::Error::State)?.completed_step()?.id().checked_add(1).ok_or(crate::Error::Capacity)?;
        let image=self.native_image.take().ok_or(crate::Error::State)?.ok().ok_or(crate::Error::State)?;
        let code=self.native_code.take().ok_or(crate::Error::State)?.ok().ok_or(crate::Error::State)?;
        let resources=self.native_resources.take().ok_or(crate::Error::State)?.ok().ok_or(crate::Error::State)?;
        let acceptance=self.native_acceptance.take().ok_or(crate::Error::State)?.ok().ok_or(crate::Error::State)?;
        // A graph Image retains its residency and the bank its programs are
        // read from; a native one retains the upload that staged it.
        let body=self.body.take().ok_or(crate::Error::State)?.ok().ok_or(crate::Error::State)?;
        let (upload,residency)=if graph {
            let residency=self.graph_residency.take().ok_or(crate::Error::State)?.ok().ok_or(crate::Error::State)?;
            let programs=self.graph_programs.take().ok_or(crate::Error::State)?;
            (None,Some((residency,programs)))
        } else {
            let upload=self.native_upload.take().ok_or(crate::Error::State)?.ok().ok_or(crate::Error::State)?;
            (Some(upload),None)
        };
        let held=crate::engine::Completed::new(image,body,upload,code,resources,acceptance,residency)
            .from_source(self.current_source.ok_or(crate::Error::State)?);
        match self.retained_activations.as_mut().ok_or(crate::Error::State)?.push(held){
            Ok(())=>{},Err((e,held))=>{self.refused_activation=Some(held);return Err(e);},
        }
        self.next_activation_step=first_step;
        if let Some(operation)=self.runtime_operation {
            // bind_image already consumed the actual completed Acceptance.
            crate::engine::owner::loading::complete(operation)?;
            self.runtime_operation=None;
            return Ok(());
        }
        // The cursor, not a model/default ordinal, decides whether to continue.
        self.start_next_image(first_step)?;
        if !self.native_catalogue_done {
            self.reset_image_stages();
        }
        Ok(())
    }

    /// Read the selected Native Image and bind its tokenizer.
    unsafe fn native_image(&mut self) {
        if !self.native_image_done {
            match self.native_image.as_mut() {
                Some(Ok(image)) => match image.poll(envelope::role_now_ns()) {
                    Ok(true) => {
                        // Metadata can read beside firmware; a cold std
                        // initializer cannot yet yield. Let the original
                        // firmware post/reply sequence drain before it runs.
                        let settled = match self.restore.as_ref() {
                            Some(Ok(owner)) => owner.booted().is_some(),
                            Some(Err((_,owner))) => owner.gpu_absent(),
                            None => false,
                        };
                        if !settled { return; }
                        self.native_image_done = true;
                        // The two containers have different directories: a
                        // native Image's header names one, and a graph
                        // Image's directory IS the parse. Asking which this
                        // activation admitted is the whole discriminator.
                        if let Some(directory) = image.graph() {
                            let description = directory.description();
                            puts(c"ROLE_NATIVE_IMAGE graph_admitted key=");
                            envelope::role_hex(description.key);
                            puts(c" directory_bytes=");
                            envelope::role_hex(directory.initializer_bytes());
                            puts(c" context=");
                            envelope::role_hex(description.context);
                            puts(c" vocab=");
                            envelope::role_hex(description.vocab as u64);
                            puts(c"; activation_pending\n");
                            // A graph Image carries its own codec: its
                            // tokenizer part is the family its weights were
                            // trained with, and the boot payload's is the
                            // native catalogue's. Binding the boot's against
                            // Flash's 248,320-word vocabulary is a codec that
                            // encodes and decodes every request wrongly.
                            let codec = match directory.part(crate::image::Part::Tokenizer) {
                                Ok(Some(text)) => Ok(text),
                                Ok(None) => self.native_tokenizer.ok_or(crate::Error::State),
                                Err(code) => Err(crate::Error::from(code)),
                            };
                            match codec
                                .and_then(|text| {
                                    let model = image.graph_model()?;
                                    crate::engine::owner::loading::publish(self.current_source.ok_or(crate::Error::State)?,
                                        description.key,description.name)?;
                                    let instance = match image.instance() {
                                        Some(id) => id,
                                        None => {
                                            if self.runtime_operation.is_none() {
                                                crate::server::register_text(text, description.key, description.name, false)?;
                                            }
                                            match self.runtime_operation {
                                                Some(op)=>crate::engine::owner::loading::register(op,crate::engine::owner::Header::Graph(&model.facts()),description.name,image.graph_bytes()?,crate::Policy::RoundRobin)?,
                                                None=>crate::engine::owner::create_from_image(crate::engine::owner::Header::Graph(&model.facts()), description.name, image.graph_bytes()?, crate::Policy::RoundRobin)?,
                                            }
                                        }
                                    };
                                    image.take_graph(instance)
                                }) {
                                Ok(parts) => {
                                    puts(c"ROLE_GRAPH_INSTANCE registered id=");
                                    envelope::role_hex(parts.instance);
                                    puts(c"; banks_pending\n");
                                    self.body = Some(match image::activation::body::GraphBody::new_graph(
                                        parts,
                                        envelope::role_now_ns(),
                                    ) {
                                        Ok(body) => Ok(body),
                                        Err((e, body)) => Err((e, body)),
                                    });
                                    self.graph_body = true;
                                }
                                Err(code) => {
                                    self.boot.fail(envelope::role_now_ns());
                                    puts(c"ROLE_GRAPH_INSTANCE_ERROR handoff_code=");
                                    envelope::role_hex(code as u64);
                                    puts(c"; owners_retained\n");
                                }
                            }
                            return;
                        }
                        let directory = match image.directory() {
                            Ok(d) => d,
                            Err(_) => return,
                        };
                        puts(c"ROLE_NATIVE_IMAGE admitted key=");
                        envelope::role_hex(directory.metadata().key);
                        puts(c" directory_bytes=");
                        if let Ok(header) = image.header() {
                            envelope::role_hex(header.directory().bytes);
                        }
                        puts(c"; activation_pending\n");
                        match self.native_tokenizer.ok_or(crate::Error::State)
                            .and_then(|text| {
                                let instance = match image.instance() {
                                    Some(id) => id,
                                    None => {
                                        let bounds = directory.envelope().map_err(|_| crate::Error::Invalid)?;
                                        let name = directory.name().map_err(|_| crate::Error::Invalid)?;
                                        crate::engine::owner::loading::publish(self.current_source.ok_or(crate::Error::State)?,bounds.key,name)?;
                                        if self.runtime_operation.is_none() {
                                            crate::server::register_text(text, bounds.key, name, true)?;
                                        }
                                        match self.runtime_operation {
                                            Some(op)=>crate::engine::owner::loading::register(op,crate::engine::owner::Header::Native(&bounds),name,image.header()?.weights().bytes,crate::Policy::RoundRobin)?,
                                            None=>crate::engine::owner::create_from_image(crate::engine::owner::Header::Native(&bounds), name, image.header()?.weights().bytes, crate::Policy::RoundRobin)?,
                                        }
                                    }
                                };
                                image.take_parts(instance)
                            }) {
                            Ok(parts) => {
                                puts(c"ROLE_NATIVE_INSTANCE registered id=");
                                envelope::role_hex(parts.instance);
                                puts(c"; activating\n");
                                self.body = Some(match image::activation::body::GraphBody::new_native(
                                    parts,
                                    envelope::role_now_ns(),
                                ) {
                                    Ok(body) => Ok(body),
                                    Err((e, body)) => Err((e, body)),
                                });
                                self.graph_body = false;
                            }
                            Err(code) => {
                                self.body_done = true;
                                self.boot.fail(envelope::role_now_ns());
                                puts(c"ROLE_NATIVE_BODY_ERROR handoff_code=");
                                envelope::role_hex(code as u64);
                                puts(c"; owners_retained\n");
                            }
                        }
                    }
                    Ok(false) => {}
                    Err(code) => {
                        self.native_image_done = true;
                        self.boot.fail(envelope::role_now_ns());
                        puts(c"ROLE_NATIVE_IMAGE_ERROR phase=");
                        for byte in image.phase().bytes() {
                            envelope::write_byte(byte);
                        }
                        puts(c" code=");
                        envelope::role_hex(code as u64);
                        // The disk's own check, then its class, then the
                        // queue's: a poll error names only "quarantined".
                        // A deadline below 10 s with nothing refused means
                        // the read itself stalled, so name its progress.
                        let (remaining, flight) = image.progress();
                        puts(c" remaining=");
                        envelope::role_hex(remaining);
                        puts(c" in_flight=");
                        envelope::role_hex(flight as u64);
                        let (site, cause, queue) = image.refusal();
                        puts(c" site=");
                        envelope::role_hex(site as u64);
                        puts(c" cause=");
                        envelope::role_hex(cause as u64);
                        puts(c" queue_site=");
                        envelope::role_hex(queue as u64);
                        puts(c"; owners_retained\n");
                    }
                },
                Some(Err((code, _))) => {
                    self.native_image_done = true;
                    self.boot.fail(envelope::role_now_ns());
                    puts(c"ROLE_NATIVE_IMAGE_ERROR prepare_code=");
                    envelope::role_hex(*code as u64);
                    puts(c"; owners_retained\n");
                }
                None => {}
            }
    }
    }

    /// A graph Image's own banks, through the same reader and Step.
    unsafe fn graph_body(&mut self) {
        if self.graph_body_done {
            return;
        }
        match self.body.as_mut() {
            Some(Ok(body)) if !body.is_native() => match body.poll(envelope::role_now_ns()) {
                Ok(true) => {
                    self.graph_body_done = true;
                    puts(c"ROLE_GRAPH_BODY disk_steps_complete loads=");
                    envelope::role_hex(body.load_count() as u64);
                    puts(c" bytes=");
                    envelope::role_hex(body.bytes_read());
                    // Named by the Image's plan, refused here: their bytes
                    // are a logical offset into the weight source disk.
                    puts(c" zero_filled=");
                    envelope::role_hex(body.zero_loads() as u64);
                    puts(c" weight_loads=");
                    envelope::role_hex(body.weight_loads() as u64);
                    // The transfer's own interval: bytes over seconds as
                    // numbers, nothing gated on them (quote 157).
                    let (first, last) = body.transfer();
                    puts(c" first_move_ns=");
                    envelope::role_hex(first.unwrap_or(0));
                    puts(c" last_move_ns=");
                    envelope::role_hex(last);
                    puts(c" move_elapsed_ns=");
                    envelope::role_hex(last.saturating_sub(first.unwrap_or(0)));
                    // The program arena is what a registry maps: a graph
                    // Image's banks ARE its modules, so its object and
                    // extent are the two numbers the bind needs.
                    match body.program_arena() {
                        Ok((object, bytes)) => {
                            puts(c" program_object=");
                            envelope::role_hex(u64::from(object.slot));
                            puts(c" program_bytes=");
                            envelope::role_hex(bytes);
                        }
                        Err(code) => {
                            puts(c" program_arena_error=");
                            envelope::role_hex(code as u64);
                        }
                    }
                    // Every program bank's alias VA, so the mapping the
                    // registry binds at is named rather than guessed.
                    let banks = body.banks();
                    puts(c" program_banks=");
                    envelope::role_hex(banks as u64);
                    puts(c" bank_first=");
                    envelope::role_hex(body.bank_alias(0).unwrap_or(0));
                    puts(c" bank_last=");
                    envelope::role_hex(body.bank_alias(banks.saturating_sub(1)).unwrap_or(0));
                    puts(c"; graph_upload_pending\n");
                    // The weight source disk, to the model for its own reads.
                    match body.hand_over_weights() {
                        Ok(adopted) => {
                            puts(c"ROLE_GRAPH_WEIGHTS adopted=");
                            envelope::role_hex(adopted as u64);
                            puts(c"\n");
                        }
                        Err(code) => {
                            puts(c"ROLE_GRAPH_WEIGHTS_ERROR code=");
                            envelope::role_hex(code as u64);
                            puts(c"\n");
                        }
                    }
                }
                Ok(false) => {}
                Err(code) => {
                    self.graph_body_done = true;
                    self.boot.fail(envelope::role_now_ns());
                    puts(c"ROLE_GRAPH_BODY_ERROR code=");
                    envelope::role_hex(code as u64);
                    puts(c" site=");
                    envelope::role_hex(body.site() as u64);
                    puts(c" detail=");
                    envelope::role_hex(body.diagnostic());
                    puts(c" span=");
                    envelope::role_hex(body.span());
                    puts(c" extent_bytes=");
                    envelope::role_hex(body.extent_bytes());
                    puts(c"; owners_retained\n");
                }
            },
            Some(Ok(_)) => {}
            Some(Err((code, body))) if !body.is_native() => {
                self.graph_body_done = true;
                self.boot.fail(envelope::role_now_ns());
                puts(c"ROLE_GRAPH_BODY_ERROR prepare_code=");
                envelope::role_hex(*code as u64);
                puts(c" weight_loads=");
                envelope::role_hex(body.weight_loads() as u64);
                puts(c" site=");
                envelope::role_hex(body.site() as u64);
                puts(c" input_bytes=");
                envelope::role_hex(body.diagnostic() >> 32);
                puts(c" banks=");
                envelope::role_hex(body.diagnostic() & 0xffff_ffff);
                puts(c"; owners_retained\n");
            }
            Some(Err((code, _))) => {
                self.graph_body_done = true;
                self.boot.fail(envelope::role_now_ns());
                puts(c"ROLE_GRAPH_BODY_ERROR prepare_code=");
                envelope::role_hex(*code as u64);
                puts(c"; owners_retained\n");
            }
            None => {}
        }
    }

    /// Adopt the body's wire and report what it holds.
    unsafe fn native_body(&mut self) {
        if !self.body_done {
            match self.body.as_mut() {
                // A graph body's own stage reports the rest; this one is the
                // native Image's.
                Some(Ok(body)) if !body.is_native() => {}
                Some(Ok(body)) => match body.poll(envelope::role_now_ns()) {
                    Ok(true) => {
                        self.body_done = true;
                        puts(c"ROLE_NATIVE_BODY disk_steps_complete; original_modules_parsed weights_bytes=");
                        envelope::role_hex(
                            body.source(image::NativePart::Weights).bytes,
                        );
                        puts(c" rotary_bytes=");
                        envelope::role_hex(
                            body.source(image::NativePart::Rotary).bytes,
                        );
                        puts(c" programs_bytes=");
                        envelope::role_hex(
                            body.source(image::NativePart::Programs).bytes,
                        );
                        puts(c"; gpu_upload_pending\n");
                    }
                    Ok(false) => {
                        if body.ram_demand().is_some() {
                            let reclaiming = self.retained_activations.as_mut()
                                .is_some_and(|images| images.request_ram_reclaim());
                            if !reclaiming { body.refuse_ram(); }
                        }
                    }
                    Err(code) => {
                        self.body_done = true;
                        self.boot.fail(envelope::role_now_ns());
                        puts(c"ROLE_NATIVE_BODY_ERROR phase=");
                        for byte in body.phase().bytes() {
                            envelope::write_byte(byte);
                        }
                        puts(c" code=");
                        envelope::role_hex(code as u64);
                        puts(c"; owners_retained\n");
                    }
                },
                Some(Err((code, _))) => {
                    self.body_done = true;
                    self.boot.fail(envelope::role_now_ns());
                    puts(c"ROLE_NATIVE_BODY_ERROR prepare_code=");
                    envelope::role_hex(*code as u64);
                    puts(c"; owners_retained\n");
                }
                None => {}
            }
    }
    }

    /// Start the upload once the body is adopted.
    /// Map the graph body's tensor and control arenas for the GPU, once its
    /// disk Steps drained. The program arena is not mapped: the one module
    /// loader uploads the modules straight from the Image's bytes.
    unsafe fn graph_residency(&mut self) {
        if self.graph_residency_done || !self.graph_body_done {
            return;
        }
        let (Some(Ok(body)), Some(Ok(space))) =
            (self.body.as_ref(), self.gpu_space.as_mut())
        else {
            return;
        };
        if body.failed().is_some() || body.is_native() {
            return;
        }
        match self.graph_residency.as_mut() {
            None => {
                // Every tensor and control bank, at each alias VA the Image
                // declares for it; part `i` is the `i`-th alias in class
                // order. A bank sits at its own base in its class arena.
                let directory = body.directory();
                let classes = [(1usize, &directory.tensors), (2usize, directory.controls())];
                let arenas = [body.arena(1), body.arena(2)];
                // Program banks first: a template's QMDs address code in them
                // at their alias VAs, so each is mapped there in place.
                let programs = directory.program_aliases() as usize;
                let program_arena = body.arena(0);
                // The model's in-place cache, chunk by chunk from the VA its
                // code reads; then the two class arenas whole, as staging.
                let cache = body.model().cache();
                let chunks = if cache.is_some() { body.cache_chunks() } else { 0 };
                let mut count = programs + chunks + STAGING;
                for (_, tensors) in classes.iter() {
                    for b in 0..tensors.banks() {
                        count += tensors.bank(b).map_or(0, |bank| bank.aliases as usize);
                    }
                }
                // The VRAM-tier banks (tier 1, the capture's device
                // allocations) go to VRAM, group by group, as far as VRAM
                // goes while it still holds what this Instance asks for next
                // (its Code and its Resources' local memory, which its own
                // launches size). A group that does not fit stays in the
                // arena, mapped in place, like the RAM-tier banks (tier 0, the
                // capture's host-mapped memory such as the Live ports). The
                // arenas stay whole as the VRAM banks' initial content: the
                // model copies it up in its first round and puts its session
                // state back from it at each Request's start.
                let per_thread = (body.model().local_bytes_per_thread().max(16) + 15) & !15;
                let reserve = crate::gpu::launch::LocalStorage::requirements(per_thread, 512)
                    .map_or(0, |(_, bytes)| bytes)
                    + (256 << 20);
                let groups = vram_groups(&classes, |_, _, _, _| {}).map(|(sizes, groups)| {
                    let mut placed = 0usize;
                    let mut bytes_placed = 0u64;
                    for (g, &bytes) in sizes.iter().enumerate().take(groups) {
                        let (free, largest) = crate::platform::objects::with_memory(|m| {
                            (m.stats(crate::memory::Tier::Vram).free_bytes,
                             m.largest_free_aligned(crate::memory::Tier::Vram, 2 << 20).unwrap_or(0))
                        });
                        if largest < bytes || free < bytes + reserve {
                            break;
                        }
                        match space.allocate(crate::memory::Kind::Tensor, crate::memory::Tier::Vram, bytes, 2 << 20) {
                            Ok(id) => {
                                self.graph_vram[g] = Some(id);
                                placed += 1;
                                bytes_placed += bytes;
                            }
                            Err(_) => break,
                        }
                    }
                    puts(c"ROLE_GRAPH_VRAM groups=");
                    envelope::role_hex(placed as u64);
                    puts(c" of=");
                    envelope::role_hex(groups as u64);
                    puts(c" bytes=");
                    envelope::role_hex(bytes_placed);
                    puts(c" reserve=");
                    envelope::role_hex(reserve);
                    puts(c"\n");
                    groups
                });
                // Then the cache's chunks, in slot order, while VRAM still
                // holds the same reserve (design: "The Expert bank is resident
                // across VRAM and RAM from activation"). A chunk in VRAM keeps
                // its filled RAM chunk, mapped as staging: the model copies it
                // up before its first round reads the cache, and again after a
                // park. A chunk that does not fit stays in RAM, mapped in
                // place at its VA, as before.
                // The program banks before the cache: every launch of every
                // window fetches its code from them, and a RAM mapping is
                // GPU-uncached (`page_tables::pte`, REGULAR_RW_ATOMIC_UNCACHED),
                // so code in RAM costs each launch its fetches across PCIe (a
                // one-row round: 1,954 launches in 78 to 98 ms of GPU time).
                // The arena whole is the VRAM copy's initial content, mapped
                // as staging; the model copies each bank up with the cache's
                // chunks (`cache_placed`), which share one table of 64.
                let program_banks = body.directory().program_banks() as usize;
                let mut program_bytes = 0u64;
                if groups.is_ok() && program_banks != 0 && program_banks < cache_vram_limit() {
                    if let Some(bytes) = body.arena_bytes(0) {
                        let bytes = (bytes + (2 << 20) - 1) & !((2 << 20) - 1);
                        let (free, largest) = crate::platform::objects::with_memory(|m| {
                            (m.stats(crate::memory::Tier::Vram).free_bytes,
                             m.largest_free_aligned(crate::memory::Tier::Vram, 2 << 20).unwrap_or(0))
                        });
                        if largest >= bytes && free >= bytes + reserve {
                            if let Ok(id) = space.allocate(crate::memory::Kind::Tensor, crate::memory::Tier::Vram, bytes, 2 << 20) {
                                self.graph_program_vram = Some(id);
                                program_bytes = bytes;
                            }
                        }
                    }
                }
                puts(c"ROLE_GRAPH_PROGRAM_VRAM banks=");
                envelope::role_hex(program_banks as u64);
                puts(c" bytes=");
                envelope::role_hex(program_bytes);
                puts(c"\n");
                let chunk_limit = if self.graph_program_vram.is_some() {
                    cache_vram_limit() - program_banks
                } else {
                    cache_vram_limit()
                };
                let mut cache_vram = [None; 64];
                let mut staged = 0usize;
                let mut staged_bytes = 0u64;
                if groups.is_ok() {
                    for (c, cell) in cache_vram.iter_mut().enumerate().take(chunks.min(chunk_limit)) {
                        let Some((_, filled, _)) = body.cache_chunk(c) else { break };
                        let bytes = (filled + (2 << 20) - 1) & !((2 << 20) - 1);
                        let (free, largest) = crate::platform::objects::with_memory(|m| {
                            (m.stats(crate::memory::Tier::Vram).free_bytes,
                             m.largest_free_aligned(crate::memory::Tier::Vram, 2 << 20).unwrap_or(0))
                        });
                        if largest < bytes || free < bytes + reserve {
                            break;
                        }
                        match space.allocate(crate::memory::Kind::Tensor, crate::memory::Tier::Vram, bytes, 2 << 20) {
                            Ok(id) => {
                                *cell = Some(id);
                                staged += 1;
                                staged_bytes += bytes;
                            }
                            Err(_) => break,
                        }
                    }
                    puts(c"ROLE_GRAPH_CACHE_VRAM chunks=");
                    envelope::role_hex(staged as u64);
                    puts(c" of=");
                    envelope::role_hex(chunks as u64);
                    puts(c" bytes=");
                    envelope::role_hex(staged_bytes);
                    puts(c"\n");
                }
                self.graph_cache_vram = cache_vram;
                let program_vram = self.graph_program_vram;
                let program_staged = usize::from(program_vram.is_some());
                let count = count + staged + program_staged;
                let vram = self.graph_vram;
                self.graph_residency = Some(groups.and_then(|_| image::activation::residency::Residency::new(count, |index| {
                    if index + STAGING >= count {
                        let class = index + STAGING - count;
                        let (object, _) = arenas[class]?;
                        let bytes = body.arena_bytes(class + 1).ok_or(crate::Error::State)?;
                        return Ok(image::activation::residency::Part { object, offset: 0, bytes, va: 0 });
                    }
                    // A VRAM chunk's filled RAM chunk, as its staging.
                    if index + STAGING + staged >= count {
                        let (object, bytes, _) =
                            body.cache_chunk(index + STAGING + staged - count).ok_or(crate::Error::Invalid)?;
                        return Ok(image::activation::residency::Part { object, offset: 0, bytes, va: 0 });
                    }
                    if let Some(declared) = cache {
                        if index + chunks + staged + STAGING >= count {
                            let c = index + chunks + staged + STAGING - count;
                            let (object, bytes, at) = body.cache_chunk(c).ok_or(crate::Error::Invalid)?;
                            let object = cache_vram.get(c).copied().flatten().unwrap_or(object);
                            return Ok(image::activation::residency::Part { object, offset: 0, bytes, va: declared.va + at });
                        }
                    }
                    if index < programs {
                        let alias = directory.alias(index as u32).map_err(|_| crate::Error::Invalid)?;
                        let (object, _) = program_arena?;
                        return Ok(image::activation::residency::Part {
                            object: program_vram.unwrap_or(object),
                            offset: image::program_base(&directory, alias.bank)
                                .map_err(|_| crate::Error::Invalid)?,
                            bytes: directory.bank(alias.bank).map_err(|_| crate::Error::Invalid)?.bytes,
                            va: alias.va,
                        });
                    }
                    // The program arena whole, as its VRAM copy's staging.
                    if index < programs + program_staged {
                        let (object, _) = program_arena?;
                        let bytes = body.arena_bytes(0).ok_or(crate::Error::State)?;
                        return Ok(image::activation::residency::Part { object, offset: 0, bytes, va: 0 });
                    }
                    let mut i = index - programs - program_staged;
                    for (n, (_, tensors)) in classes.iter().enumerate() {
                        for b in 0..tensors.banks() {
                            let bank = tensors.bank(b).map_err(|_| crate::Error::Invalid)?;
                            if i < bank.aliases as usize {
                                let alias = tensors.alias(bank.alias + i as u32).map_err(|_| crate::Error::Invalid)?;
                                if bank.tier == 1 {
                                    let mut at = None;
                                    vram_groups(&classes, |c, k, group, offset| {
                                        if c == n && k == b {
                                            at = Some((group, offset));
                                        }
                                    })?;
                                    let (group, offset) = at.ok_or(crate::Error::Invalid)?;
                                    if let Some(object) = vram[group] {
                                        return Ok(image::activation::residency::Part {
                                            object,
                                            offset,
                                            bytes: bank.bytes,
                                            va: alias.va,
                                        });
                                    }
                                }
                                let (object, _) = arenas[n]?;
                                return Ok(image::activation::residency::Part {
                                    object,
                                    offset: image::bank_base(tensors, b)
                                        .map_err(|_| crate::Error::Invalid)?,
                                    bytes: bank.bytes,
                                    va: alias.va,
                                });
                            }
                            i -= bank.aliases as usize;
                        }
                    }
                    Err(crate::Error::Invalid)
                })));
                if let Some(Err(code)) = self.graph_residency.as_ref() {
                    self.graph_residency_done = true;
                    self.boot.fail(envelope::role_now_ns());
                    puts(c"ROLE_GRAPH_RESIDENCY_ERROR code=");
                    envelope::role_hex(*code as u64);
                    puts(c"; owners_retained\n");
                }
            }
            Some(Ok(residency)) => match residency.poll(space) {
                Ok(true) => {
                    self.graph_residency_done = true;
                    // Each VRAM chunk and its staging, to the model that
                    // copies it up.
                    let staged = self.graph_cache_vram.iter().take_while(|c| c.is_some()).count();
                    let mut placed = Ok(());
                    if let (Some(declared), Some(first)) =
                        (body.model().cache(), residency.count().checked_sub(STAGING + staged))
                    {
                        for c in 0..staged {
                            match (body.cache_chunk(c), residency.mapping(first + c)) {
                                (Some((_, bytes, at)), Ok(m)) => {
                                    body.model().cache_placed(declared.va + at, bytes, m.virtual_address())
                                }
                                _ => placed = Err(crate::Error::Invalid),
                            }
                        }
                    } else if staged != 0 {
                        placed = Err(crate::Error::Invalid);
                    }
                    // Each program bank's VRAM copy and its staging, once a
                    // bank: its aliases share the same bytes.
                    if self.graph_program_vram.is_some() && placed.is_ok() {
                        let directory = body.directory();
                        let programs = directory.program_aliases();
                        placed = residency.mapping(programs as usize).and_then(|m| {
                            let staging = m.virtual_address();
                            let mut seen = [false; 64];
                            for a in 0..programs {
                                let alias = directory.alias(a).map_err(|_| crate::Error::Invalid)?;
                                let b = alias.bank as usize;
                                if *seen.get(b).ok_or(crate::Error::Capacity)? {
                                    continue;
                                }
                                seen[b] = true;
                                let base = image::program_base(&directory, alias.bank).map_err(|_| crate::Error::Invalid)?;
                                let bytes = directory.bank(alias.bank).map_err(|_| crate::Error::Invalid)?.bytes;
                                body.model().cache_placed(alias.va, bytes, staging + base);
                            }
                            Ok(())
                        });
                    }
                    if let Err(code) = placed {
                        self.boot.fail(envelope::role_now_ns());
                        puts(c"ROLE_GRAPH_RESIDENCY_ERROR code=");
                        envelope::role_hex(code as u64);
                        puts(c" cache_staging; owners_retained\n");
                        return;
                    }
                    puts(c"ROLE_GRAPH_RESIDENCY mapped parts=");
                    envelope::role_hex(residency.count() as u64);
                    // Every tier's Objects share one record table.
                    puts(c" objects=");
                    envelope::role_hex(crate::platform::objects::with_memory(|m| m.objects().count()) as u64);
                    puts(c" capacity=");
                    envelope::role_hex(crate::platform::objects::OBJECTS as u64);
                    puts(c"; graph_code_pending\n");
                }
                Ok(false) => {}
                Err(code) => {
                    self.graph_residency_done = true;
                    self.boot.fail(envelope::role_now_ns());
                    puts(c"ROLE_GRAPH_RESIDENCY_ERROR code=");
                    envelope::role_hex(code as u64);
                    puts(c" mmu=");
                    envelope::role_hex(residency.mmu_error().map_or(0, |e| e as u64 + 1));
                    puts(c"; owners_retained\n");
                }
            },
            Some(Err(_)) => {}
        }
    }

    /// A graph Image's Code: its model's program list over the Image's own
    /// bytes, its arenas as the tensor parts, a compute channel from the
    /// same pool. Resources and Acceptance follow it unchanged.
    unsafe fn graph_code_start(&mut self) -> crate::Result<()> {
        let (Some(Ok(body)), Some(Ok(residency))) =
            (self.body.as_ref(), self.graph_residency.as_ref())
        else {
            return Err(crate::Error::State);
        };
        if body.is_native() {
            return Err(crate::Error::State);
        }
        let model = body.model();
        // The model's bindings, then the same list as Program records.
        let capacity = 512usize;
        let bindings_bytes = capacity * core::mem::size_of::<image::KernelBinding<'static>>();
        let programs_bytes = capacity * core::mem::size_of::<image::Program<'static>>();
        self.graph_code_site = 1;
        let storage = crate::platform::objects::RamBuffer::allocate(
            4,
            (bindings_bytes + programs_bytes) as u64,
            16,
        )
        .map_err(|_| crate::Error::Capacity)?;
        self.graph_code_site = 2;
        let base = storage.pointer();
        let bindings = core::slice::from_raw_parts_mut(
            base.cast::<image::KernelBinding<'static>>(),
            capacity,
        );
        for b in bindings.iter_mut() {
            core::ptr::write(b, image::KernelBinding { bank: 0, offset: 0, bytes: 0, function_only: false, symbol: b"" });
        }
        let count = model.kernel_bindings(bindings)?;
        self.graph_code_bindings = count;
        let programs = core::slice::from_raw_parts_mut(
            base.add(bindings_bytes).cast::<image::Program<'static>>(),
            count,
        );
        for (i, b) in bindings[..count].iter().enumerate() {
            core::ptr::write(&mut programs[i], b.program());
        }
        let programs: &'static [image::Program<'static>] = programs;
        self.graph_programs = Some(storage);
        let input = body.input();
        let payload = image::ProgramPayload::new(
            image::FileRange { offset: 0, bytes: input.len() as u64 },
            input,
        )
        .map_err(|_| crate::Error::Invalid)?;
        let operands = residency.mappings()?;
        let id = body.next_step_id()?;
        let instance = body.instance();
        let (Some(Ok(space)), Some(Ok(channels))) = (self.gpu_space.as_mut(), self.native_channels.as_mut()) else {
            return Err(crate::Error::State);
        };
        self.graph_code_site = 3;
        let taken = channels.take_compute().map_err(|_| crate::Error::Capacity)?;
        self.graph_code_site = 4;
        self.native_code = Some(image::activation::code::Code::new_graph(
            image::Programs::Bound { list: programs, key: model.facts().key },
            payload,
            model,
            operands,
            taken,
            id,
            instance,
            space,
            envelope::role_now_ns(),
            self.models,
        ));
        Ok(())
    }

    unsafe fn native_upload_start(&mut self) {
        if !self.native_upload_started {
            if let (Some(Ok(body)), Some(Ok(space)), Some(Ok(channels))) = (
                self.body.as_ref(),
                self.gpu_space.as_mut(),
                self.native_channels.as_mut(),
            ) {
                let body = body else { return };
                if !body.is_native() { return };
                self.native_upload_started = true;
                match channels.take_compute() {
                    Ok(channel) => {
                        self.native_upload =
                            Some(image::activation::upload::Upload::new(
                                body,
                                channel,
                                space,
                                envelope::role_now_ns(),
                            ))
                    }
                    Err(code) => {
                        self.native_upload_done = true;
                        self.boot.fail(envelope::role_now_ns());
                        puts(c"ROLE_NATIVE_UPLOAD_ERROR channel_code=");
                        envelope::role_hex(code as u64);
                        puts(c"; owners_retained\n");
                    }
                }
            }
    }
    }

    /// Poll the upload to its fence, or its error.
    unsafe fn native_upload(&mut self) {
        if !self.native_upload_done {
            if let (Some(upload), Some(Ok(body)), Some(Ok(space))) =
                (self.native_upload.as_mut(), self.body.as_ref(), self.gpu_space.as_mut())
            {
                let body = body else { return };
                if !body.is_native() { return };
                match upload {
                    Ok(upload) => match upload.poll(body, space, envelope::role_now_ns()) {
                        Ok(true) => {
                            self.native_upload_done = true;
                            puts(c"ROLE_NATIVE_UPLOAD tensors_fenced queue=");
                            envelope::role_hex(upload.queue_id() as u64);
                            let parts = upload.tensor_parts().unwrap();
                            puts(c" weights_bytes=");
                            envelope::role_hex(parts[0].source.bytes);
                            puts(c" rotary_bytes=");
                            envelope::role_hex(parts[1].source.bytes);
                            puts(c"; code_kv_binding_pending\n");
                        }
                        Ok(false) => {}
                        Err(code) => {
                            self.native_upload_done = true;
                            self.boot.fail(envelope::role_now_ns());
                            puts(c"ROLE_NATIVE_UPLOAD_ERROR code=");
                            envelope::role_hex(code as u64);
                            puts(c" map_index=");
                            envelope::role_hex(upload.map_index() as u64);
                            if let Some(e) = upload.mmu_error() {
                                puts(c" mmu_code=");
                                envelope::role_hex(e as u64);
                            }
                            puts(c"; owners_retained\n");
                        }
                    },
                    Err((code, upload, _channel)) => {
                        self.native_upload_done = true;
                        self.boot.fail(envelope::role_now_ns());
                        puts(c"ROLE_NATIVE_UPLOAD_ERROR prepare_code=");
                        envelope::role_hex(*code as u64);
                        if let Some(u) = upload {
                            if let Some(e) = u.mmu_error() {
                                puts(c" mmu_code=");
                                envelope::role_hex(e as u64);
                            }
                        }
                        puts(c"; owners_retained\n");
                    }
                }
            }
    }
    }

    /// Start code once the upload fenced.
    unsafe fn native_code_start(&mut self) {
        if self.graph_residency_done && !self.native_code_started {
            if matches!(self.graph_residency, Some(Ok(_))) {
                self.native_code_started = true;
                if let Err(code) = self.graph_code_start() {
                    self.native_code_done = true;
                    self.boot.fail(envelope::role_now_ns());
                    puts(c"ROLE_GRAPH_CODE_ERROR start_code=");
                    envelope::role_hex(code as u64);
                    puts(c" site=");
                    envelope::role_hex(self.graph_code_site as u64);
                    let ram = crate::platform::objects::with_memory(|m| m.stats(crate::memory::Tier::Ram));
                    puts(c" objects=");
                    envelope::role_hex(crate::platform::objects::with_memory(|m| m.objects().count()) as u64);
                    puts(c" ram_objects=");
                    envelope::role_hex(ram.allocations as u64);
                    puts(c" ram_free=");
                    envelope::role_hex(ram.free_bytes);
                    puts(c" ram_largest=");
                    envelope::role_hex(ram.largest_free);
                    puts(c"; owners_retained\n");
                } else {
                    // The graph form's answer to `graph_code_pending`: its
                    // bindings and programs came from the Image's kernel list,
                    // through the same Code the native form uses.
                    puts(c"ROLE_GRAPH_CODE graph_bound bindings=");
                    envelope::role_hex(self.graph_code_bindings as u64);
                    puts(c"; graph_acceptance_pending\n");
                }
            }
            return;
        }
        if self.body_done && self.native_upload_done && !self.native_code_started {
            if let (Some(Ok(body)), Some(Ok(tensors)), Some(Ok(space))) = (
                self.body.as_ref(),
                self.native_upload.as_mut(),
                self.gpu_space.as_mut(),
            ) {
                let body = body else { return };
                if !body.is_native() { return };
                self.native_code_started = true;
                self.native_code = Some(image::activation::code::Code::new(
                    body,
                    tensors,
                    space,
                    envelope::role_now_ns(),
                    self.models,
                ));
            }
    }
    }

    /// Poll code to its fence, or its error.
    unsafe fn native_code(&mut self) {
        if !self.native_code_done {
            if let (Some(code), Some(Ok(space))) = (self.native_code.as_mut(), self.gpu_space.as_mut()) {
                match code {
                    Ok(code) => match code.poll(space, envelope::role_now_ns()) {
                        Ok(true) => {
                            self.native_code_done = true;
                            let layout = code.layout();
                            puts(c"ROLE_NATIVE_CODE modules_fenced count=");
                            envelope::role_hex(layout.modules as u64);
                            puts(c" entries=");
                            envelope::role_hex(layout.entries as u64);
                            puts(c" functions=");
                            envelope::role_hex(layout.functions as u64);
                            puts(c" staging_bytes=");
                            envelope::role_hex(layout.staging_bytes as u64);
                            puts(c"; kv_inputs_binding_pending\n");
                        }
                        Ok(false) => {}
                        Err(error) => {
                            self.native_code_done = true;
                            self.boot.fail(envelope::role_now_ns());
                            puts(c"ROLE_NATIVE_CODE_ERROR code=");
                            envelope::role_hex(error as u64);
                            puts(c" map_index=");
                            envelope::role_hex(code.map_index() as u64);
                            let (mmu, module) = code.errors();
                            if let Some(e) = mmu {
                                puts(c" mmu_code=");
                                envelope::role_hex(e as u64);
                            }
                            if let Some(e) = module {
                                puts(c" module_code=");
                                envelope::role_hex(e as u64);
                            }
                            puts(c"; owners_retained\n");
                        }
                    },
                    Err((error, code)) => {
                        self.native_code_done = true;
                        self.boot.fail(envelope::role_now_ns());
                        puts(c"ROLE_NATIVE_CODE_ERROR prepare_code=");
                        envelope::role_hex(*error as u64);
                        if let Some(code) = code {
                            let (mmu, module) = code.errors();
                            if let Some(e) = mmu {
                                puts(c" mmu_code=");
                                envelope::role_hex(e as u64);
                            }
                            if let Some(e) = module {
                                puts(c" module_code=");
                                envelope::role_hex(e as u64);
                            }
                        }
                        puts(c"; owners_retained\n");
                    }
                }
            }
    }
    }

    /// Start resources once code fenced.
    unsafe fn native_resources_start(&mut self) {
        if self.native_code_done && !self.native_resources_started {
            if let (Some(Ok(code)), Some(Ok(space))) =
                (self.native_code.as_mut(), self.gpu_space.as_mut())
            {
                self.native_resources_started = true;
                self.native_resources =
                    Some(image::activation::resources::Resources::new(
                        code,
                        space,
                        envelope::role_now_ns(),
                    ));
            }
    }
    }

    /// Poll resources to their fence, or their error.
    unsafe fn native_resources(&mut self) {
        if !self.native_resources_done {
            if let (Some(resources), Some(Ok(space))) =
                (self.native_resources.as_mut(), self.gpu_space.as_mut())
            {
                match resources {
                    Ok(resources) => match resources.poll(space, envelope::role_now_ns()) {
                        Ok(true) => {
                            self.native_resources_done = true;
                            let registry = resources.registry().unwrap();
                            let windows = resources.windows().unwrap();
                            puts(c"ROLE_NATIVE_RESOURCES entries_local_fenced instance=");
                            envelope::role_hex(resources.instance());
                            puts(c" entries=");
                            envelope::role_hex(registry.entries.len() as u64);
                            puts(c" functions=");
                            envelope::role_hex(registry.functions.len() as u64);
                            puts(c" local_bytes=");
                            envelope::role_hex(resources.local_bytes());
                            puts(c" local_window=");
                            envelope::role_hex(windows.local);
                            puts(c" shared_window=");
                            envelope::role_hex(windows.shared);
                            puts(c" kv_bytes=");
                            envelope::role_hex(resources.kv_bytes());
                            puts(c" kv_slots=");
                            envelope::role_hex(u64::from(resources.kv_slots()));
                            puts(c"; context_binding_pending\n");
                            puts(c"ROLE_NATIVE_INPUTS pool_inputs_fenced instance=");
                            envelope::role_hex(resources.instance());
                            puts(c"; binding_pending\n");
                        }
                        Ok(false) => {}
                        Err(error) => {
                            self.native_resources_done = true;
                            self.boot.fail(envelope::role_now_ns());
                            puts(c"ROLE_NATIVE_RESOURCES init_error code=");
                            envelope::role_hex(error as u64);
                            let (index, mmu, entry) = resources.errors();
                            puts(c" map_index=");
                            envelope::role_hex(index as u64);
                            if let Some(e) = mmu {
                                puts(c" mmu_code=");
                                envelope::role_hex(e as u64);
                            }
                            if let Some(e) = entry {
                                puts(c" entry_code=");
                                envelope::role_hex(e as u64);
                            }
                            puts(c"; owners_retained\n");
                        }
                    },
                    Err((error, resources)) => {
                        self.native_resources_done = true;
                        self.boot.fail(envelope::role_now_ns());
                        puts(c"ROLE_NATIVE_RESOURCES init_error prepare_code=");
                        envelope::role_hex(*error as u64);
                        if let Some(resources) = resources {
                            let (_, mmu, entry) = resources.errors();
                            if let Some(e) = mmu {
                                puts(c" mmu_code=");
                                envelope::role_hex(e as u64);
                            }
                            if let Some(e) = entry {
                                puts(c" entry_code=");
                                envelope::role_hex(e as u64);
                            }
                            // Every size it computed, at once, so one boot
                            // names which allocation was too large.
                            let names: [&core::ffi::CStr; 7] = [c" kv_bytes=", c" kv_tokens=", c" local_bytes=",
                                c" local_thread=", c" templates_bytes=", c" input_bytes=", c" native_bytes="];
                            for (name, value) in names.iter().zip(resources.sizes()) {
                                puts(name);
                                envelope::role_hex(value);
                            }
                        } else {
                            puts(c" owner=none");
                        }
                        puts(c"; owners_retained\n");
                    }
                }
            }
    }
    }

    /// Start acceptance once resources fenced.
    unsafe fn native_acceptance_start(&mut self) {
        if self.native_resources_done && !self.native_acceptance_started {
            if let (Some(Ok(resources)), Some(Ok(space))) = (self.native_resources.as_ref(), self.gpu_space.as_mut()) {
                if resources.completed_step().is_ok() {
                    self.native_acceptance_started = true;
                    self.native_acceptance = Some(image::activation::acceptance::Acceptance::new(
                        resources, space, envelope::role_now_ns()));
                }
            }
    }
    }

    /// Poll acceptance to its fence, or its error.
    unsafe fn native_acceptance(&mut self) {
        let mut accepted=false;
        if !self.native_acceptance_done {
            if let (Some(acceptance), Some(Ok(resources)), Some(Ok(space))) =
                (self.native_acceptance.as_mut(), self.native_resources.as_mut(), self.gpu_space.as_mut()) {
                match acceptance {
                    Ok(a) => match a.poll(resources, space, envelope::role_now_ns()).and_then(|prepared| {
                        if prepared { crate::engine::bind_image(a, resources, None)?; }
                        Ok(prepared)
                    }) {
                        Ok(true) => {
                            self.native_acceptance_done = true;
                            puts(c"ROLE_NATIVE_ACCEPTANCE bound instance=");
                            envelope::role_hex(a.instance());
                            puts(c" descriptor_bytes=");
                            envelope::role_hex(a.layout().descriptors as u64);
                            puts(c" push_words=");
                            envelope::role_hex(a.layout().push_words as u64);
                            puts(c"; context_and_model_execution_pending\n");
                            if self.graph_residency_done {
                                puts(c"ROLE_GRAPH_ACCEPTANCE bound instance=");
                                envelope::role_hex(a.instance());
                                puts(c"; graph_execution_pending\n");
                            }
                            puts(c"ROLE_NATIVE_ROUNDS work_data_ready instance=");
                            envelope::role_hex(a.instance());
                            puts(c" image=");envelope::role_hex(a.image_key());
                            puts(c" workspace_bytes=");
                            envelope::role_hex(a.workspace_bytes());
                            puts(c" compute_units=");
                            envelope::role_hex(a.compute_units() as u64);
                            puts(c"; model_execution_pending\n");
                            // The boot ends here: the owner loop serves what
                            // this pass bound. `Stage::` has had these two
                            // names since the C boot log and nothing entered
                            // them, so a reader could not see serving begin.
                            let now = envelope::role_now_ns();
                            let _ = self.boot.enter(crate::platform::boot::Stage::TextOwner, now);
                            let _ = self.boot.enter(crate::platform::boot::Stage::Serving, now);
                            accepted=true;
                        }
                        Ok(false) => {}
                        Err(e) => {
                            self.native_acceptance_done = true;
                            self.boot.fail(envelope::role_now_ns());
                            puts(c"ROLE_NATIVE_ACCEPTANCE bind_error code=");
                            envelope::role_hex(e as u64);
                            let (index, mmu) = a.errors();
                            puts(c" map_index="); envelope::role_hex(index as u64);
                            if let Some(e) = mmu {puts(c" mmu_code=");envelope::role_hex(e as u64);}
                            puts(c"; owners_retained\n");
                        }
                    },
                    Err((e, retained)) => {
                        self.native_acceptance_done = true;
                        self.boot.fail(envelope::role_now_ns());
                        puts(c"ROLE_NATIVE_ACCEPTANCE prepare_error code=");
                        envelope::role_hex(*e as u64);
                        // The staging which failed: prepare records the MMU
                        // refusal where every allocation records it, so this
                        // names the arena rather than the whole prepare.
                        if let Some(a) = retained.as_ref() {
                            if let Some(m) = a.errors().1 { puts(c" mmu_code="); envelope::role_hex(m as u64); }
                        }
                        puts(c"; owners_retained\n");
                    }
                }
            }
        }
        if accepted {
            if let Err(code)=self.continue_images(){
                self.native_catalogue_done=true;
                self.boot.fail(envelope::role_now_ns());
                puts(c"ROLE_NATIVE_IMAGE source_error continuation_code=");envelope::role_hex(code as u64);
                puts(c"; owners_retained\n");
            }
        }
    }
}

/// Registry links define traversal order; IDs only identify entries. A new
/// registration may prepend a larger ID while the previous Store keeps a disk
/// Snapshot. Include that cursor last after wrapping, regardless of its value.
fn next_prefix_store(cursor:u64,mut next:impl FnMut(u64)->Option<u64>,mut waiting:impl FnMut(u64)->bool)->Option<u64>{
    for wrap in [false,true] {
        if wrap && cursor==0{break}
        let mut after=if wrap{0}else{cursor};
        while let Some(id)=next(after) {
            after=id;
            if waiting(id){return Some(id)}
            if wrap && id==cursor{break}
        }
    }
    None
}

#[cfg(test)]
mod progress_tests {
    use super::{moved, positions, next_prefix_store, STAGES};

    #[test]
    fn cache_readback_reaches_its_previous_store_after_a_new_registry_head(){
        // Boot registered0.6B=1 and8B=2; while2 retained its disk Snapshot,
        // Flash=3 became the newest head. next() follows these actual links.
        let links=[3,2,1];
        let next=|after|if after==0{links.first().copied()}else{
            links.iter().position(|id|*id==after).and_then(|at|links.get(at+1)).copied()
        };
        assert_eq!(next_prefix_store(2,next,|id|id==2),Some(2),"pending8B readback cannot be skipped by newer Flash3");
        assert_eq!(next_prefix_store(2,next,|id|id!=2),Some(1),"registry successor goes before wrapped head");
        assert_eq!(next_prefix_store(1,next,|_|true),Some(3),"end wraps to actual head");
        assert_eq!(next_prefix_store(3,next,|_|true),Some(2));
        assert_eq!(next_prefix_store(99,next,|id|id==2),Some(2),"retired cursor wraps from head");
        let mut visited=alloc::vec::Vec::new();
        assert_eq!(next_prefix_store(2,next,|id|{visited.push(id);false}),None);
        assert_eq!(visited,[1,3,2],"each registered Store visited once; cursor is last");
        visited.clear();
        assert_eq!(next_prefix_store(0,next,|id|{visited.push(id);false}),None);
        assert_eq!(visited,links,"an initial idle scan visits the head only once");
        assert_eq!(next_prefix_store(0,|_|None,|_|true),None);
    }

    #[test]
    fn each_stage_owns_its_own_bit() {
        // The driver spins exactly when this number is unchanged, so each
        // stage flag must reach its own bit. A stage added without one
        // would spin a boot that is still moving.
        assert_eq!(positions(&[false; 14]), 0);
        let mut flags = [false; 15];
        flags[0] = true;
        assert_eq!(positions(&flags), 1, "the disk stage's own bit");
        flags[14] = true;
        assert_eq!(positions(&flags), 1 | (1 << 14), "and acceptance's");
        assert_ne!(positions(&flags), 1);
        // One bit per stage and one stage per bit: a stage added to the
        // list without a flag (or the reverse) would make the driver's
        // "nothing moved" answer lie.
        assert_eq!(STAGES.len(), flags.len());
    }

    #[test]
    fn a_pass_that_only_served_is_not_idle() {
        // `progress` covers the boot. Once every stage is finished the
        // serving pass is the only thing that can move, so a served
        // connection must not read as "nothing happened": the driver
        // would stop polling and no boot stage would ever advance again.
        let settled = positions(&[true; 14]);
        assert!(moved(true, settled, settled), "serving is movement");
        assert!(!moved(false, settled, settled), "nothing at all is not");
    }
}
