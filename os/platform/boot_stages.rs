// SPDX-License-Identifier: MIT
//! The boot, as stages the owner loop polls.
//!
//! `entry` is the driver: it builds one `Owner` and calls `poll` until the
//! machine stops moving. The stages live here because each has its own
//! lifetime - the disk it opened, the System over it, the Image on it - and
//! the one that finishes hands its result to the next.

use crate::platform::envelope;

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
/// The graph Image's bank mappings and driver windows. They must outlive the
/// registry that borrows them, and the guest has no allocator here, so they
/// live in this one owner-scoped slot exactly as the boot tables do.
static mut GRAPH_MAPPED: [Option<crate::gpu::device::space::Mapped>; 32] =
    [const { None }; 32];
static mut GRAPH_WINDOWS: [Option<crate::gpu::device::space::Reservation>; 2] =
    [const { None }; 2];
/// The one mapping the entries bind through: a graph Image's program banks
/// share a single arena object, and its registry maps that once.
static mut GRAPH_ARENA_MAPPING: [Option<crate::gpu::device::space::Mapped>; 3] =
    [const { None }; 3];
/// The arena mapping's ticket while its MMU fence is in flight.
static mut GRAPH_ARENA_PENDING: [Option<crate::gpu::device::space::Pending>; 3] =
    [const { None }; 3];
/// The one template buffer: the entry and function arrays plus every
/// kernel's constant bank. Allocated once, on the first pass that needs it.
static mut GRAPH_TEMPLATES: Option<crate::platform::objects::RamBuffer> = None;
/// The template RAM's mapping: a kernel's constant bank is read by the GPU,
/// so its VA must name mapped memory, exactly as a native Image's template
/// buffer does. One mapping for the whole buffer, which is allocated once.
static mut GRAPH_TEMPLATE_MAPPING: Option<crate::gpu::device::space::Mapped> = None;
/// That mapping's ticket while its MMU fence is in flight.
static mut GRAPH_TEMPLATE_PENDING: Option<crate::gpu::device::space::Pending> = None;

const STAGES: [unsafe fn(&mut Owner); 15] = [
    Owner::disk,
    Owner::payloads,
    Owner::gpu_restore,
    Owner::native_image,
    Owner::native_body,
    Owner::flash_body,
    Owner::flash_registry,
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
    disk_startup: Option<core::result::Result<crate::disk::nvme_device::Startup, i32>>,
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
    native_sources: crate::image::loading::NativeSources,
    retained_activations: Option<crate::engine::Retained>,
    refused_activation: Option<crate::engine::Completed>,
    native_catalogue_done: bool,
    native_image: Option<core::result::Result<
        crate::image::activation::Activation,
        (crate::engine::objects::Error, Option<crate::image::activation::Activation>),
    >>,
    native_image_done: bool,
    native_tokenizer: Option<&'static [u8]>,
    native_body: Option<core::result::Result<
        crate::image::activation::body::Body,
        (crate::engine::objects::Error, crate::image::activation::body::Body),
    >>,
    native_body_done: bool,
    /// A graph Image's own banks, read through the same reader and Step.
    flash_body: Option<core::result::Result<
        crate::image::activation::graph_body::GraphBody,
        (
            crate::engine::objects::Error,
            crate::image::activation::graph_body::GraphBody,
        ),
    >>,
    flash_body_done: bool,
    /// A graph Image's bound registry: one `Entry` per prompt kernel over the
    /// bank that kernel lives in, plus the RAM that holds the entries and
    /// their constant banks.
    /// The bound registry, or the code that refused it. The template buffer,
    /// the windows and the bank counts it binds through are statics that
    /// outlive this owner; keeping a second copy here only disagreed.
    flash_registry:
        Option<core::result::Result<crate::image::activation::graph_body::GraphRegistry<'static>, u32>>,
    flash_registry_done: bool,
    /// Whether the mapping's in-flight fence has already been reported, so a
    /// long fence prints one line rather than one per pass.
    flash_registry_pending: bool,
    native_upload: Option<core::result::Result<
        crate::image::activation::upload::Upload<'static>,
        (crate::engine::objects::Error, Option<crate::image::activation::upload::Upload<'static>>, Option<crate::gpu::device::channels::Taken<'static>>),
    >>,
    native_upload_started: bool,
    native_upload_done: bool,
    native_code: Option<core::result::Result<
        crate::image::activation::code::Code<'static>,
        (crate::engine::objects::Error, Option<crate::image::activation::code::Code<'static>>),
    >>,
    native_code_started: bool,
    native_code_done: bool,
    native_resources: Option<core::result::Result<
        crate::image::activation::resources::Resources<'static>,
        (crate::engine::objects::Error, Option<crate::image::activation::resources::Resources<'static>>),
    >>,
    native_resources_started: bool,
    native_resources_done: bool,
    native_acceptance: Option<core::result::Result<
        crate::image::activation::acceptance::Acceptance,
        (crate::engine::objects::Error, Option<crate::image::activation::acceptance::Acceptance>),
    >>,
    native_acceptance_started: bool,
    native_acceptance_done: bool,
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
            native_sources: crate::image::loading::NativeSources::new(),
            retained_activations: None,
            refused_activation: None,
            native_catalogue_done: false,
            native_image: None,
            native_image_done: false,
            native_tokenizer: None,
            native_body: None,
            flash_body: None,
            native_body_done: false,
            flash_body_done: false,
            flash_registry: None,
            flash_registry_done: false,
            flash_registry_pending: false,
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
        // The driver serves and polls model work between these calls. A
        // stage can post/poll its bounded Step, but cannot monopolize a whole
        // startup chain before an already Ready Instance gets another pass.
        let stage = STAGES[self.stage_cursor];
        self.stage_cursor = (self.stage_cursor + 1) % STAGES.len();
        unsafe { stage(self) };
        let placed=match(self.retained_activations.as_mut(),self.gpu_space.as_mut()){
            (Some(images),Some(Ok(space)))=>unsafe{images.poll(space,envelope::role_now_ns())},
            _=>false,
        };
        moved(placed, before, self.progress())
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
            self.native_body_done,
            self.flash_body_done,
            self.flash_registry_done,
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
                    envelope::role_hex(code as u64);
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
                                Ok(crate::image::ModelSource::Native { image }) => {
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
                            envelope::role_hex(code as u64);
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
                puts(c"ROLE_NATIVE_CATALOGUE source_index=");envelope::role_hex(index as u64);
                puts(c"; same_activation_owner\n");
                self.native_image=Some(crate::image::activation::Activation::open(source,first_step,envelope::role_now_ns(),self.models));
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
        if self.retained_activations.is_none()
            || !matches!(self.native_image,Some(Ok(_))) || !matches!(self.native_body,Some(Ok(_)))
            || !matches!(self.native_upload,Some(Ok(_))) || !matches!(self.native_code,Some(Ok(_)))
            || !matches!(self.native_resources,Some(Ok(_))) || !matches!(self.native_acceptance,Some(Ok(_))) {
            return Err(crate::Error::State);
        }
        let first_step=self.native_resources.as_ref().and_then(|r|r.as_ref().ok())
            .ok_or(crate::Error::State)?.completed_step()?.id().checked_add(1).ok_or(crate::Error::Capacity)?;
        let held=crate::engine::Completed::new(
            self.native_image.take().ok_or(crate::Error::State)?.ok().ok_or(crate::Error::State)?,
            self.native_body.take().ok_or(crate::Error::State)?.ok().ok_or(crate::Error::State)?,
            self.native_upload.take().ok_or(crate::Error::State)?.ok().ok_or(crate::Error::State)?,
            self.native_code.take().ok_or(crate::Error::State)?.ok().ok_or(crate::Error::State)?,
            self.native_resources.take().ok_or(crate::Error::State)?.ok().ok_or(crate::Error::State)?,
            self.native_acceptance.take().ok_or(crate::Error::State)?.ok().ok_or(crate::Error::State)?,
        );
        match self.retained_activations.as_mut().ok_or(crate::Error::State)?.push(held){
            Ok(())=>{},Err((e,held))=>{self.refused_activation=Some(held);return Err(e);},
        }
        // The cursor, not a model/default ordinal, decides whether to continue.
        self.start_next_image(first_step)?;
        if !self.native_catalogue_done {
            self.native_image_done=false;self.native_body_done=false;
            self.native_upload_started=false;self.native_upload_done=false;
            self.native_code_started=false;self.native_code_done=false;
            self.native_resources_started=false;self.native_resources_done=false;
            self.native_acceptance_started=false;self.native_acceptance_done=false;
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
                            match self.native_tokenizer.ok_or(crate::Error::State)
                                .and_then(|text| {
                                    let model = image.graph_model()?;
                                    let instance = match image.instance() {
                                        Some(id) => id,
                                        None => {
                                            crate::server::register_text(text, description.key, description.name, crate::image::ImageFormat::Graph)?;
                                            crate::engine::owner::create_graph_from_image(&model.facts(), description.name, image.graph_bytes()?, crate::Policy::RoundRobin)?
                                        }
                                    };
                                    image.take_graph(instance)
                                }) {
                                Ok(parts) => {
                                    puts(c"ROLE_FLASH_INSTANCE registered id=");
                                    envelope::role_hex(parts.instance);
                                    puts(c"; banks_pending\n");
                                    self.flash_body = Some(
                                        crate::image::activation::graph_body::GraphBody::new(
                                            parts,
                                            envelope::role_now_ns(),
                                        ),
                                    );
                                }
                                Err(code) => {
                                    self.boot.fail(envelope::role_now_ns());
                                    puts(c"ROLE_FLASH_INSTANCE_ERROR handoff_code=");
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
                                        crate::server::register_text(text, bounds.key, name, crate::image::ImageFormat::Native)?;
                                        crate::engine::owner::create_from_image(&bounds, name, image.header()?.weights().bytes, crate::Policy::RoundRobin)?
                                    }
                                };
                                image.take_parts(instance)
                            }) {
                            Ok(parts) => {
                                puts(c"ROLE_NATIVE_INSTANCE registered id=");
                                envelope::role_hex(parts.instance);
                                puts(c"; activating\n");
                                self.native_body =
                                    Some(crate::image::activation::body::Body::new(
                                        parts,
                                        envelope::role_now_ns(),
                                    ))
                            }
                            Err(code) => {
                                self.native_body_done = true;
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

    /// Bind the graph Image's registry once its body drained.
    ///
    /// A graph Image's directory names only banks; the model's own prompt
    /// names which kernel lives in which, so the model fills the binding
    /// list. Each bank is mapped at the alias VA the Image was built for
    /// (`reserve_at`, not whichever range the broker would hand out), and the
    /// entry array plus constant banks live in one RAM buffer, so there is no
    /// second allocator. Then the model validates the registry it will run.
    unsafe fn flash_registry(&mut self) {
        if self.flash_registry_done {
            return;
        }
        let Some(Ok(body)) = self.flash_body.as_ref() else {
            return;
        };
        if !self.flash_body_done {
            return;
        }
        let Some(space) = self.gpu_space.as_mut().and_then(|s| s.as_mut().ok()) else {
            self.flash_registry_done = true;
            self.flash_registry = Some(Err(0));
            puts(c"ROLE_FLASH_REGISTRY_ERROR code=1; owners_retained\n");
            return;
        };
        // A posted mapping's MMU fence finishes on a later pass: `Busy` from
        // `finish` is the ticket still in flight, which a native Code step
        // also treats as "come back", never as a failure. The parked tickets
        // are resumed in the arena loop below, before anything is recomputed,
        // so no second lease is ever taken.
        let model = body.model();
        // The model's own list. A fixed array because the guest has no
        // allocator here; `Capacity` carries the number it needed, so an
        // Image with more kernels names the size instead of failing blind.
        const SLOTS: usize = 512;
        let mut bindings = [crate::image::KernelBinding {
            bank: 0,
            offset: 0,
            bytes: 0,
            function_only: false,
            symbol: &[],
        }; SLOTS];
        let count = match model.kernel_bindings(&mut bindings) {
            Ok(count) => count,
            Err(code) => {
                self.flash_registry_done = true;
                self.flash_registry = Some(Err(code as u32));
                self.boot.fail(envelope::role_now_ns());
                puts(c"ROLE_FLASH_REGISTRY_ERROR code=");
                envelope::role_hex(code as u64);
                puts(c" site=1 slots=");
                envelope::role_hex(SLOTS as u64);
                puts(c"; owners_retained\n");
                return;
            }
        };
        let bindings = &bindings[..count];
        // Bank geometry: the arena holds every program bank one after
        // another from zero, so bank `k` sits at `k * bytes` inside it. The
        // Image's alias table names where each bank must APPEAR; those VAs
        // are scattered, and a Mapping covers a whole object with no offset,
        // so the arena is mapped once at bank 0's own alias and every entry
        // binds its bank at its offset inside that one mapping.
        let banks = body.banks();
        let first = body.bank_alias(0).unwrap_or(0);
        let last = body.bank_alias(banks.saturating_sub(1)).unwrap_or(0);
        let bank_bytes = match body.program_bank(0) {
            Ok(bank) => bank.bytes.len() as u64,
            Err(code) => {
                self.flash_registry_done = true;
                self.flash_registry = Some(Err(code as u32));
                self.boot.fail(envelope::role_now_ns());
                puts(c"ROLE_FLASH_REGISTRY_ERROR code=");
                envelope::role_hex(code as u64);
                puts(c" site=2; owners_retained\n");
                return;
            }
        };
        // The Image's alias table descends, so the two ends are compared for
        // presence, not for order.
        if first == 0 || last == 0 || first == last || bank_bytes == 0 {
            self.flash_registry_done = true;
            self.flash_registry = Some(Err(3));
            self.boot.fail(envelope::role_now_ns());
            puts(c"ROLE_FLASH_REGISTRY_ERROR code=3; owners_retained\n");
            return;
        }
        let program = match body.program_arena() {
            Ok(pair) => pair,
            Err(code) => {
                self.flash_registry_done = true;
                self.flash_registry = Some(Err(code as u32));
                self.boot.fail(envelope::role_now_ns());
                puts(c"ROLE_FLASH_REGISTRY_ERROR code=");
                envelope::role_hex(code as u64);
                puts(c" site=4; owners_retained\n");
                return;
            }
        };
        // Two driver windows, one 4 GiB lease each, as a native Image leases.
        let windows = &mut *core::ptr::addr_of_mut!(GRAPH_WINDOWS);
        for window in windows.iter_mut() {
            // A retry pass must not take a second lease for the same window.
            if window.is_some() {
                continue;
            }
            match space.reserve(1 << 32, 1 << 32) {
                Ok(r) => *window = Some(r),
                Err(code) => {
                    self.flash_registry_done = true;
                    self.flash_registry = Some(Err(6));
                    self.boot.fail(envelope::role_now_ns());
                    puts(c"ROLE_FLASH_REGISTRY_ERROR code=6 reserve=");
                    envelope::role_hex(code as u64);
                    puts(c"; owners_retained\n");
                    return;
                }
            }
        }
        let driver = crate::gpu::entry::DriverWindows {
            local: windows[0].as_ref().map(|w| w.range().address).unwrap_or(0),
            shared: windows[1].as_ref().map(|w| w.range().address).unwrap_or(0),
        };
        // Every class arena the plan used. A `Mapping` names one Object, so
        // a module binds only through the mapping of the class arena its bank
        // was read into. The program class keeps bank 0's own alias VA - the
        // layout the Image's modules were built for - and the others get a
        // fresh reservation.
        for arena_index in 0..3usize {
            if (*core::ptr::addr_of!(GRAPH_ARENA_PENDING))[arena_index].is_some() {
                let pending = (*core::ptr::addr_of_mut!(GRAPH_ARENA_PENDING))[arena_index]
                    .take()
                    .unwrap();
                match pending.finish(space) {
                    Ok(mapped) => {
                        (*core::ptr::addr_of_mut!(GRAPH_ARENA_MAPPING))[arena_index] = Some(mapped);
                    }
                    Err((crate::resources::Error::Busy, pending)) => {
                        (*core::ptr::addr_of_mut!(GRAPH_ARENA_PENDING))[arena_index] = Some(pending);
                        return;
                    }
                    Err((code, _)) => {
                        self.flash_registry_done = true;
                        self.flash_registry = Some(Err(9));
                        self.boot.fail(envelope::role_now_ns());
                        puts(c"ROLE_FLASH_REGISTRY_ERROR code=9 class=");
                        envelope::role_hex(arena_index as u64);
                        puts(c" mmu=");
                        envelope::role_hex(code as u64);
                        puts(c"; owners_retained\n");
                        return;
                    }
                }
            }
            if (*core::ptr::addr_of!(GRAPH_ARENA_MAPPING))[arena_index].is_some() {
                continue;
            }
            // The reservation must match the OBJECT's bytes exactly: `map`
            // refuses when the lease's range and the object disagree, and a
            // RAM object may hold more than was asked for. So the arena's own
            // extent comes from the buffer it owns, not from the plan's high
            // water mark.
            let Ok((object, planned)) = body.arena(arena_index) else {
                continue;
            };
            let Some(bytes) = body.arena_bytes(arena_index) else {
                continue;
            };
            if bytes == 0 || planned == 0 {
                continue;
            }
            let reservation = if arena_index == 0 {
                space.reserve_at(
                    crate::memory::Range {
                        address: first,
                        bytes,
                    },
                    4096,
                )
            } else {
                // A fresh VA for a class arena must not share a directory
                // with the restored Image's own layout: an inherited entry
                // at the same index is a different kind of leaf, which the
                // page-table writer refuses rather than overwrites. A
                // 4 GiB-aligned lease lands in the empty upper space, the
                // same way a native Image leases its driver windows.
                space.reserve(bytes, 1 << 32)
            };
            let reservation = match reservation {
                Ok(r) => r,
                Err(code) => {
                    self.flash_registry_done = true;
                    self.flash_registry = Some(Err(8));
                    self.boot.fail(envelope::role_now_ns());
                    puts(c"ROLE_FLASH_REGISTRY_ERROR code=8 reserve=");
                    envelope::role_hex(code as u64);
                    puts(c"; owners_retained\n");
                    return;
                }
            };
            match space.map(object, reservation) {
                Ok(pending) => {
                    (*core::ptr::addr_of_mut!(GRAPH_ARENA_PENDING))[arena_index] = Some(pending);
                    // The fence runs; a later pass finishes it and resumes.
                    return;
                }
                Err((code, refused)) => {
                    self.flash_registry_done = true;
                    self.flash_registry = Some(Err(10));
                    self.boot.fail(envelope::role_now_ns());
                    puts(c"ROLE_FLASH_REGISTRY_ERROR code=10 mmu=");
                    envelope::role_hex(code as u64);
                    puts(c" class=");
                    envelope::role_hex(arena_index as u64);
                    puts(c" object_bytes=");
                    envelope::role_hex(bytes);
                    puts(c" reserved=");
                    envelope::role_hex(refused.range().bytes);
                    puts(c" reserved_at=");
                    envelope::role_hex(refused.range().address);
                    puts(c" object=");
                    envelope::role_hex(object.slot as u64);
                    let(o_bytes,o_tier,o_address)=crate::platform::objects::with_memory(|m| {
                        m.get(object).map(|o| (o.bytes, o.location.tier as u64, o.location.address)).unwrap_or((0,0xffff_ffff,0))
                    });
                    puts(c" table_bytes=");
                    envelope::role_hex(o_bytes);
                    puts(c" tier=");
                    envelope::role_hex(o_tier);
                    puts(c" physical=");
                    envelope::role_hex(o_address);
                    let(used,free)=crate::platform::objects::with_memory(|m| m.occupancy());
                    puts(c" objects=");
                    envelope::role_hex(used as u64);
                    puts(c" slots_free=");
                    envelope::role_hex(free as u64);
                    puts(c" slots=");
                    envelope::role_hex(crate::platform::objects::OBJECTS as u64);
                    if let Ok(managed) = space.managed() {
                        puts(c" managed_at=");
                        envelope::role_hex(managed.address);
                        puts(c" managed_bytes=");
                        envelope::role_hex(managed.bytes);
                    }
                    puts(c" plans=");
                    envelope::role_hex(banks as u64);
                    puts(c"; owners_retained\n");
                    return;
                }
            }
        }
        // Each class arena's mapping, borrowed from the static so the
        // entries' borrow outlives this frame.
        let mut arena_maps: [Option<&'static crate::gpu::page_tables::Mapping>; 3] = [None; 3];
        for (index, slot) in arena_maps.iter_mut().enumerate() {
            *slot = (*core::ptr::addr_of!(GRAPH_ARENA_MAPPING))[index]
                .as_ref()
                .map(|m| m.mapping());
        }
        // Template RAM: the entry array plus one constant bank per entry.
        let input = body.input();
        let mut needed = 16usize * count.max(1) + 16;
        let mut images: [u64; 64] = [u64::MAX; 64];
        let mut images_len = 0usize;
        for binding in bindings {
            let module = crate::image::FileRange {
                offset: binding.offset,
                bytes: binding.bytes,
            };
            let (Ok(start), Ok(len)) = (
                usize::try_from(module.offset),
                usize::try_from(module.bytes),
            ) else {
                continue;
            };
            let Some(blob) = input.get(start..start.saturating_add(len)) else {
                continue;
            };
            if let Ok(cubin) = crate::gpu::Cubin::parse(blob) {
                if let Ok(name) = core::str::from_utf8(binding.symbol) {
                    if let Ok(req) = crate::gpu::entry::requirements(cubin, name) {
                        // Each module is *loaded* into this buffer (the
                        // bind relocates it there), so the buffer holds one
                        // page-aligned image per module plus one constant
                        // bank per entry.
                        if !images[..images_len].contains(&binding.offset) {
                            if let Ok(bytes) = cubin.image_bytes() {
                                needed += (bytes + 4095) & !4095;
                                if images_len < images.len() {
                                    images[images_len] = binding.offset;
                                    images_len += 1;
                                } else {
                                    // Beyond the array: still count the
                                    // bytes, and let the bind's own bounds
                                    // check decide.
                                    needed += (bytes + 4095) & !4095;
                                }
                            }
                        }
                        needed += (req.constant0_bytes as usize + 255) & !255;
                    }
                }
            }
        }
        // Allocated once: a retry pass must reuse the same buffer, or the
        // fence it parked would resume over a different object.
        if (*core::ptr::addr_of!(GRAPH_TEMPLATES)).is_none() {
            let bytes = ((needed + 4095) & !4095) as u64;
            match crate::platform::objects::RamBuffer::allocate(4, bytes, 4096) {
                Ok(ram) => *core::ptr::addr_of_mut!(GRAPH_TEMPLATES) = Some(ram),
                Err(_) => {
                    self.flash_registry_done = true;
                    self.flash_registry = Some(Err(11));
                    self.boot.fail(envelope::role_now_ns());
                    puts(c"ROLE_FLASH_REGISTRY_ERROR code=11; owners_retained\n");
                    return;
                }
            }
        }
        let ram = (*core::ptr::addr_of!(GRAPH_TEMPLATES)).as_ref().unwrap();
        let templates = core::slice::from_raw_parts_mut(ram.pointer(), ram.physical().bytes as usize);
        // Native maps its template buffer and names each constant bank by
        // that mapping's VA plus the bank's offset inside the buffer. A
        // constant bank the GPU cannot see through a mapping is a descriptor
        // pointing at nothing, so the same two steps happen here: reserve,
        // then finish the fence on a later pass.
        if (*core::ptr::addr_of!(GRAPH_TEMPLATE_PENDING)).is_some() {
            let pending = (*core::ptr::addr_of_mut!(GRAPH_TEMPLATE_PENDING)).take().unwrap();
            match pending.finish(space) {
                Ok(mapped) => {
                    *core::ptr::addr_of_mut!(GRAPH_TEMPLATE_MAPPING) = Some(mapped);
                }
                Err((crate::resources::Error::Busy, pending)) => {
                    *core::ptr::addr_of_mut!(GRAPH_TEMPLATE_PENDING) = Some(pending);
                    return;
                }
                Err((code, _)) => {
                    self.flash_registry_done = true;
                    self.flash_registry = Some(Err(13));
                    self.boot.fail(envelope::role_now_ns());
                    puts(c"ROLE_FLASH_REGISTRY_ERROR code=13 mmu=");
                    envelope::role_hex(code as u64);
                    puts(c"; owners_retained\n");
                    return;
                }
            }
        }
        if (*core::ptr::addr_of!(GRAPH_TEMPLATE_MAPPING)).is_none() {
            let bytes = ram.physical().bytes;
            let reservation = match space.reserve(bytes, 4096) {
                Ok(r) => r,
                Err(code) => {
                    self.flash_registry_done = true;
                    self.flash_registry = Some(Err(14));
                    self.boot.fail(envelope::role_now_ns());
                    puts(c"ROLE_FLASH_REGISTRY_ERROR code=14 reserve=");
                    envelope::role_hex(code as u64);
                    puts(c"; owners_retained\n");
                    return;
                }
            };
            match space.map(ram.object(), reservation) {
                Ok(pending) => {
                    *core::ptr::addr_of_mut!(GRAPH_TEMPLATE_PENDING) = Some(pending);
                    return;
                }
                Err((code, _)) => {
                    self.flash_registry_done = true;
                    self.flash_registry = Some(Err(15));
                    self.boot.fail(envelope::role_now_ns());
                    puts(c"ROLE_FLASH_REGISTRY_ERROR code=15 mmu=");
                    envelope::role_hex(code as u64);
                    puts(c"; owners_retained\n");
                    return;
                }
            }
        }
        let template_mapping: &'static crate::gpu::page_tables::Mapping =
            (*core::ptr::addr_of!(GRAPH_TEMPLATE_MAPPING))
                .as_ref()
                .unwrap()
                .mapping();
        let bound: &'static [crate::image::KernelBinding<'static>] =
            core::slice::from_raw_parts(bindings.as_ptr(), count);
        // The plan's own record of where a file range went, so a module's
        // ELF body is bound at the arena offset that actually holds it. The
        // closure borrows the body only for this call; `bind` stores the
        // offsets it resolved, never the borrow.
        let registry = match crate::image::activation::graph_body::GraphRegistry::bind(
            input,
            bound,
            &arena_maps,
            |offset, bytes| body.code_at(offset, bytes),
            template_mapping,
            &driver,
            templates,
        ) {
            Ok(r) => r,
            Err(code) => {
                self.flash_registry_done = true;
                self.flash_registry = Some(Err(code as u32));
                self.boot.fail(envelope::role_now_ns());
                puts(c"ROLE_FLASH_REGISTRY_ERROR code=");
                envelope::role_hex(code as u64);
                puts(c" site=12 entry_site=");
                envelope::role_hex(
                    crate::gpu::entry::ENTRY_SITE.load(core::sync::atomic::Ordering::Relaxed),
                );
                puts(c" entry_left=");
                envelope::role_hex(
                    crate::gpu::entry::ENTRY_LEFT.load(core::sync::atomic::Ordering::Relaxed),
                );
                puts(c" entry_right=");
                envelope::role_hex(
                    crate::gpu::entry::ENTRY_RIGHT.load(core::sync::atomic::Ordering::Relaxed),
                );
                puts(c" bind_site=");
                envelope::role_hex(
                    crate::image::activation::graph_body::BIND_SITE
                        .load(core::sync::atomic::Ordering::Relaxed),
                );
                puts(c" left=");
                envelope::role_hex(
                    crate::image::activation::graph_body::BIND_LEFT
                        .load(core::sync::atomic::Ordering::Relaxed),
                );
                puts(c" right=");
                envelope::role_hex(
                    crate::image::activation::graph_body::BIND_RIGHT
                        .load(core::sync::atomic::Ordering::Relaxed),
                );
                puts(c"; owners_retained\n");
                return;
            }
        };
        // Flash's own `validate_registry` requires one entry per prompt
        // kernel (269). This Image leaves `vprintf` undefined in 9 of its 24
        // modules and nothing in any part defines it, so those 9 cannot be
        // relocated and their 196 kernels stay unbound. Both numbers are
        // reported: the registry's own entries, and the model's verdict.
        let validated = model.validate_registry(registry.registry).is_ok();
        let layout = model.execution_layout(registry.registry).is_ok();
        puts(c"ROLE_FLASH_REGISTRY bound entries=");
        envelope::role_hex(registry.entries as u64);
        puts(c" banks=");
        envelope::role_hex(banks as u64);
        puts(c" validated=");
        envelope::role_hex(validated as u64);
        puts(c" layout=");
        envelope::role_hex(layout as u64);
        puts(c" templates_bytes=");
        envelope::role_hex(ram.physical().bytes);
        puts(c" bank_first=");
        envelope::role_hex(first);
        puts(c" bank_last=");
        envelope::role_hex(last);
        puts(c" arena_bytes=");
        envelope::role_hex(program.1);
        puts(c"; activation_pending\n");
        self.flash_registry_done = true;
        self.flash_registry = Some(Ok(registry));
    }

    /// A graph Image's own banks, through the same reader and Step.
    unsafe fn flash_body(&mut self) {
        if self.flash_body_done {
            return;
        }
        match self.flash_body.as_mut() {
            Some(Ok(body)) => match body.poll(envelope::role_now_ns()) {
                Ok(true) => {
                    self.flash_body_done = true;
                    puts(c"ROLE_FLASH_BODY disk_steps_complete loads=");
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
                }
                Ok(false) => {}
                Err(code) => {
                    self.flash_body_done = true;
                    self.boot.fail(envelope::role_now_ns());
                    puts(c"ROLE_FLASH_BODY_ERROR code=");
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
            Some(Err((code, body))) => {
                self.flash_body_done = true;
                self.boot.fail(envelope::role_now_ns());
                puts(c"ROLE_FLASH_BODY_ERROR prepare_code=");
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
            None => {}
        }
    }

    /// Adopt the body's wire and report what it holds.
    unsafe fn native_body(&mut self) {
        if !self.native_body_done {
            match self.native_body.as_mut() {
                Some(Ok(body)) => match body.poll(envelope::role_now_ns()) {
                    Ok(true) => {
                        self.native_body_done = true;
                        puts(c"ROLE_NATIVE_BODY disk_steps_complete; original_modules_parsed weights_bytes=");
                        envelope::role_hex(
                            body.source(crate::image::NativePart::Weights).bytes,
                        );
                        puts(c" rotary_bytes=");
                        envelope::role_hex(
                            body.source(crate::image::NativePart::Rotary).bytes,
                        );
                        puts(c" programs_bytes=");
                        envelope::role_hex(
                            body.source(crate::image::NativePart::Programs).bytes,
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
                        self.native_body_done = true;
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
                    self.native_body_done = true;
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
    unsafe fn native_upload_start(&mut self) {
        if !self.native_upload_started {
            if let (Some(Ok(body)), Some(Ok(space)), Some(Ok(channels))) = (
                self.native_body.as_ref(),
                self.gpu_space.as_mut(),
                self.native_channels.as_mut(),
            ) {
                self.native_upload_started = true;
                match channels.take_compute() {
                    Ok(channel) => {
                        self.native_upload =
                            Some(crate::image::activation::upload::Upload::new(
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
                (self.native_upload.as_mut(), self.native_body.as_ref(), self.gpu_space.as_mut())
            {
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
        if self.native_body_done && self.native_upload_done && !self.native_code_started {
            if let (Some(Ok(body)), Some(Ok(tensors)), Some(Ok(space))) = (
                self.native_body.as_ref(),
                self.native_upload.as_mut(),
                self.gpu_space.as_mut(),
            ) {
                self.native_code_started = true;
                self.native_code = Some(crate::image::activation::code::Code::new(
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
                    Some(crate::image::activation::resources::Resources::new(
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
                    self.native_acceptance = Some(crate::image::activation::acceptance::Acceptance::new(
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
                            puts(c"ROLE_NATIVE_ROUNDS work_data_ready instance=");
                            envelope::role_hex(a.instance());
                            puts(c" image=");envelope::role_hex(a.image_key());
                            puts(c" workspace_bytes=");
                            envelope::role_hex(a.workspace_bytes());
                            puts(c" compute_units=");
                            envelope::role_hex(a.compute_units() as u64);
                            puts(c"; model_execution_pending\n");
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
                    Err((e, _retained)) => {
                        self.native_acceptance_done = true;
                        self.boot.fail(envelope::role_now_ns());
                        puts(c"ROLE_NATIVE_ACCEPTANCE prepare_error code=");
                        envelope::role_hex(*e as u64);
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

#[cfg(test)]
mod progress_tests {
    use super::{moved, positions, STAGES};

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
