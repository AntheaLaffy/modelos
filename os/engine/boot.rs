// SPDX-License-Identifier: MIT
//! Disk, System payload and GPU firmware startup for the one owner pass.
//! Image activation owns all model stages, runtime creation and park/wake.
use crate::{image, platform::envelope};

const STAGES: [unsafe fn(&mut Owner); 3] = [Owner::disk, Owner::payloads, Owner::gpu_restore];

use crate::log::puts;

/// Progress includes serving work after startup has settled.
pub fn moved(serving: bool, before: u32, after: u32) -> bool {
    serving || after != before
}

fn positions(flags: &[bool]) -> u32 {
    flags
        .iter()
        .enumerate()
        .fold(0u32, |bits, (bit, moved)| bits | (u32::from(*moved) << bit))
}

pub struct Owner {
    system_ptr: *mut crate::platform::system::System<crate::disk::nvme_device::Disk>,
    disk_startup:
        Option<core::result::Result<crate::disk::nvme_device::Startup, crate::disk::Refusal>>,
    disk_done: bool,
    initialization: Option<
        core::result::Result<
            crate::platform::system::Initialize<'static, crate::disk::nvme_device::Disk>,
            (
                crate::engine::objects::Error,
                crate::platform::system::Initialize<'static, crate::disk::nvme_device::Disk>,
            ),
        >,
    >,
    payloads_done: bool,
    restore: Option<
        core::result::Result<
            crate::gpu::device::Restore<'static, crate::disk::nvme_device::Disk>,
            (
                crate::engine::objects::Error,
                crate::gpu::device::Restore<'static, crate::disk::nvme_device::Disk>,
            ),
        >,
    >,
    restore_done: bool,
    schedule_table: crate::engine::policy::schedule::Table,
    images: crate::engine::image_activation::owner::Owner,
    prefix: super::image_activation::PrefixCache,
}

impl Owner {
    /// One startup adapter around the Image's same activation owner.
    pub unsafe fn new(
        system_ptr: *mut crate::platform::system::System<crate::disk::nvme_device::Disk>,
        models: &'static dyn crate::model::activation::Factory,
    ) -> Self {
        let images = crate::engine::image_activation::owner::Owner::new(system_ptr, models);
        Self {
            system_ptr,
            disk_startup: Some(crate::disk::nvme_device::Disk::begin(
                envelope::role_now_ns(),
            )),
            disk_done: false,
            initialization: None,
            payloads_done: false,
            restore: None,
            restore_done: false,
            schedule_table: crate::engine::policy::schedule::Table::configured(),
            images,
            prefix: super::image_activation::PrefixCache::new(),
        }
    }
    /// Every stage each pass, in dependency order. A stage with nothing to
    /// do returns at once, and one whose input the stage before it just
    /// finished starts in the same pass. One stage a pass made each
    /// mapping action of an activation wait a whole rotation of 14 passes:
    /// 0.6B's Code spent 343.7 ms mapping 32 slots and its Resources
    /// 209 ms, against 38 ms for its 1.2 GB upload
    /// (`bench-activation-modelos-qwen-head-r1`).
    pub unsafe fn poll(&mut self) -> bool {
        #[cfg(all(feature = "kernel", target_os = "none", not(test)))]
        let mut timing = [0u64; 16];
        #[cfg(all(feature = "kernel", target_os = "none", not(test)))]
        let mut mark = envelope::role_now_ns();
        let before = self.progress();
        let requested = super::image_activation::service_creation(&mut self.images);
        #[cfg(all(feature = "kernel", target_os = "none", not(test)))]
        {
            let now = envelope::role_now_ns();
            timing[0] = now.saturating_sub(mark);
            mark = now;
        }
        for stage in STAGES {
            stage(self);
        }
        #[cfg(all(feature = "kernel", target_os = "none", not(test)))]
        {
            let now = envelope::role_now_ns();
            timing[1] = now.saturating_sub(mark);
            mark = now;
        }
        let settled = match self.restore.as_ref() {
            Some(Ok(owner)) => owner.ready(),
            Some(Err((_, owner))) => owner.gpu_absent(),
            None => false,
        };
        for index in 0..crate::engine::image_activation::owner::Owner::STAGE_COUNT {
            self.images.poll_stage(index, settled);
            #[cfg(all(feature = "kernel", target_os = "none", not(test)))]
            {
                let now = envelope::role_now_ns();
                timing[index + 2] = now.saturating_sub(mark);
                mark = now;
            }
        }
        let publication = super::image_activation::consume(&mut self.images);
        #[cfg(all(feature = "kernel", target_os = "none", not(test)))]
        {
            let now = envelope::role_now_ns();
            timing[13] = now.saturating_sub(mark);
            mark = now;
        }
        self.prefix.poll(self.images.prefix_medium());
        #[cfg(all(feature = "kernel", target_os = "none", not(test)))]
        {
            let now = envelope::role_now_ns();
            timing[14] = now.saturating_sub(mark);
            mark = now;
        }
        let placed = self.images.finish_pass();
        #[cfg(all(feature = "kernel", target_os = "none", not(test)))]
        {
            let now = envelope::role_now_ns();
            timing[15] = now.saturating_sub(mark);
            note_activation_timing(now, timing);
        }
        moved(placed || requested || publication, before, self.progress())
    }
    /// Schedule observed from this same completed bootstrap's live replies.
    pub fn runlists(&self) -> Option<crate::gpu::runlist::Runlists> {
        self.restore
            .as_ref()?
            .as_ref()
            .ok()?
            .booted()
            .map(|booted| booted.runlists())
    }
    /// Changes new loans only; accepted work retains its original queue.
    pub fn set_copy_table(&mut self, table: crate::gpu::copy::Table) {
        self.images.set_copy_table(table);
    }
    /// Policy is consumed at bootstrap/new bindings; accepted owners keep their queues.
    pub fn set_schedule_table(&mut self, table: crate::engine::policy::schedule::Table) {
        self.schedule_table = table;
        self.images.set_schedule_table(table);
    }
    /// ModelOS's own runlist schedule (`owner_loop::schedule_plan`), posted
    /// on the restored GPU's GSP queue once its initial schedule is ready
    /// (`Restore::replace_schedule`). Without a GPU nothing is posted; a
    /// refused control stays in the posting and `runlists` keeps the levels
    /// the device acknowledged.
    pub fn post_schedule(&mut self, lists: &crate::gpu::runlist::Runlists) {
        if let Some(Ok(gpu)) = self.restore.as_mut() {
            if gpu.ready() {
                let _ = gpu.replace_schedule(lists);
            }
        }
    }
    fn progress(&self) -> u32 {
        positions(&[self.disk_done, self.payloads_done, self.restore_done])
            | (self.images.progress() << STAGES.len())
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
                    self.images.startup().fail(envelope::role_now_ns());
                    puts(c"ROLE_DISK_ERROR code=");
                    envelope::role_hex(code.code());
                    puts(c"\n");
                }
                Ok(Some(disk)) => {
                    self.disk_done = true;
                    let _ = self.images.startup().enter(
                        crate::platform::boot::Stage::ImageMetadata,
                        envelope::role_now_ns(),
                    );
                    puts(c"ROLE_STARTUP phase=image_metadata\n");
                    let block_bytes = disk.block_bytes();
                    match crate::platform::system::System::open(disk, block_bytes) {
                        Ok(opened) => {
                            let catalogue = opened.catalogue().expect("admitted system catalogue");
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
                                    self.images.startup().fail(envelope::role_now_ns());
                                    puts(c"ROLE_BOOT_PAYLOADS handoff_error=");
                                    envelope::role_hex(code as u64);
                                    puts(c"\n");
                                }
                            }
                        }
                        Err((code, failed)) => {
                            self.system_ptr.write(failed);
                            self.payloads_done = true;
                            self.images.startup().fail(envelope::role_now_ns());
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
                        let initialized = self
                            .initialization
                            .take()
                            .unwrap()
                            .ok()
                            .unwrap()
                            .finish()
                            .ok()
                            .unwrap();
                        let _ = self.images.startup().enter(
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
                        let tokenizer = initialized.tokenizer().ok();
                        self.restore = Some(crate::gpu::device::Restore::new(initialized));
                        self.images.start_catalogue(tokenizer, free_step);
                    }
                    Ok(false) => {}
                    Err(code) => {
                        self.payloads_done = true;
                        self.images.startup().fail(envelope::role_now_ns());
                        puts(c"ROLE_BOOT_PAYLOADS_ERROR code=");
                        envelope::role_hex(code as u64);
                        puts(c"\n");
                    }
                }
            } else if self.initialization.is_some() {
                self.payloads_done = true;
                self.images.startup().fail(envelope::role_now_ns());
                puts(c"ROLE_BOOT_PAYLOADS prepare_error; owners_retained\n");
            }
        }
    }

    /// Restore the GPU from the Image, or record that it is absent.
    unsafe fn gpu_restore(&mut self) {
        if !self.restore_done {
            match self.restore.as_mut() {
                Some(Ok(gpu)) => match gpu.poll_with_preemption(self.schedule_table.preemption) {
                    Ok(true) => {
                        self.restore_done = true;
                        puts(c"ROLE_GPU_BOOTSTRAP fenced_complete; model_activation_pending\n");
                        let _ = self.images.startup().enter(
                            crate::platform::boot::Stage::NativeAcceptance,
                            envelope::role_now_ns(),
                        );
                        self.images.attach_gpu(gpu);
                    }
                    Ok(false) => {}
                    Err(code) => {
                        self.restore_done = true;
                        self.images.startup().fail(envelope::role_now_ns());
                        puts(c"ROLE_GPU_BOOTSTRAP_ERROR code=");
                        envelope::role_hex(code as u64);
                        if let Some(refusal) = gpu.execution_refusal() {
                            for (name, value) in [
                                (c" gpu_code=", refusal.error as u64),
                                (c" tape_offset=", refusal.offset as u64),
                                (c" part=", refusal.part as u64),
                                (c" op=", refusal.kind as u64),
                                (c" address=", refusal.address),
                                (c" value=", refusal.value),
                                (c" expected_bytes=", refusal.payload_bytes as u64),
                            ] {
                                puts(name);
                                envelope::role_hex(value);
                            }
                            if let Some(reply) = refusal.reply {
                                puts(c" reply_kind=");
                                envelope::role_hex(reply.kind as u64);
                                puts(c" reply_bytes=");
                                envelope::role_hex(reply.bytes as u64);
                                if let Some((at, expected, actual)) = reply.difference {
                                    puts(c" first_byte=");
                                    envelope::role_hex(at as u64);
                                    puts(c" expected=");
                                    envelope::role_hex(expected as u64);
                                    puts(c" actual=");
                                    envelope::role_hex(actual as u64);
                                }
                            }
                        }
                        puts(c"\n");
                    }
                },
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
                    self.images.startup().fail(envelope::role_now_ns());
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
        let mut flags = [false; 14];
        flags[0] = true;
        assert_eq!(positions(&flags), 1, "the disk stage's own bit");
        flags[13] = true;
        assert_eq!(positions(&flags), 1 | (1 << 13), "and acceptance's");
        assert_ne!(positions(&flags), 1);
        // One bit per stage and one stage per bit: a stage added to the
        // list without a flag (or the reverse) would make the driver's
        // "nothing moved" answer lie.
        assert_eq!(
            STAGES.len() + crate::engine::image_activation::owner::Owner::STAGE_COUNT,
            flags.len()
        );
    }

    #[test]
    fn a_pass_that_only_served_is_not_idle() {
        // `progress` covers the boot. Once every stage is finished the
        // serving pass is the only thing that can move, so a served
        // connection must not read as "nothing happened": the driver
        // would stop polling and no boot stage would ever advance again.
        let settled = positions(&[true; 15]);
        assert!(moved(true, settled, settled), "serving is movement");
        assert!(!moved(false, settled, settled), "nothing at all is not");
    }
}

/// Serialized owner observations. Phases: creation0, bootstrap1, the eleven
/// Image stages2..12 (Resources start9), publication13, prefix14, finish15.
/// Report the two largest aggregate components of slow passes once a second.
#[cfg(all(feature = "kernel", target_os = "none", not(test)))]
fn note_activation_timing(end: u64, parts: [u64; 16]) {
    use core::sync::atomic::{AtomicU64, Ordering::Relaxed};
    static LAST: AtomicU64 = AtomicU64::new(0);
    static CALLS: AtomicU64 = AtomicU64::new(0);
    static TOTALS: [AtomicU64; 16] = [const { AtomicU64::new(0) }; 16];
    if parts.iter().copied().fold(0u64, u64::saturating_add) < 1_000_000 {
        return;
    }
    CALLS.fetch_add(1, Relaxed);
    for (sum, value) in TOTALS.iter().zip(parts) {
        sum.fetch_add(value, Relaxed);
    }
    let last = LAST.load(Relaxed);
    if last != 0 && end.saturating_sub(last) < 1_000_000_000 {
        return;
    }
    LAST.store(end, Relaxed);
    let values: [u64; 16] = core::array::from_fn(|i| TOTALS[i].swap(0, Relaxed));
    let first = values
        .iter()
        .enumerate()
        .max_by_key(|(_, value)| *value)
        .unwrap();
    let second = values
        .iter()
        .enumerate()
        .filter(|(i, _)| *i != first.0)
        .max_by_key(|(_, value)| *value)
        .unwrap();
    crate::log::note(
        b"ROLE_ACTIVATION_OWNER_TIMING calls=",
        &[
            (b"", CALLS.swap(0, Relaxed)),
            (
                b" total_ns=",
                values.iter().copied().fold(0u64, u64::saturating_add),
            ),
            (b" max_phase=", first.0 as u64),
            (b" max_ns=", *first.1),
            (b" next_phase=", second.0 as u64),
            (b" next_ns=", *second.1),
        ],
    );
}
