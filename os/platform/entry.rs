// SPDX-License-Identifier: MIT
//! The two symbols the entry assembly calls: `start_kernel` and `role_fault`.
//!
//! `head.S` sets the boot stack and jumps here with the physical address of
//! the zero page in `%rdi`; an exception lands in `role_fault_stubs`, which
//! pushes the frame and calls `role_fault` with `%rsp`. Both are `noreturn`:
//! this profile has no task, no initcall and no scheduler to return to, so the
//! boot ends inside `role_service`, the owner loop.
//!
//! Everything this module writes is a sequence of calls into the kernel
//! envelope (`role_core_init`, `role_start_aps`, `role_puts`, `role_hex`).
//! The envelope, machine resource owners and order are Rust's.

/// The zero page, at the offsets Linux fixes for it. Only the E820 map and the
/// ACPI pointer are read here.
pub mod zero_page {
    /// Entries in the E820 map, `u8`.
    pub const E820_ENTRIES: usize = 0x1e8;
    /// The E820 table: `[u64 addr, u64 size, u32 type; 20]`.
    pub const E820_TABLE: usize = 0x2d0;
    /// One E820 entry is 20 bytes: two `u64` then the `u32` type.
    pub const E820_STRIDE: usize = 20;
    /// The most entries the map can hold.
    pub const E820_MAX: usize = 128;
    /// Address of the ACPI RSDP, when the loader supplied one.
    pub const RSDP: usize = 0x70;
    /// The direct map: physical addresses above this are already virtual.
    pub const DIRECT: u64 = 0xffff_8880_0000_0000;
}

/// A RAM range from the E820 map, as bytes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Range {
    pub start: u64,
    pub bytes: u64,
}

/// Sum the type-1 (usable) entries of an E820 map. The boot prints this
/// figure, so it is kept separate from the map's own storage and testable
/// without a machine.
pub fn usable_bytes(map: &[Range]) -> u64 {
    map.iter()
        .fold(0u64, |total, range| total.saturating_add(range.bytes))
}

/// Read the E820 map from a zero page at `zero_page`, which must already be
/// mapped at its virtual address. Only type-1 entries are returned; the
/// caller decides what to reserve out of them.
///
/// # Safety
/// `zero_page` must point at a readable `boot_params` of at least 0xd00 bytes
/// and `out` must have room for `E820_MAX` ranges.
pub unsafe fn read_e820(zero_page: *const u8, out: &mut [Range; zero_page::E820_MAX]) -> usize {
    let entries = core::ptr::read_volatile(zero_page.add(zero_page::E820_ENTRIES)) as usize;
    let entries = entries.min(zero_page::E820_MAX);
    let mut kept = 0usize;
    for index in 0..entries {
        let entry = zero_page.add(zero_page::E820_TABLE + index * zero_page::E820_STRIDE);
        let start = core::ptr::read_unaligned(entry as *const u64);
        let bytes = core::ptr::read_unaligned(entry.add(8) as *const u64);
        let kind = core::ptr::read_unaligned(entry.add(16) as *const u32);
        if kind == 1 && bytes != 0 {
            out[kept] = Range { start, bytes };
            kept += 1;
        }
    }
    kept
}

/// The two symbols the boot path enters: the kernel entry the boot protocol
/// jumps to, and the fault handler every exception vector points at. Named
/// rather than globbed, so a helper added inside the module is not silently
/// part of the platform's surface.
#[cfg(feature = "kernel")]
pub use kernel_entry::{role_fault, start_kernel};

#[cfg(feature = "kernel")]
mod kernel_entry {
    use super::{read_e820, usable_bytes, zero_page, Range};

    use crate::platform::{envelope, processor};

    // The whole envelope is Rust: `platform::envelope` has the serial line,
    // the clock, the zero page and the RAM pool; `platform::processor` has the
    // GDT, IDT, APIC and the AP startup sequence. The C that owned them is out
    // of the tree (quotes 292/293) and is never restored.

    /// The first frame `role_fault_stubs` pushes: `vector/error`, then `rip`,
    /// then `cr2` is read from the register rather than the frame.
    const FRAME_VECTOR: usize = 0;
    const FRAME_RIP: usize = 2;

    fn puts(text: &core::ffi::CStr) {
        // Safety: `text` is a static, terminated string; the envelope reads it.
        unsafe { envelope::write_str(text.as_ptr().cast()) }
    }

    /// The owner loop's entry. `physical_boot_params` arrives in `%rdi` from
    /// `head.S`; the direct map makes it readable at `DIRECT + physical`.
    ///
    /// # Safety
    /// Called once, on the booting core, before any other Rust code runs.
    #[no_mangle]
    pub unsafe extern "C" fn start_kernel(physical_boot_params: u64) -> ! {
        core::arch::asm!("cli", options(nomem, nostack, preserves_flags));
        let zero_page = (zero_page::DIRECT + physical_boot_params) as *const u8;
        // The zero page's C layout lives with the envelope, which also reads it
        // later (`role_rsdp_address`, `role_memory_init`), so one copy is kept
        // there and this side only sums what is in it.
        envelope::role_boot_params_store(zero_page as *mut core::ffi::c_void);
        // Core 0 first: it installs the GDT, IDT and its own stack, so every
        // later call is safe to make.
        processor::role_core_init(0);
        puts(c"ROLE_BOOT rust entry; boot envelope; no rest_init\n");

        let mut map = [Range { start: 0, bytes: 0 }; zero_page::E820_MAX];
        let kept = read_e820(zero_page, &mut map);
        let ram = usable_bytes(&map[..kept]);
        puts(c"ROLE_RAM bytes=");
        envelope::role_hex(ram);
        puts(c"\n");

        // What the loader actually handed over, before anything walks to it.
        // A zero RSDP with a zero system table is a boot that published no
        // ACPI anywhere; a zero RSDP with a signature is a UEFI handoff whose
        // root is in the configuration table.
        let loader = crate::platform::acpi::loader();
        puts(c"ROLE_ACPI rsdp=");
        envelope::role_hex(loader.rsdp);
        puts(c" sig=");
        envelope::role_hex(loader.signature as u64);
        puts(c" systab=");
        envelope::role_hex(loader.system_table);
        puts(c" entries=");
        envelope::role_hex(loader.entries);
        puts(c" config=");
        envelope::role_hex(loader.config);
        puts(c"\n");
        processor::role_start_aps();
        puts(c"ROLE_READY cores started\n");
        owner_loop()
    }

    /// The owner loop `head.S` boots into. It replaces the C `role_service`.
    ///
    /// The envelope C that used to own this function is gone from the kernel
    /// tree (`gpu-service.c` includes a `gpu/service.c` that does not exist),
    /// so the loop starts from what Rust can do alone: bring memory up, then
    /// run the owner's pass until it has nothing left to poll. Each stage is
    /// reported through `platform::boot`, under the names the C log used.
    unsafe fn owner_loop() -> ! {
        envelope::role_memory_init();
        // The catalogue/Scope must not move after `parts` borrows it, so the
        // System lives in this frame and `Owner` only ever names it. The
        // driver never writes it again after the handoff.
        let mut system = core::pin::pin!(core::mem::MaybeUninit::<
            crate::platform::system::System<crate::platform::disk::Disk>,
        >::uninit());
        let mut owner = Owner::new(system.as_mut().get_unchecked_mut().as_mut_ptr());
        loop {
            // Safety: one owner core, one boot; every stage in `poll` has the
            // same single-core contract the C boot had.
            if unsafe { owner.poll() } {
                continue;
            }
            core::hint::spin_loop();
        }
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
    const STAGES: [unsafe fn(&mut Owner); 13] = [
        Owner::disk,
        Owner::payloads,
        Owner::gpu_restore,
        Owner::native_image,
        Owner::native_body,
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
    /// pass carried a connection. The driver spins on the answer.
    fn moved(serving: bool, before: u32, after: u32) -> bool {
        serving || after != before
    }

    /// Every stage's position, as one number: one bit per flag, in stage
    /// order. A pass that leaves it unchanged moved nothing, so the driver
    /// spins instead of re-polling devices that are idle.
    fn positions(flags: [bool; 13]) -> u32 {
        flags
            .iter()
            .enumerate()
            .fold(0u32, |bits, (bit, moved)| bits | (u32::from(*moved) << bit))
    }

    struct Owner {
        boot: crate::platform::boot::Boot,
        /// Whether the last serving pass moved a connection. `progress`
        /// covers the boot; serving is the one thing that moves after it.
        serving: bool,
        disk_startup: Option<core::result::Result<crate::platform::disk::Startup, i32>>,
        disk_done: bool,
        /// The catalogue/Scope must not move after `parts` borrows it, so the
        /// system lives in the driver's pinned stack and this names it.
        system_ptr: *mut crate::platform::system::System<crate::platform::disk::Disk>,
        initialization: Option<core::result::Result<
            crate::platform::system::Initialize<'static, crate::platform::disk::Disk>,
            (crate::engine::objects::Error, crate::platform::system::Initialize<'static, crate::platform::disk::Disk>),
        >>,
        payloads_done: bool,
        restore: Option<core::result::Result<
            crate::platform::gpu::Restore<'static, crate::platform::disk::Disk>,
            (crate::engine::objects::Error, crate::platform::gpu::Restore<'static, crate::platform::disk::Disk>),
        >>,
        restore_done: bool,
        gpu_space: Option<core::result::Result<
            crate::platform::gpu::space::Space<'static>,
            (crate::resources::Error, Option<crate::platform::gpu::space::Space<'static>>),
        >>,
        native_channels: Option<core::result::Result<
            crate::platform::gpu::channels::Channels<'static>,
            (crate::gpu::Error, Option<crate::platform::gpu::channels::Channels<'static>>),
        >>,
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
        native_upload: Option<core::result::Result<
            crate::image::activation::upload::Upload<'static>,
            (crate::engine::objects::Error, Option<crate::image::activation::upload::Upload<'static>>, Option<crate::platform::gpu::channels::Taken<'static>>),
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
        /// The serving stage's buffers, made once. Every pass after the first
        /// reuses them; the owner has no allocator.
        stage: Option<crate::server::stage::Live>,
    }

    impl Owner {
        /// The one boot: the disk, then each native stage in order.
        unsafe fn new(system_ptr: *mut crate::platform::system::System<crate::platform::disk::Disk>) -> Self {
            Self {
                boot: crate::platform::boot::Boot::new(envelope::role_now_ns()),
                serving: false,
                disk_startup: Some(crate::platform::disk::Disk::begin(envelope::role_now_ns())),
                disk_done: false,
                system_ptr,
                initialization: None,
                payloads_done: false,
                restore: None,
                restore_done: false,
                gpu_space: None,
                native_channels: None,
                native_image: None,
                native_image_done: false,
                native_tokenizer: None,
                native_body: None,
                native_body_done: false,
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
                stage: None,
            }
        }

        /// One pass: every boot stage in order, then one serving turn.
        ///
        /// The order is the C boot log's, and each stage is its own method
        /// because each owns one owner for its whole life: the disk it opened,
        /// the System over that disk, the Image on it. A stage that has
        /// finished is not polled again; a stage that failed never advances,
        /// and serving continues regardless.
        unsafe fn poll(&mut self) -> bool {
            let before = self.progress();
            for stage in STAGES {
                // Safety: `poll` is the one core, and each stage has the
                // single-core contract the C boot had.
                unsafe { stage(self) };
            }
            self.serving = false;
            self.serve();
            moved(self.serving, before, self.progress())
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
                self.native_upload_started,
                self.native_upload_done,
                self.native_code_started,
                self.native_code_done,
                self.native_resources_started,
                self.native_resources_done,
                self.native_acceptance_started,
                self.native_acceptance_done,
            ])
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
                            self.restore = Some(crate::platform::gpu::Restore::new(initialized));
                            match (&*self.system_ptr).catalogue().and_then(|c| c.model(0)) {
                                Ok(source) => {
                                    self.native_image =
                                        Some(crate::image::activation::Activation::open(
                                            source,
                                            free_step.checked_add(1).unwrap_or(0),
                                            envelope::role_now_ns(),
                                        ));
                                }
                                Err(code) => {
                                    self.native_image_done = true;
                                    puts(c"ROLE_NATIVE_IMAGE source_error code=");
                                    envelope::role_hex(code as u64);
                                    puts(c"; owners_retained\n");
                                }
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
                                self.gpu_space = Some(crate::platform::gpu::space::Space::new(gpu));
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
                                            if self.native_image.is_none() {
                                                let selected = (&*self.system_ptr)
                                                    .catalogue()
                                                    .and_then(|c| c.model(0));
                                                match (selected, gpu.next_activation_step_id()) {
                                                    (Ok(source), Ok(id)) => {
                                                        self.native_image = Some(
                                                            crate::image::activation::Activation::open(
                                                                source,
                                                                id,
                                                                envelope::role_now_ns(),
                                                            ),
                                                        )
                                                    }
                                                    _ => {
                                                        self.native_image_done = true;
                                                        self.boot.fail(envelope::role_now_ns());
                                                        puts(c"ROLE_NATIVE_IMAGE source_error; owners_retained\n");
                                                    }
                                                }
                                            }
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

        /// Read the selected Native Image and bind its tokenizer.
        unsafe fn native_image(&mut self) {
            if !self.native_image_done {
                match self.native_image.as_mut() {
                    Some(Ok(image)) => match image.poll(envelope::role_now_ns()) {
                        Ok(true) => {
                            self.native_image_done = true;
                            let directory = image.directory().unwrap();
                            puts(c"ROLE_NATIVE_IMAGE admitted key=");
                            envelope::role_hex(directory.metadata().key);
                            puts(c" directory_bytes=");
                            envelope::role_hex(image.header().unwrap().directory().bytes);
                            puts(c"; activation_pending\n");
                            match self.native_tokenizer.ok_or(crate::Error::State)
                                .and_then(|text| image.take_parts(text)) {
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

        /// Adopt the body's wire and report what it holds.
        unsafe fn native_body(&mut self) {
            if !self.native_body_done {
                match self.native_body.as_mut() {
                    Some(Ok(body)) => match body.poll(envelope::role_now_ns()) {
                        Ok(true) => {
                            self.native_body_done = true;
                            puts(c"ROLE_NATIVE_BODY disk_steps_complete; original_modules_parsed weights_bytes=");
                            envelope::role_hex(
                                body.part(crate::image::NativePart::Weights)
                                    .unwrap()
                                    .source
                                    .bytes,
                            );
                            puts(c" rotary_bytes=");
                            envelope::role_hex(
                                body.part(crate::image::NativePart::Rotary)
                                    .unwrap()
                                    .source
                                    .bytes,
                            );
                            puts(c" programs_bytes=");
                            envelope::role_hex(
                                body.part(crate::image::NativePart::Programs)
                                    .unwrap()
                                    .source
                                    .bytes,
                            );
                            puts(c"; gpu_upload_pending\n");
                        }
                        Ok(false) => {}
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
            if self.native_body_done && !self.native_upload_started {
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
                if let (Some(upload), Some(Ok(space))) =
                    (self.native_upload.as_mut(), self.gpu_space.as_mut())
                {
                    match upload {
                        Ok(upload) => match upload.poll(space, envelope::role_now_ns()) {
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
            if self.native_upload_done && !self.native_code_started {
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
            if !self.native_acceptance_done {
                if let (Some(acceptance), Some(Ok(resources)), Some(Ok(space))) =
                    (self.native_acceptance.as_mut(), self.native_resources.as_mut(), self.gpu_space.as_mut()) {
                    match acceptance {
                        Ok(a) => match a.poll(resources, space, envelope::role_now_ns()) {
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
                                puts(c" workspace_bytes=");
                                envelope::role_hex(a.workspace_bytes());
                                puts(c" scheduling_budget=0000000000000001; model_execution_pending\n");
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
        }

        /// Serve one control-plane pass.
        ///
        /// The GPU owners stay pinned across the pass: the server's frames
        /// name them, and a release here would unpin an object a served
        /// request is still reading.
        unsafe fn serve(&mut self) {
            let _retained_gpu_space = &self.gpu_space;
            let _retained_native_channels = &self.native_channels;
            let stage = match self.stage.as_mut() {
                Some(stage) => stage,
                None => self.stage.insert(crate::server::stage::Live::new()),
            };
            // The driver spins on `progress`; a pass that only served still
            // has to say so, or a request waiting on the control plane would
            // wait for a spin instead of the next pass.
            if crate::server::stage::pass_once(stage, envelope::role_now_ns()) {
                self.serving = true;
            }
        }
    }

    /// The fault path. A hold on a static keeps two cores from interleaving
    /// the print when both fault at once; the halt is the same either way.
    ///
    /// # Safety
    /// Called from `head.S` with `%rsp` pointing at the pushed frame.
    #[no_mangle]
    pub unsafe extern "C" fn role_fault(frame: *const u64) -> ! {
        static HOLD: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(false);
        while HOLD
            .compare_exchange(
                false,
                true,
                core::sync::atomic::Ordering::Acquire,
                core::sync::atomic::Ordering::Relaxed,
            )
            .is_err()
        {
            core::hint::spin_loop();
        }
        let vector = core::ptr::read_volatile(frame.add(FRAME_VECTOR));
        let rip = core::ptr::read_volatile(frame.add(FRAME_RIP));
        let cr2: u64;
        core::arch::asm!("mov {}, cr2", out(reg) cr2, options(nomem, nostack, preserves_flags));
        puts(c"ROLE_EXCEPTION vector/error/rip/cr2=");
        envelope::role_hex(vector);
        envelope::role_hex(rip);
        envelope::role_hex(cr2);
        puts(c" halted\n");
        HOLD.store(false, core::sync::atomic::Ordering::Release);
        loop {
            core::arch::asm!("cli", "hlt", options(nomem, nostack, preserves_flags));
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
            assert_eq!(positions([false; 13]), 0);
            let mut flags = [false; 13];
            flags[0] = true;
            assert_eq!(positions(flags), 1, "the disk stage's own bit");
            flags[12] = true;
            assert_eq!(positions(flags), 1 | (1 << 12), "and acceptance's");
            assert_ne!(positions(flags), 1);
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
            let settled = positions([true; 13]);
            assert!(moved(true, settled, settled), "serving is movement");
            assert!(!moved(false, settled, settled), "nothing at all is not");
        }
    }
}



#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn usable_bytes_sums_only_what_it_is_given() {
        let map = [
            Range {
                start: 0x100000,
                bytes: 0x1000,
            },
            Range {
                start: 0x200000,
                bytes: 0x2000,
            },
        ];
        assert_eq!(usable_bytes(&map), 0x3000);
        assert_eq!(usable_bytes(&[]), 0);
    }

    #[test]
    fn usable_bytes_saturates_rather_than_wraps() {
        let map = [
            Range {
                start: 0,
                bytes: u64::MAX,
            },
            Range {
                start: 0,
                bytes: 0x1000,
            },
        ];
        assert_eq!(usable_bytes(&map), u64::MAX);
    }

    #[test]
    fn the_zero_page_offsets_are_the_ones_linux_fixes() {
        // 0x2d0 is where boot_params puts e820_table and 0x1e8 its count;
        // both are part of the boot protocol, so a change here is a bug.
        assert_eq!(zero_page::E820_ENTRIES, 0x1e8);
        assert_eq!(zero_page::E820_TABLE, 0x2d0);
        assert_eq!(zero_page::E820_STRIDE, 20);
    }
}
