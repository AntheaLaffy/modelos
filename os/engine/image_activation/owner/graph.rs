// SPDX-License-Identifier: MIT
//! Graph Image body/residency/code stages in the same activation owner.
use super::*;

/// A graph Image's class arenas, mapped whole after its banks and cache:
/// tensors, then controls. The model finds each as its arena Object's
/// mapping from offset 0 (`flash::runtime::staging`).
const STAGING: usize = 2;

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
            let bytes = bank
                .bytes
                .checked_add(ALIGN - 1)
                .ok_or(crate::Error::Capacity)?
                & !(ALIGN - 1);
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

/// The existing graph Code list bound is shared with the demand preview.
const GRAPH_PROGRAMS: usize = 512;
/// Actual Code/State/metadata/local allocations still to come. Dense/program
/// backing and already admitted native Images are charged in Memory already.
unsafe fn remaining_device_requests(
    body: &image::activation::body::Body,
    list: &[image::Program<'_>],
    tokens: u32,
    out: &mut [(u64, u64)],
) -> crate::Result<usize> {
    let model = body.model();
    let input = body.input();
    let payload = image::ProgramPayload::new(
        image::FileRange {
            offset: 0,
            bytes: input.len() as u64,
        },
        input,
    )
    .map_err(|_| crate::Error::Invalid)?;
    let programs = image::Programs::Bound {
        list,
        key: model.facts().key,
    };
    let (code, local) = image::activation::code::Code::device_requests(programs, payload, out)?;
    let resources = image::activation::resources::Resources::device_requests(model, local, tokens)?;
    let end = code
        .checked_add(resources.len())
        .ok_or(crate::Error::Capacity)?;
    out.get_mut(code..end)
        .ok_or(crate::Error::Capacity)?
        .copy_from_slice(&resources);
    Ok(end)
}

/// One VRAM budget for every group a graph Image places (design.md: "One
/// VRAM budget arbitrates between groups"): the tensor groups, the program
/// banks and the expert cache's chunks each ask it in turn. A group of
/// `bytes` goes to VRAM only while VRAM's largest free 2 MiB extent holds
/// it, its free bytes still cover `reserve` (what this Instance asks for
/// next: its Code and its Resources' local memory), and the memory's own
/// check agrees for the `remaining` allocations after it. `None` leaves
/// the group in RAM, mapped in place.
/// Callers hold the owner, which alone touches the memory table.
unsafe fn place_vram(
    space: &mut crate::gpu::device::space::Space<'static>,
    bytes: u64,
    reserve: u64,
    remaining: &[(u64, u64)],
) -> Option<crate::memory::ObjectId> {
    let (free, largest) = crate::platform::objects::with_memory(|m| {
        (
            m.stats(crate::memory::Tier::Vram).free_bytes,
            m.largest_free_aligned(crate::memory::Tier::Vram, 2 << 20)
                .unwrap_or(0),
        )
    });
    if largest < bytes || free < bytes.saturating_add(reserve) {
        return None;
    }
    let fits = crate::platform::objects::with_memory(|memory| {
        memory.needs_room_for(
            crate::memory::Tier::Vram,
            core::iter::once(Ok((bytes, 2 << 20))).chain(remaining.iter().copied().map(Ok)),
        )
    }) == Ok(false);
    if !fits {
        return None;
    }
    space
        .allocate(
            crate::memory::Kind::Tensor,
            crate::memory::Tier::Vram,
            bytes,
            2 << 20,
        )
        .ok()
}

impl Owner {
    /// Prepare the existing charged Code table before optional cache sizing.
    /// Demand preview and actual Code construction borrow this SAME list;
    /// no second source table or large owner-stack array is introduced.
    unsafe fn prepare_graph_programs(&mut self) -> crate::Result<()> {
        if self.graph_programs.is_some() {
            return if self.graph_code_bindings != 0 {
                Ok(())
            } else {
                Err(crate::Error::State)
            };
        }
        let body = self
            .body
            .as_ref()
            .and_then(|body| body.as_ref().ok())
            .ok_or(crate::Error::State)?;
        let bindings_bytes = GRAPH_PROGRAMS * core::mem::size_of::<image::KernelBinding<'static>>();
        let programs_bytes = GRAPH_PROGRAMS * core::mem::size_of::<image::Program<'static>>();
        self.graph_code_site = 1;
        self.graph_programs = Some(
            crate::platform::objects::RamBuffer::allocate(
                4,
                (bindings_bytes + programs_bytes) as u64,
                16,
            )
            .map_err(|_| crate::Error::Capacity)?,
        );
        self.graph_code_site = 2;
        let base = self.graph_programs.as_ref().unwrap().pointer();
        let target = base.cast::<image::KernelBinding<'static>>();
        for i in 0..GRAPH_PROGRAMS {
            target.add(i).write(image::KernelBinding {
                bank: 0,
                offset: 0,
                bytes: 0,
                function_only: false,
                symbol: b"",
            });
        }
        let bindings = core::slice::from_raw_parts_mut(target, GRAPH_PROGRAMS);
        let count = body.model().kernel_bindings(bindings)?;
        let programs = base.add(bindings_bytes).cast::<image::Program<'static>>();
        for (i, binding) in bindings[..count].iter().enumerate() {
            programs.add(i).write(binding.program());
        }
        self.graph_code_bindings = count;
        Ok(())
    }
    /// The charged table's backing stays pinned through Completed retirement.
    unsafe fn graph_program_list(&self) -> crate::Result<&'static [image::Program<'static>]> {
        if self.graph_code_bindings == 0 {
            return Err(crate::Error::State);
        }
        let frame = self.graph_programs.as_ref().ok_or(crate::Error::State)?;
        let at = GRAPH_PROGRAMS * core::mem::size_of::<image::KernelBinding<'static>>();
        Ok(core::slice::from_raw_parts(
            frame.pointer().add(at).cast(),
            self.graph_code_bindings,
        ))
    }

    /// Format-specific result data after the common Body Step drained.
    pub(super) unsafe fn report_graph_body(body: &mut image::activation::body::Body) {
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
        // The weight source disk goes to the model for its own
        // reads once the activation's Step left the body: its
        // lanes are that Step's devices (`native_resources`).
    }

    /// Start the upload once the body is adopted.
    /// Map the graph body's tensor and control arenas for the GPU, once its
    /// disk Steps drained. The program arena is not mapped: the one module
    /// loader uploads the modules straight from the Image's bytes.
    pub(super) unsafe fn graph_residency(&mut self) {
        if self.graph_residency_done || !self.body_done || !self.graph_body {
            return;
        }
        if let Err(code) = self.prepare_graph_programs() {
            self.graph_residency = Some(Err(code));
            self.graph_residency_done = true;
            self.boot.fail(envelope::role_now_ns());
            puts(c"ROLE_GRAPH_RESIDENCY_ERROR programs_code=");
            envelope::role_hex(code as u64);
            puts(c"; owners_retained\n");
            return;
        }
        let program_list = self.graph_program_list().expect("prepared graph table");
        let (Some(Ok(body)), Some(Ok(space))) = (self.body.as_mut(), self.gpu_space.as_mut())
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
                let wanted_chunks = if cache.is_some() {
                    body.cache_wanted_chunks()
                } else {
                    0
                };
                let mut count = programs + STAGING;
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
                // activation's Upload copies it up, and the model puts its
                // session state back from it at each Request's start.
                let mut remaining = [(0u64, 4096u64); GRAPH_PROGRAMS + 3];
                let remaining = match remaining_device_requests(
                    body,
                    program_list,
                    self.restore_tokens,
                    &mut remaining,
                ) {
                    Ok(count) => &remaining[..count],
                    Err(code) => {
                        self.graph_residency = Some(Err(code));
                        self.graph_residency_done = true;
                        self.boot.fail(envelope::role_now_ns());
                        puts(c"ROLE_GRAPH_RESIDENCY_ERROR demand_code=");
                        envelope::role_hex(code as u64);
                        puts(c"; owners_retained\n");
                        return;
                    }
                };
                let reserve = match remaining
                    .iter()
                    .try_fold(256u64 << 20, |sum, (bytes, _)| sum.checked_add(*bytes))
                {
                    Some(bytes) => bytes,
                    None => {
                        self.graph_residency = Some(Err(crate::Error::Capacity));
                        self.graph_residency_done = true;
                        return;
                    }
                };
                let groups = vram_groups(&classes, |_, _, _, _| {}).map(|(sizes, groups)| {
                    let mut placed = 0usize;
                    let mut bytes_placed = 0u64;
                    for (g, &bytes) in sizes.iter().enumerate().take(groups) {
                        let Some(id) = place_vram(space, bytes, reserve, remaining) else {
                            break;
                        };
                        self.graph_vram[g] = Some(id);
                        placed += 1;
                        bytes_placed += bytes;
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
                // Program/dense backing is charged first. Expert VRAM is
                // then sized by its own free/largest extents minus reserve;
                // one RAM staging chunk is reused after each exact CE fence.
                // The program banks before the cache: every launch of every
                // window fetches its code from them, and a RAM mapping is
                // GPU-uncached (`page_tables::pte`, REGULAR_RW_ATOMIC_UNCACHED),
                // so code in RAM costs each launch its fetches across PCIe (a
                // one-row round: 1,954 launches in 78 to 98 ms of GPU time).
                // The arena whole is the VRAM copy's initial content, mapped
                // as staging; the activation's Upload copies each bank up
                // after the cache's chunks.
                let program_banks = body.directory().program_banks() as usize;
                let mut program_bytes = 0u64;
                if groups.is_ok()
                    && program_banks != 0
                    && program_banks < image::activation::upload::MAX_PROGRAM_BANKS
                {
                    if let Some(bytes) = body.arena_bytes(0) {
                        let bytes = (bytes + (2 << 20) - 1) & !((2 << 20) - 1);
                        if let Some(id) = place_vram(space, bytes, reserve, remaining) {
                            self.graph_program_vram = Some(id);
                            program_bytes = bytes;
                        }
                    }
                }
                puts(c"ROLE_GRAPH_PROGRAM_VRAM banks=");
                envelope::role_hex(program_banks as u64);
                puts(c" bytes=");
                envelope::role_hex(program_bytes);
                puts(c"\n");
                puts(c"ROLE_GRAPH_CACHE_BUDGET free_before_cache=");
                envelope::role_hex(crate::platform::objects::with_memory(|memory| {
                    memory.stats(crate::memory::Tier::Vram).free_bytes
                }));
                puts(c" required_remaining=");
                envelope::role_hex(reserve);
                puts(c" allocations_remaining=");
                envelope::role_hex(remaining.len() as u64);
                puts(c"\n");
                let mut cache_vram = [None; crate::model::MAX_CACHE_CHUNKS];
                let mut staged = 0usize;
                let mut staged_bytes = 0u64;
                if groups.is_ok() {
                    for (c, cell) in cache_vram
                        .iter_mut()
                        .enumerate()
                        .take(wanted_chunks.min(crate::model::MAX_CACHE_CHUNKS))
                    {
                        let Some((filled, _)) = body.cache_target_chunk(c) else {
                            break;
                        };
                        let bytes = (filled + (2 << 20) - 1) & !((2 << 20) - 1);
                        let Some(id) = place_vram(space, bytes, reserve, remaining) else {
                            break;
                        };
                        *cell = Some(id);
                        staged += 1;
                        staged_bytes += bytes;
                    }
                    puts(c"ROLE_GRAPH_CACHE_VRAM chunks=");
                    envelope::role_hex(staged as u64);
                    puts(c" of=");
                    envelope::role_hex(wanted_chunks as u64);
                    puts(c" bytes=");
                    envelope::role_hex(staged_bytes);
                    puts(c"\n");
                }
                self.graph_cache_vram = cache_vram;
                let program_vram = self.graph_program_vram;
                let program_staged = usize::from(program_vram.is_some());
                let prepared = groups.and_then(|_| body.prepare_cache(staged));
                let chunks = body.cache_chunks();
                let staging = usize::from(staged != 0);
                let count = count + chunks + staging + program_staged;
                let vram = self.graph_vram;
                self.graph_residency = Some(prepared.and_then(|_| {
                    image::activation::residency::Residency::new(count, |index| {
                        if index + STAGING >= count {
                            let class = index + STAGING - count;
                            let (object, _) = arenas[class]?;
                            let bytes = body.arena_bytes(class + 1).ok_or(crate::Error::State)?;
                            return Ok(image::activation::residency::Part {
                                object,
                                offset: 0,
                                bytes,
                                va: 0,
                            });
                        }
                        // One reusable staging mapping for every expert VRAM
                        // chunk. It stays owned until the activation retires.
                        if staging != 0 && index + STAGING + staging == count {
                            return Ok(image::activation::residency::Part {
                                object: body.cache_staging().ok_or(crate::Error::State)?,
                                offset: 0,
                                bytes: body.cache_staging_bytes().ok_or(crate::Error::State)?,
                                va: 0,
                            });
                        }
                        if let Some(declared) = cache {
                            if index + chunks + staging + STAGING >= count {
                                let c = index + chunks + staging + STAGING - count;
                                let (object, bytes, at) = if let Some(object) =
                                    cache_vram.get(c).copied().flatten()
                                {
                                    let (bytes, at) =
                                        body.cache_target_chunk(c).ok_or(crate::Error::Invalid)?;
                                    (object, bytes, at)
                                } else {
                                    body.cache_chunk(c).ok_or(crate::Error::Invalid)?
                                };
                                return Ok(image::activation::residency::Part {
                                    object,
                                    offset: 0,
                                    bytes,
                                    va: declared.va + at,
                                });
                            }
                        }
                        if index < programs {
                            let alias = directory
                                .alias(index as u32)
                                .map_err(|_| crate::Error::Invalid)?;
                            let (object, _) = program_arena?;
                            return Ok(image::activation::residency::Part {
                                object: program_vram.unwrap_or(object),
                                offset: image::program_base(&directory, alias.bank)
                                    .map_err(|_| crate::Error::Invalid)?,
                                bytes: directory
                                    .bank(alias.bank)
                                    .map_err(|_| crate::Error::Invalid)?
                                    .bytes,
                                va: alias.va,
                            });
                        }
                        // The program arena whole, as its VRAM copy's staging.
                        if index < programs + program_staged {
                            let (object, _) = program_arena?;
                            let bytes = body.arena_bytes(0).ok_or(crate::Error::State)?;
                            return Ok(image::activation::residency::Part {
                                object,
                                offset: 0,
                                bytes,
                                va: 0,
                            });
                        }
                        let mut i = index - programs - program_staged;
                        for (n, (_, tensors)) in classes.iter().enumerate() {
                            for b in 0..tensors.banks() {
                                let bank = tensors.bank(b).map_err(|_| crate::Error::Invalid)?;
                                if i < bank.aliases as usize {
                                    let alias = tensors
                                        .alias(bank.alias + i as u32)
                                        .map_err(|_| crate::Error::Invalid)?;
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
                    })
                }));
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
                    // The banks placed in VRAM go up in the activation's
                    // Upload after the cache's chunks (`Upload::new_cache`).
                    puts(c"ROLE_GRAPH_RESIDENCY mapped parts=");
                    envelope::role_hex(residency.count() as u64);
                    // Every tier's Objects share one record table.
                    puts(c" objects=");
                    envelope::role_hex(crate::platform::objects::with_memory(|m| {
                        m.objects().count()
                    }) as u64);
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
    pub(super) unsafe fn graph_code_start(&mut self) -> crate::Result<()> {
        let (Some(Ok(body)), Some(Ok(residency))) =
            (self.body.as_ref(), self.graph_residency.as_ref())
        else {
            return Err(crate::Error::State);
        };
        if body.is_native() {
            return Err(crate::Error::State);
        }
        let model = body.model();
        let programs = self.graph_program_list()?;
        let input = body.input();
        let payload = image::ProgramPayload::new(
            image::FileRange {
                offset: 0,
                bytes: input.len() as u64,
            },
            input,
        )
        .map_err(|_| crate::Error::Invalid)?;
        // The cache upload left the channel's copy engine in the body's
        // activation Step: the module upload joins it as the next node, its
        // key naming that Step. With no upload, Code takes its own channel.
        let (operands, id, joined) = match self.native_upload.as_mut() {
            Some(Ok(upload)) => {
                let (queue, rm_handle, compute, depth) = upload.channel_facts();
                (
                    upload.cache_mappings()?,
                    body.step_id().ok_or(crate::Error::State)?,
                    Some(image::activation::code::CodeChannel::Joined {
                        queue,
                        rm_handle,
                        compute,
                        depth,
                    }),
                )
            }
            _ if body.cache_chunks() == 0 => (residency.mappings()?, body.next_step_id()?, None),
            _ => return Err(crate::Error::State),
        };
        // A parked Code kept its modules: it resumes over the same model and
        // mappings, joined to the body's Step.
        if self
            .native_code
            .as_ref()
            .is_some_and(|code| code.as_ref().is_ok_and(|code| code.parked()))
        {
            let Some(Ok(mut code)) = self.native_code.take() else {
                return Err(crate::Error::State);
            };
            return match code.resume_graph(body, operands) {
                Ok(()) => {
                    self.native_code = Some(Ok(code));
                    Ok(())
                }
                Err(error) => {
                    self.native_code = Some(Err((error, Some(code))));
                    Err(error)
                }
            };
        }
        let instance = body.instance();
        let (Some(Ok(space)), Some(Ok(channels))) =
            (self.gpu_space.as_mut(), self.native_channels.as_mut())
        else {
            return Err(crate::Error::State);
        };
        self.graph_code_site = 3;
        let channel = match joined {
            Some(joined) => joined,
            None => image::activation::code::CodeChannel::Own(match self.restore_channel.take() {
                Some(channel) => channel,
                None => channels
                    .take_compute()
                    .map_err(|_| crate::Error::Capacity)?,
            }),
        };
        self.graph_code_site = 4;
        self.native_code = Some(image::activation::code::Code::new_graph(
            image::Programs::Bound {
                list: programs,
                key: model.facts().key,
            },
            payload,
            model,
            operands,
            channel,
            id,
            instance,
            space,
            envelope::role_now_ns(),
            self.models,
        ));
        Ok(())
    }
}
