// SPDX-License-Identifier: MIT
//! Graph Image body/residency/code stages in the same activation owner.
use super::*;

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


impl Owner {
    /// A graph Image's own banks, through the same reader and Step.
    pub(super) unsafe fn graph_body(&mut self) {
        if self.graph_body_done {
            return;
        }
        if let Some(Ok(body))=self.body.as_ref().filter(|r|r.as_ref().is_ok_and(|body|!body.is_native()&&body.failed_error().is_none())) {
            if self.retained_activations.as_mut().is_some_and(|images|
                images.request_graph_aliases(body.instance(),&body.directory())) {
                if let Some(Ok(body))=self.body.as_mut(){body.wait_for_aliases(envelope::role_now_ns());}
                return;
            }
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
                Ok(false) => {
                    if body.ram_demand().is_some() {
                        // Keep this unallocated plan while live neighbours
                        // drain; poll_graph still applies its original deadline.
                        if let Some(images)=self.retained_activations.as_mut(){images.request_ram_reclaim();}
                    }
                }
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
                    puts(c" ram_objects=");
                    envelope::role_hex(crate::platform::objects::with_memory(|m|
                        m.objects().filter(|object| object.location.tier == crate::memory::Tier::Ram).count()) as u64);
                    puts(c" objects=");
                    envelope::role_hex(crate::platform::objects::with_memory(|m| m.objects().count()) as u64);
                    puts(c" object_capacity=");
                    envelope::role_hex(crate::platform::objects::OBJECTS as u64);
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
                puts(c" detail=");
                envelope::role_hex(body.diagnostic());
                puts(c" span=");
                envelope::role_hex(body.span());
                puts(c" extent_bytes=");
                envelope::role_hex(body.extent_bytes());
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

    /// Start the upload once the body is adopted.
    /// Map the graph body's tensor and control arenas for the GPU, once its
    /// disk Steps drained. The program arena is not mapped: the one module
    /// loader uploads the modules straight from the Image's bytes.
    pub(super) unsafe fn graph_residency(&mut self) {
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
        let taken = match self.restore_channel.take() {
            Some(channel)=>channel,
            None=>channels.take_compute().map_err(|_| crate::Error::Capacity)?,
        };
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
}
