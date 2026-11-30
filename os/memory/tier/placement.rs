// SPDX-License-Identifier: MIT
//! The original graph placement recipes over the single Memory budget.
use crate::memory::Ask;
/// Where a graph Image's VRAM-tier banks go: packed in class and bank order,
/// each at a 2 MiB multiple, into groups of at most 1 GiB, so no single VRAM
/// extent is larger than that. `each(class, bank, group, offset)` sees every
/// placed bank; the result is each group's bytes and the group count.
pub(crate) fn bank_groups(
    classes: &[(usize, &crate::image::Tensors<'_>); 2],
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

fn fits<const O: usize, const R: usize>(
    memory: &crate::memory::ObjectMemory<O, R>,
    bytes: u64,
    reserve: u64,
    remaining: &[Ask],
) -> bool {
    use crate::memory::Tier;
    let free = memory.stats(Tier::Vram).free_bytes;
    let largest = memory
        .largest_free_aligned(Tier::Vram, 2 << 20)
        .unwrap_or(0);
    largest >= bytes
        && free >= bytes.saturating_add(reserve)
        && memory.needs_room_for_asks(
            Tier::Vram,
            core::iter::once(Ok(Ask::from((bytes, 2 << 20))))
                .chain(remaining.iter().copied().map(Ok)),
        ) == Ok(false)
}

/// Whether VRAM holds every one of a graph Image's `groups` at once, each a
/// 2 MiB-aligned extent, with `reserve` and the `remaining` allocations after
/// them. Graph residency asks this before it settles any group in RAM: while
/// it is false, an idle neighbour parks first (design.md 6, quote 186: each
/// Instance has its own VRAM budget, and an idle one's VRAM is reclaimable).
/// Callers hold the owner, which alone touches the memory table.
pub(crate) unsafe fn holds_all(groups: &[u64], reserve: u64, remaining: &[Ask]) -> bool {
    crate::platform::objects::with_memory(|memory| holds_all_in(memory, groups, reserve, remaining))
}

fn holds_all_in<const O: usize, const R: usize>(
    memory: &crate::memory::ObjectMemory<O, R>,
    groups: &[u64],
    reserve: u64,
    remaining: &[Ask],
) -> bool {
    use crate::memory::Tier;
    let Some(total) = groups
        .iter()
        .try_fold(0u64, |sum, &bytes| sum.checked_add(bytes))
    else {
        return false;
    };
    memory.stats(Tier::Vram).free_bytes >= total.saturating_add(reserve)
        && memory.needs_room_for_asks(
            Tier::Vram,
            groups
                .iter()
                .map(|&bytes| Ok(Ask::from((bytes, 2 << 20))))
                .chain(remaining.iter().copied().map(Ok)),
        ) == Ok(false)
}

/// What one activation may still place in VRAM under its Instance's share
/// (design.md 6, quote 186: each Instance has its own VRAM budget): the share
/// a policy wrote less the activation's remaining demand, or no cap when the
/// table names no share (0).
pub(crate) fn share_room(share: u64, reserve: u64) -> u64 {
    if share == 0 {
        u64::MAX
    } else {
        share.saturating_sub(reserve)
    }
}

/// How many of `groups`, in order, fit together in `room`.
pub(crate) fn within_room(groups: &[u64], room: u64) -> usize {
    let mut left = room;
    groups
        .iter()
        .take_while(|&&bytes| {
            let fits = bytes <= left;
            if fits {
                left -= bytes;
            }
            fits
        })
        .count()
}

/// Place a graph group within the Instance's remaining VRAM share, leaving
/// `reserve` and the `remaining` allocation extents available in the same
/// ledger. A refusal leaves the group in RAM, mapped in place.
/// Callers hold the owner, which alone touches the memory table.
pub(crate) unsafe fn place_in_share(
    space: &mut crate::gpu::device::space::Space<'_>,
    bytes: u64,
    reserve: u64,
    remaining: &[Ask],
    room: &core::cell::Cell<u64>,
) -> Option<crate::memory::ObjectId> {
    if bytes > room.get()
        || !crate::platform::objects::with_memory(|memory| fits(memory, bytes, reserve, remaining))
    {
        return None;
    }
    let id = space
        .allocate(
            crate::memory::Kind::Tensor,
            crate::memory::Tier::Vram,
            bytes,
            2 << 20,
        )
        .ok()?;
    room.set(room.get() - bytes);
    Some(id)
}
