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
            let bank = tensors.bank(b)?;
            if bank.tier != 1 {
                continue;
            }
            let bytes = bank
                .bytes
                .checked_next_multiple_of(ALIGN)
                .ok_or(crate::Error::Capacity)?;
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        image::Tensors,
        memory::{ObjectMemory, Range, Tier},
    };
    use alloc::vec::Vec;

    const MIB: u64 = 1 << 20;

    /// A directory of `banks` (bytes, tier) and nothing else: the 48-byte
    /// header, then one 32-byte bank record each.
    fn directory(banks: &[(u64, u32)]) -> Vec<u8> {
        let mut v = Vec::new();
        for n in [0u64, 0, 0] {
            v.extend_from_slice(&n.to_le_bytes());
        }
        for n in [banks.len() as u32, 0, 0, 0, 0, 0] {
            v.extend_from_slice(&n.to_le_bytes());
        }
        for &(bytes, tier) in banks {
            v.extend_from_slice(&bytes.to_le_bytes());
            for n in [0u32, 0, 0, 0, tier, 0] {
                v.extend_from_slice(&n.to_le_bytes());
            }
        }
        v
    }

    fn groups(
        first: &[(u64, u32)],
        second: &[(u64, u32)],
    ) -> crate::Result<(Vec<(usize, u32, usize, u64)>, [u64; 16], usize)> {
        let (a, b) = (directory(first), directory(second));
        let classes = [
            (0, &Tensors::parse(&a, 0).unwrap()),
            (1, &Tensors::parse(&b, 0).unwrap()),
        ];
        let mut placed = Vec::new();
        let (sizes, count) = bank_groups(&classes, |n, bank, group, at| placed.push((n, bank, group, at)))?;
        Ok((placed, sizes, count))
    }

    #[test]
    fn vram_banks_pack_in_class_and_bank_order_at_two_mib_multiples() {
        let (placed, sizes, count) = groups(
            &[(3 * MIB + 1, 1), (10 * MIB, 0), (MIB, 1)],
            &[(2 * MIB, 1)],
        )
        .unwrap();
        // The RAM bank is skipped; each VRAM bank rounds up to 2 MiB.
        assert_eq!(
            placed,
            [(0, 0, 0, 0), (0, 2, 0, 4 * MIB), (1, 0, 0, 6 * MIB)]
        );
        assert_eq!((count, sizes[0]), (1, 8 * MIB));
    }

    #[test]
    fn a_group_closes_at_one_gib_and_an_oversized_bank_gets_its_own() {
        let gib = 1024 * MIB;
        let (placed, sizes, count) =
            groups(&[(gib - 2 * MIB, 1), (4 * MIB, 1), (2 * gib, 1), (2 * MIB, 1)], &[]).unwrap();
        assert_eq!(
            placed,
            [(0, 0, 0, 0), (0, 1, 1, 0), (0, 2, 2, 0), (0, 3, 3, 0)]
        );
        assert_eq!(count, 4);
        assert_eq!(sizes[..4], [gib - 2 * MIB, 4 * MIB, 2 * gib, 2 * MIB]);
        // A bank that still fits joins the open group.
        let (placed, _, count) = groups(&[(gib - 2 * MIB, 1), (2 * MIB, 1)], &[]).unwrap();
        assert_eq!((placed[1], count), ((0, 1, 0, gib - 2 * MIB), 1));
    }

    #[test]
    fn no_vram_banks_make_no_groups_and_too_many_groups_are_refused() {
        let (placed, sizes, count) = groups(&[(MIB, 0)], &[(MIB, 2)]).unwrap();
        assert_eq!((placed.len(), count, sizes), (0, 0, [0; 16]));
        let big = 1024 * MIB;
        assert!(groups(&[(big, 1); 16], &[]).is_ok());
        assert_eq!(
            groups(&[(big, 1); 16], &[(big, 1)]).err(),
            Some(crate::Error::Capacity)
        );
        assert_eq!(
            groups(&[(u64::MAX, 1)], &[]).err(),
            Some(crate::Error::Capacity)
        );
    }

    #[test]
    fn the_share_room_is_the_share_less_the_reserve_and_zero_names_no_cap() {
        assert_eq!(share_room(0, 5), u64::MAX);
        assert_eq!(share_room(100, 30), 70);
        assert_eq!(share_room(100, 100), 0);
        assert_eq!(share_room(100, 500), 0);
    }

    #[test]
    fn groups_are_counted_in_order_until_one_no_longer_fits() {
        assert_eq!(within_room(&[], 10), 0);
        assert_eq!(within_room(&[4, 4, 4], 12), 3);
        assert_eq!(within_room(&[4, 4, 4], 11), 2);
        // A later small group does not skip over the one that did not fit.
        assert_eq!(within_room(&[4, 9, 1], 10), 1);
        assert_eq!(within_room(&[4], 3), 0);
    }

    fn vram(bytes: u64) -> ObjectMemory<8, 16> {
        let mut memory = ObjectMemory::new(7);
        memory
            .add_range(Tier::Vram, Range { address: 1 << 30, bytes })
            .unwrap();
        memory
    }

    #[test]
    fn vram_holds_every_group_only_with_the_reserve_and_the_remaining_asks_too() {
        let memory = vram(8 * MIB);
        let groups = [2 * MIB, 4 * MIB];
        assert!(holds_all_in(&memory, &groups, 0, &[]));
        assert!(holds_all_in(&memory, &groups, 2 * MIB, &[]));
        assert!(!holds_all_in(&memory, &groups, 2 * MIB + 1, &[]));
        assert!(holds_all_in(&memory, &groups, 0, &[Ask::from((2 * MIB, 2 * MIB))]));
        assert!(!holds_all_in(&memory, &groups, 0, &[Ask::from((4 * MIB, 2 * MIB))]));
        assert!(!holds_all_in(&memory, &[8 * MIB, 2 * MIB], 0, &[]));
        assert!(!holds_all_in(&memory, &[u64::MAX, 1], 0, &[]));
    }

    #[test]
    fn a_group_fits_only_in_one_aligned_extent_with_the_reserve_and_asks_left_over() {
        let memory = vram(8 * MIB);
        assert!(fits(&memory, 4 * MIB, 0, &[]));
        assert!(fits(&memory, 4 * MIB, 4 * MIB, &[]));
        assert!(!fits(&memory, 4 * MIB, 4 * MIB + 1, &[]));
        assert!(!fits(&memory, 4 * MIB, 0, &[Ask::from((6 * MIB, 2 * MIB))]));
        assert!(!fits(&memory, 10 * MIB, 0, &[]));
    }
}
