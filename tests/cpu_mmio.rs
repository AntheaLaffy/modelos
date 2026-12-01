// SPDX-License-Identifier: MIT
//! Canonical Memory pins plus the shared CPU MMIO algorithm. PUD/PMD accesses,
//! cache maintenance and remote acknowledgements are EXPLICIT CPU simulations.
//! No privileged instruction, actual BAR access or device boot is qualified.
use modelos_core::{
    memory::{Kind, Lease, ObjectId, ObjectMemory, Tier},
    platform::mmio::{self, Backend, Cache},
    resources::{Error, Range, Result},
};
use std::collections::BTreeMap;
const G: u64 = 1 << 30;
const M: u64 = 2 << 20;
const MASK: u64 = 0x1018;
struct Page {
    id: ObjectId,
    lease: Lease,
    pa: u64,
    words: Box<[u64; 512]>,
    published: bool,
}
struct Root {
    memory: ObjectMemory<32, 64>,
    puds: BTreeMap<u64, u64>,
    pages: BTreeMap<u64, Page>,
    ram: Vec<Range>,
    poison: bool,
    reserves: usize,
    writes: usize,
    fences: usize,
    acks: u32,
    fail_reserve: Option<usize>,
    fail_read: bool,
    fail_write: bool,
    fail_publish: bool,
}
impl Root {
    fn new() -> Self {
        let mut memory = ObjectMemory::new(131);
        memory
            .add_range(
                Tier::Ram,
                Range {
                    address: 0x100000,
                    bytes: 0x100000,
                },
            )
            .unwrap();
        Self {
            memory,
            puds: BTreeMap::new(),
            pages: BTreeMap::new(),
            ram: vec![Range {
                address: 0,
                bytes: G,
            }],
            poison: false,
            reserves: 0,
            writes: 0,
            fences: 0,
            acks: 4,
            fail_reserve: None,
            fail_read: false,
            fail_write: false,
            fail_publish: false,
        }
    }
    fn assert_pinned(&mut self) {
        for p in self.pages.values() {
            assert_eq!(self.memory.free(p.id), Err(Error::Busy));
            assert_eq!(p.lease.object(), p.id);
        }
    }
}
// Simulation supplies actual ObjectMemory ownership, with PUD/PMD contents
// held in CPU test storage; these are not physical CPU page-table mappings.
unsafe impl Backend for Root {
    fn ready(&self) -> Result<()> {
        if self.poison {
            Err(Error::Uncertain)
        } else {
            Ok(())
        }
    }
    fn pud(&self, g: u64) -> Result<u64> {
        if self.fail_read && g == 3 && self.reserves != 0 {
            return Err(Error::Invalid);
        }
        Ok(*self.puds.get(&g).unwrap_or(&(g * G | 0x83)))
    }
    fn leaf(&self, g: u64, i: usize) -> Result<u64> {
        self.pages.get(&g).map(|p| p.words[i]).ok_or(Error::Missing)
    }
    fn ram_overlaps(&self, r: Range) -> bool {
        self.ram
            .iter()
            .any(|a| a.address < r.address + r.bytes && r.address < a.address + a.bytes)
    }
    fn reserve(&mut self, g: u64, old: u64) -> Result<()> {
        if self.fail_reserve == Some(self.reserves) {
            return Err(Error::NoSpace);
        }
        let id = self
            .memory
            .allocate(Kind::Program, Tier::Ram, 4096 + 128, 4096)?;
        let pa = self.memory.get(id)?.location.address;
        let lease = self.memory.pin(id)?;
        let words = Box::new(std::array::from_fn(|i| {
            g * G + i as u64 * M | (old & !0x000f_ffff_c000_0000)
        }));
        assert!(self
            .pages
            .insert(
                g,
                Page {
                    id,
                    lease,
                    pa,
                    words,
                    published: false
                }
            )
            .is_none());
        self.reserves += 1;
        Ok(())
    }
    fn discard(&mut self) -> Result<()> {
        let old = std::mem::take(&mut self.pages);
        for (_, p) in old {
            assert!(!p.published);
            self.memory.unpin(p.lease)?;
            self.memory.free(p.id)?;
        }
        Ok(())
    }
    fn write_leaf(&mut self, g: u64, i: usize, v: u64) -> Result<()> {
        self.pages.get_mut(&g).unwrap().words[i] = v;
        self.writes += 1;
        if self.fail_write {
            Err(Error::Invalid)
        } else {
            Ok(())
        }
    }
    fn publish(&mut self) -> Result<()> {
        for (g, p) in self.pages.iter_mut() {
            self.puds.insert(*g, p.pa | 3);
            p.published = true;
            if self.fail_publish {
                return Err(Error::Invalid);
            }
        }
        Ok(())
    }
    fn retain(&mut self) {} // CPU test Root retains every Page/pin in its own map.
    fn quarantine(&mut self) {
        self.poison = true;
    }
    fn flush(&mut self) -> Result<()> {
        self.fences += 1;
        if self.acks == 4 {
            Ok(())
        } else {
            Err(Error::Uncertain)
        }
    }
}
#[test]
fn one_shared_mapping_preserves_other_leaves_reuses_tables_and_refuses_cache_conflicts() {
    let mut root = Root::new();
    let mapping = unsafe { mmio::map(&mut root, 2 * G + 4097, 4096, Cache::Uncached) }.unwrap();
    assert_eq!(
        mapping.physical(),
        Range {
            address: 2 * G + 4097,
            bytes: 4096
        }
    );
    assert_eq!(
        mapping.pointer() as u64,
        0xffff_8880_0000_0000 + 2 * G + 4097
    );
    assert_eq!(mapping.cache(), Cache::Uncached);
    assert_eq!((root.reserves, root.fences), (1, 1));
    assert_eq!(root.pages[&2].words[0] & MASK, 0x18);
    assert_eq!(root.pages[&2].words[1], 2 * G + M | 0x83);
    unsafe { mmio::map(&mut root, 2 * G + 32768, 128, Cache::Uncached) }.unwrap();
    assert_eq!(root.reserves, 1);
    let before = (root.writes, root.fences);
    assert!(matches!(
        unsafe { mmio::map(&mut root, 2 * G + 32768, 128, Cache::WriteCombining) },
        Err(Error::Busy)
    ));
    assert_eq!((root.writes, root.fences), before);
    unsafe { mmio::map(&mut root, 2 * G + M, 4096, Cache::WriteCombining) }.unwrap();
    assert_eq!(root.pages[&2].words[0] & MASK, 0x18);
    assert_eq!(root.pages[&2].words[1] & MASK, 0x1000);
    root.assert_pinned();
}
#[test]
fn boundary_split_is_dynamic_and_whole_cpu_leaf_ram_admission_precedes_mutation() {
    let mut root = Root::new();
    unsafe { mmio::map(&mut root, 3 * G - 4096, 8192, Cache::Uncached) }.unwrap();
    assert_eq!(root.pages.len(), 2);
    assert_eq!(root.pages[&2].words[511] & MASK, 0x18);
    assert_eq!(root.pages[&3].words[0] & MASK, 0x18);
    assert_eq!(root.pages[&3].words[1], 3 * G + M | 0x83);
    root.assert_pinned();
    let mut root = Root::new();
    root.ram.push(Range {
        address: 2 * G + 0x10000,
        bytes: 4096,
    });
    assert!(matches!(
        unsafe { mmio::map(&mut root, 2 * G + 0x20000, 4096, Cache::Uncached) },
        Err(Error::Invalid)
    ));
    assert_eq!((root.reserves, root.writes, root.fences), (0, 0, 0));
    assert!(root.memory.objects().next().is_none());
    for (start, size) in [(0, 0), (64 << 40, 1), ((64 << 40) - 1, 2)] {
        assert!(unsafe { mmio::map(&mut root, start, size, Cache::Uncached) }.is_err());
    }
    let mut root = Root::new();
    root.puds.insert(2, G | 0x83);
    assert!(unsafe { mmio::map(&mut root, 2 * G, 4096, Cache::Uncached) }.is_err());
    assert_eq!(root.reserves, 0);
}
#[test]
fn failed_preparation_releases_only_unpublished_tables_on_original_allocator() {
    for read in [false, true] {
        let mut root = Root::new();
        if read {
            root.fail_read = true;
        } else {
            root.fail_reserve = Some(1);
        }
        assert!(unsafe { mmio::map(&mut root, 3 * G - 4096, 8192, Cache::Uncached) }.is_err());
        assert!(root.pages.is_empty());
        assert!(root.puds.is_empty());
        assert_eq!(root.memory.stats(Tier::Ram).allocated_bytes, 0);
        assert_eq!((root.writes, root.fences), (0, 0));
        assert!(!root.poison);
    }
}
#[test]
fn possible_write_publication_or_missing_remote_ack_never_grants_a_mapping_or_frees_tables() {
    for mode in 0..3 {
        let mut root = Root::new();
        match mode {
            0 => root.fail_write = true,
            1 => root.fail_publish = true,
            _ => root.acks = 3,
        };
        assert!(matches!(
            unsafe { mmio::map(&mut root, 2 * G, 4096, Cache::Uncached) },
            Err(Error::Uncertain)
        ));
        assert!(root.poison);
        assert_eq!(root.pages.len(), 1);
        root.assert_pinned();
        let before = (root.reserves, root.writes, root.fences);
        assert!(matches!(
            unsafe { mmio::map(&mut root, 2 * G, 4096, Cache::Uncached) },
            Err(Error::Uncertain)
        ));
        assert_eq!((root.reserves, root.writes, root.fences), before);
    }
}
