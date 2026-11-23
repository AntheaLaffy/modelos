// SPDX-License-Identifier: MIT
//! Blackwell compute-B QMD v5.0, generated from launch arguments, not replayed.
use crate::gpu::{Error, Result};
#[derive(Clone, Copy, Default)]
#[repr(C)]
pub struct ConstantBank {
    pub address: u64,
    pub bytes: u32,
}
#[repr(C)]
pub struct Launch {
    pub program: u64,
    pub code_bytes: u32,
    pub registers: u32,
    /// Original entry's named CTA barrier allocation (EIATTR_NUM_BARRIERS).
    pub barriers: u32,
    /// Includes the SM120 reserved prefix and caller-selected dynamic shared.
    pub shared_bytes: u32,
    pub local_bytes: u32,
    pub grid: [u32; 3],
    pub block: [u32; 3],
    pub constants: [ConstantBank; 8],
    pub release_address: u64,
    pub release_value: u32,
}
/// A CUDA thread-block cluster scheduled within one GPC. Launch.grid names
/// CTAs; the QMD grid names clusters. Dimensions use QMD v5's six-bit fields.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Cluster {
    pub dimensions: [u32; 3],
}
impl Cluster {
    fn grid(self, ctas: [u32; 3]) -> Result<[u32; 3]> {
        let mut grid = [0; 3];
        for axis in 0..3 {
            let n = self.dimensions[axis];
            if n == 0 || n > 63 || ctas[axis] == 0 || ctas[axis] % n != 0 {
                return Err(Error::Invalid);
            }
            grid[axis] = ctas[axis] / n;
        }
        Ok(grid)
    }
}
fn set(q: &mut [u32; 96], hi: usize, lo: usize, value: u64) -> Result<()> {
    if hi - lo < 63 && value >> (hi - lo + 1) != 0 {
        return Err(Error::Bounds);
    }
    // A launch writes hundreds of descriptor bits. Update each touched word
    // once instead of read/modify/write for every bit on every decode kernel.
    let mut at = lo;
    let mut remaining = hi - lo + 1;
    let mut source = value;
    while remaining != 0 {
        let shift = at % 32;
        let bits = remaining.min(32 - shift);
        let mask = u32::MAX >> (32 - bits);
        q[at / 32] = (q[at / 32] & !(mask << shift)) | ((source as u32 & mask) << shift);
        source >>= bits;
        remaining -= bits;
        at += bits;
    }
    Ok(())
}
pub fn qmd(launch: &Launch) -> Result<[u32; 96]> {
    qmd_bound(launch, 0, None)
}
/// The channel owner must retain the explicit local backing and its mapping
/// through the final release, and publish local_pushbuffer before this QMD.
pub fn qmd_with_local(launch: &Launch, local: &LocalStorage) -> Result<[u32; 96]> {
    local.layout()?;
    qmd_bound(launch, local.bytes_per_thread, None)
}
/// The same generated descriptor with explicit original cluster geometry.
pub fn qmd_cluster_with_local(
    launch: &Launch,
    local: &LocalStorage,
    cluster: Cluster,
) -> Result<[u32; 96]> {
    local.layout()?;
    qmd_bound(launch, local.bytes_per_thread, Some(cluster))
}
fn qmd_bound(launch: &Launch, local_capacity: u32, cluster: Option<Cluster>) -> Result<[u32; 96]> {
    let l = launch;
    if l.program & 127 != 0
        || l.program >= 1 << 57
        || l.code_bytes == 0
        || l.registers == 0
        || l.registers > 255
        || l.local_bytes > local_capacity
        || l.local_bytes > 0xffff0
    {
        return Err(Error::Unsupported);
    }
    let threads = l
        .block
        .iter()
        .try_fold(1u32, |a, &v| a.checked_mul(v))
        .ok_or(Error::Bounds)?;
    // 256 registers/warp and four warps per allocation unit, 64K registers/SM.
    let warp_registers = (l.registers * 32 + 255) & !255;
    let max_threads = (65536 / warp_registers / 4) * 4 * 32;
    if threads == 0
        || threads > 1024
        || threads > max_threads
        || l.block[0] > 1024
        || l.block[1] > 1024
        || l.block[2] > 64
        || l.grid.contains(&0)
        || l.grid[0] > 0x7fffffff
        || l.grid[1] > 65535
        || l.grid[2] > 65535
        || l.release_address & 3 != 0
        || l.release_address == 0
        || l.release_address >= 1 << 57
    {
        return Err(Error::Invalid);
    }
    let shared = l
        .shared_bytes
        .max(1024)
        .checked_add(127)
        .ok_or(Error::Bounds)?
        & !127;
    if shared > 100 * 1024 {
        return Err(Error::Unsupported);
    }
    // Fitting one CTA is not enough: e.g. attention's22KiB allocation in a
    // 32KiB carveout permits only one CTA despite room for four at100KiB.
    // The stock CUDA descriptors use full capacity for these large shared
    // kernels. Keep the existing32KiB setting for small allocations.
    let config = if shared > 8 * 1024 { 26 } else { 9 };
    let grid = match cluster {
        Some(c) => c.grid(l.grid)?,
        None => l.grid,
    };
    let mut q = [0; 96];
    for (hi, lo, value) in [
        (149, 144, 63),
        (153, 151, if cluster.is_some() { 3 } else { 2 }),
        (455, 448, 0xa4),
        (456, 456, 1),
        (457, 457, 1),
        (471, 468, 5),
        (477, 472, 63),
        (625, 624, 1),
        (1141, 1137, l.barriers as u64),
        (1162, 1152, (shared >> 7) as u64),
        (1168, 1163, config as u64),
        (1174, 1169, 26),
        (1180, 1175, config as u64),
        (1199, 1184, l.local_bytes.div_ceil(16) as u64),
        (1136, 1128, l.registers as u64),
        (1085, 1077, (l.code_bytes >> 8).min(511) as u64),
        (1055, 1024, (l.program >> 4) as u32 as u64),
        (1076, 1056, l.program >> 36),
        (1919, 1888, (l.program >> 8) as u32 as u64),
        (1936, 1920, l.program >> 40),
        (1279, 1248, grid[0] as u64),
        (1295, 1280, grid[1] as u64),
        (1327, 1312, grid[2] as u64),
        (1103, 1088, l.block[0] as u64),
        (1119, 1104, l.block[1] as u64),
        (1127, 1120, l.block[2] as u64),
        (288, 288, 1),
        (290, 289, 1),
        (291, 291, 1),
        (511, 480, l.release_address as u32 as u64),
        (536, 512, l.release_address >> 32),
        (575, 544, l.release_value as u64),
    ] {
        set(&mut q, hi, lo, value)?;
    }
    if let Some(c) = cluster {
        // NVIDIA clcec0qmd.h GPC_CGA_{WIDTH,HEIGHT,DEPTH} and multicast
        // distribution, as in the original CUDA cluster launch descriptors.
        for (hi, lo, value) in [
            (2053, 2048, c.dimensions[0]),
            (2061, 2056, c.dimensions[1]),
            (2069, 2064, c.dimensions[2]),
            (2111, 2111, 1),
        ] {
            set(&mut q, hi, lo, u64::from(value))?;
        }
    }
    for (i, bank) in l.constants.iter().enumerate() {
        if bank.bytes == 0 {
            continue;
        }
        if bank.address & 63 != 0 || bank.address >= 1 << 57 || bank.bytes > 131056 {
            return Err(Error::Invalid);
        }
        let size = (bank.bytes + 15) >> 4;
        set(
            &mut q,
            1375 + i * 64,
            1344 + i * 64,
            (bank.address >> 6) as u32 as u64,
        )?;
        set(&mut q, 1394 + i * 64, 1376 + i * 64, bank.address >> 38)?;
        set(&mut q, 1407 + i * 64, 1395 + i * 64, size as u64)?;
        set(&mut q, 1856 + i * 4, 1856 + i * 4, 1)?;
        set(&mut q, 1859 + i * 4, 1859 + i * 4, 1)?;
    }
    if l.constants[0].bytes < 0x380 {
        return Err(Error::Invalid);
    }
    Ok(q)
}
/// Rebind a pristine, caller-owned launch template made by qmd(). Its
/// geometry, programs, nonzero constant banks and resources remain immutable.
/// This is a kernel descriptor, never a cached Step or hardware-owned QMD.
/// The caller copies the result into fresh staging and retains every lease.
pub fn reuse(q: &[u32; 96], bank0: u64, release: u32, bank: &mut [u8]) -> Result<[u32; 96]> {
    if (q[14] >> 20) & 15 != 5
        || q[9] != 11 // release0 enabled, one word, FE_SYSMEMBAR; no release1
        || q[10] & ((1 << 16) | (1 << 24)) != 0
        || q[58] & 1 == 0
        || bank0 == 0 || bank0 & 63 != 0 || bank0 >= 1 << 57 || release == 0
    {
        return Err(Error::Invalid);
    }
    if bank.len() < 0x380 {
        return Err(Error::Bounds);
    }
    let mut words = *q;
    set(&mut words, 1375, 1344, (bank0 >> 6) as u32 as u64)?;
    set(&mut words, 1394, 1376, bank0 >> 38)?;
    set(&mut words, 575, 544, release as u64)?;
    let block = [q[34] & 65535, q[34] >> 16, q[35] & 255];
    let mut grid = [q[39], q[40] & 65535, q[41] & 65535];
    if q[4] >> 23 & 7 == 3 {
        let dimensions = [q[64] & 63, (q[64] >> 8) & 63, (q[64] >> 16) & 63];
        for axis in 0..3 {
            if dimensions[axis] == 0 {
                return Err(Error::Invalid);
            }
            grid[axis] = grid[axis]
                .checked_mul(dimensions[axis])
                .ok_or(Error::Bounds)?;
        }
    }
    write_geometry(bank, block, grid)?;
    if q[4] >> 23 & 7 == 3 {
        bank[0x36c..0x370].copy_from_slice(&1u32.to_le_bytes());
    }
    Ok(words)
}
/// A captured QMD (an Image's own) as one launch of this Program. Its program,
/// constant banks, geometry and resources stay as captured: they address code
/// and constants at the alias VAs the Image declares. Its scheduling words
/// become what `qmd_with_local` writes (clcec0qmd.h QMDV05_00): words 0 to 8
/// hold the capture's dependence counter (2 on a join), its hardware copies,
/// REQUIRE_SCHEDULING_PCAS and queue/resume state, any of which keeps a QMD
/// this Program's chain schedules from ever starting. QMD_GROUP_ID is 63 and
/// QMD_TYPE and NUM_SUB_TASKS_PER_TASK stay the capture's: a thread block
/// cluster launch is QMD_TYPE 3 to 5 with its CGA sizes in word 64, and as
/// type 2 its cluster barriers never complete. Word 10 is the chain's: the
/// capture's CWD_MEMBAR_TASK_CHASING_ENABLE (bit 30) made a Flash round 8 to
/// 10 ms slower (graph-native-route-co6 against co7). The CWD_MEMBAR_TYPE
/// (word 19) stays the capture's, a GPU-scope membar on 2,088 of `window-8`'s
/// 2,093 QMDs; a system-scope one on every launch measured the same. Its
/// release becomes this Program's: release0 one word with a SYS membar to
/// `release_address`, no release1 (`q[9] == 11`).
///
/// With `progress`, release1 writes the launch's ordinal (one word, SYS
/// membar) to that address when it completes, so a stuck Program names the
/// last launch that finished.
pub fn captured(
    q: &[u32; 96],
    release_address: u64,
    release_value: u32,
    progress: Option<(u64, u32)>,
) -> Result<[u32; 96]> {
    if (q[14] >> 20) & 15 != 5
        || release_address == 0
        || release_address & 3 != 0
        || release_address >= 1 << 57
        || progress
            .is_some_and(|(address, _)| address == 0 || address & 3 != 0 || address >= 1 << 57)
    {
        return Err(Error::Invalid);
    }
    let mut w = *q;
    w[..9].fill(0);
    w[10] = 0;
    w[4] = q[4] & (0x7f << 23);
    for (hi, lo, value) in [
        (149, 144, 63),
        (415, 384, 0),
        (511, 480, release_address as u32 as u64),
        (536, 512, release_address >> 32),
        (575, 544, release_value as u64),
    ] {
        set(&mut w, hi, lo, value)?;
    }
    w[9] = 11;
    if let Some((address, ordinal)) = progress {
        for (hi, lo, value) in [
            (799, 768, address as u32 as u64),
            (824, 800, address >> 32),
            (863, 832, ordinal as u64),
        ] {
            set(&mut w, hi, lo, value)?;
        }
        w[9] |= 11 << 16;
    }
    Ok(w)
}

/// `captured`, with the capture's own address base shifted by `delta` in the
/// constant-bank base the QMD carries.
///
/// A captured QMD's constants name the engine's ports at the addresses the
/// capture used (`0x7fb300000000` on Flash's Image); the Image places the
/// same ports one base lower (`0x7fae00000000`), at identical offsets.
/// Replaying the constants verbatim made every kernel write where nothing
/// reads and the runtime read a cell nothing wrote: `c0 = 0`, and 128 zero
/// tokens a stream (jobs …1795211047533183114, …1795213027751199135).
pub fn captured_at(
    q: &[u32; 96],
    release_address: u64,
    release_value: u32,
    progress: Option<(u64, u32)>,
    delta: u64,
) -> Result<[u32; 96]> {
    let mut out = captured(q, release_address, release_value, progress)?;
    if delta != 0 {
        // `reuse` writes the base as `bank0 >> 6` at bits 1344-1375 and
        // `bank0 >> 38` at 1376-1394, so the field is read and written the
        // same way: a 32-bit low part and a 19-bit high part, 6 bits apart.
        let lo = u64::from(out[42]) & 0xffff_ffff;
        let hi = u64::from(out[43]) & 0x3ffff;
        let base = (lo << 6) | (hi << 38);
        if base != 0 {
            let shifted = base.checked_add(delta).ok_or(Error::Bounds)?;
            if shifted >= 1 << 57 {
                return Err(Error::Invalid);
            }
            // `set(1375,1344,..)` writes 32 bits at 1344, i.e. the whole of
            // word 42; `set(1394,1376,..)` writes 19 bits at 1376, the low
            // 19 of word 43. Anything else in those words is the capture's
            // and stays.
            let lo = (shifted >> 6) as u32;
            let hi = ((shifted >> 38) & 0x3ffff) as u32;
            out[42] = lo;
            out[43] = (out[43] & !0x3ffff) | hi;
        }
    }
    Ok(out)
}
/// Link two adjacent compute Ops at the producer's hardware completion.
/// NVIDIA clcec0qmd.h QMDv5 dependent0 QMD_SCHEDULE: the root's
/// INVALIDATE_SKED_CACHES already dropped any stale copy of the consumer,
/// as the captured graphs schedule theirs. Only a chain tail publishes the
/// SYS release; copy-engine/CPU consumers must wait for that actual tail.
/// Both descriptors and all their backing remain leased until that release.
pub fn chain(qmd: &mut [u32; 96], consumer: u64) -> Result<()> {
    if consumer == 0
        || consumer & 255 != 0
        || consumer >= 1 << 40
        || (qmd[14] >> 20) & 15 != 5
        || qmd[10] & ((1 << 16) | (1 << 24)) != 0
        || qmd[9] & 1 == 0
    {
        return Err(Error::Invalid);
    }
    let mut next = *qmd;
    set(&mut next, 415, 384, consumer >> 8)?;
    set(&mut next, 339, 337, 1)?;
    // All descriptors/banks were uploaded before the root. Permit hardware
    // to fetch the consumer early; its scheduling still waits for completion.
    // clcec0qmd.h DEPENDENT_QMD0_PREFETCH, not a relaxed data dependency.
    set(&mut next, 340, 340, 1)?;
    set(&mut next, 336, 336, 1)?;
    set(&mut next, 288, 288, 0)?;
    *qmd = next;
    Ok(())
}

/// Reuse immutable Program/CB uploads after their first root refresh. Data
/// invalidation and final SYS releases remain intact; RAM producers keep
/// system-scope CWD ordering.
pub fn immutable_inputs(qmd: &mut [u32; 96], system_dependency: bool) -> Result<()> {
    if (qmd[14] >> 20) & 15 != 5 || (qmd[19] >> 16) & 3 != 1 || qmd[9] & 1 == 0 {
        return Err(Error::Invalid);
    }
    qmd[14] &= !((1 << 28) | (1 << 29));
    if !system_dependency {
        qmd[19] |= 2 << 16;
    }
    Ok(())
}

/// Link unpublished descriptors, preserving each real completion release.
/// Neither descriptor changes if validation fails.
pub fn chain_dependent(
    parent: &mut [u32; 96],
    address: u64,
    child: &mut [u32; 96],
    system_dependency: bool,
) -> Result<()> {
    let mut next = *child;
    immutable_inputs(&mut next, system_dependency)?;
    chain(parent, address)?;
    *child = next;
    Ok(())
}

/// A root launch on an already initialized compute subchannel 1. Owner must
/// publish Program/CB/QMD writes before this pushbuffer, then GPPut, then ring
/// the inherited channel token. QMD address is a 32-bit count of 256-byte units.
///
/// Every root first drops SKED's cached QMD copies (NVCEC0
/// INVALIDATE_SKED_CACHES, 0x298), as the C system's graph prefix did: the
/// root's chain was written into descriptor storage an earlier Program may
/// have run from, so its dependents are then scheduled with QMD_SCHEDULE
/// and fetched fresh, without an invalidate and copy at every launch.
pub fn pushbuffer(qmd_address: u64) -> Result<[u32; 10]> {
    if qmd_address & 255 != 0 || qmd_address >= 1 << 40 {
        return Err(Error::Invalid);
    }
    Ok([
        0x20012000,
        0xcec0,
        0x20012000 | (0x298 / 4),
        0,
        0x20012000 | (0x21c / 4),
        0x1011,
        0x20012000 | (0x2b4 / 4),
        (qmd_address >> 8) as u32,
        0x20012000 | (0x2c0 / 4),
        9,
    ])
}

/// Initialize generic address-space windows on a fresh compute context before
/// the same root launch. Each window occupies a distinct owner-reserved VA
/// interval; neither may alias globally mapped objects. These are virtual
/// address-space windows, not claims that shared/local physical RAM exists.
/// A window starts on a 16 MiB boundary: the CUDA driver placed a captured
/// local window at 0x7eff41000000 (the Flash Image's graph context), which
/// the same methods programmed.
pub fn pushbuffer_with_windows(qmd_address: u64, local: u64, shared: u64) -> Result<[u32; 16]> {
    let root = pushbuffer(qmd_address)?;
    if local == 0
        || shared == 0
        || local == shared
        || (local | shared) & ((1u64 << 24) - 1) != 0
        || local >= 1 << 49
        || shared >= 1 << 49
    {
        return Err(Error::Invalid);
    }
    let mut push = [0; 16];
    push[..2].copy_from_slice(&root[..2]);
    push[2..8].copy_from_slice(&[
        0x20022000 | (0x7b0 / 4),
        (local >> 32) as u32,
        local as u32,
        0x20022000 | (0x2a0 / 4),
        (shared >> 32) as u32,
        shared as u32,
    ]);
    push[8..].copy_from_slice(&root[2..]);
    Ok(push)
}

/// NVC86F/NVC96F host semaphore acquire-equal, 32-bit payload.
/// The dependency is an earlier QMD/CE in this same exclusively owned channel.
/// Keep its TSG running while waiting instead of requesting a scheduling
/// switch at every kernel boundary. This is not a wait on another channel.
/// It orders GPU Ops without a CPU round trip. The final real release
/// remains the Channel ticket's completion; an acquire is not a completion.
pub fn acquire_pushbuffer(address: u64, value: u32) -> Result<[u32; 6]> {
    if address == 0 || address & 3 != 0 || address >= 1 << 40 || value == 0 {
        return Err(Error::Invalid);
    }
    Ok([
        0x20050017,
        address as u32,
        (address >> 32) as u32,
        value,
        0,
        0, // ACQUIRE_EQUAL, ACQUIRE_SWITCH_TSG disabled
    ])
}

/// External CPU/CE flag wait with a TSG scheduling-switch request.
/// NVIDIA UVM's Blackwell host class inherits Hopper's semaphore_acquire:
/// C86F SEM_ADDR_HI has 25 bits, ACQ_CIRC_GEQ is 3, SWITCH_TSG is bit 12.
/// Unlike a channel completion signal, this flag must remain in 0..2^31
/// throughout the fenced window. Then circular GEQ equals unsigned GEQ;
/// values may advance past the target before the GPU observes the wait.
/// Retain the flag's mapping and producer borrow until the real final fence.
/// This packet does not supply a consumer QMD's SYS memory/cache barrier.
pub fn acquire_external_pushbuffer(address: u64, value: u32) -> Result<[u32; 6]> {
    if address == 0 || address & 3 != 0 || address >= 1 << 57 || value == 0 || value >= 1 << 31 {
        return Err(Error::Invalid);
    }
    Ok([
        0x20050017,
        address as u32,
        (address >> 32) as u32,
        value,
        0,
        3 | (1 << 12), // ACQ_CIRC_GEQ, ACQUIRE_SWITCH_TSG, 32-bit payload
    ])
}

/// CUDA-13 builtins load blockDim at 0x360 and gridDim at 0x370, independently
/// of QMD geometry. Keep both descriptions consistent for native .cu kernels.
pub fn constant_geometry(bank: &mut [u8], config: &Launch) -> Result<()> {
    if bank.len() < 0x380 {
        return Err(Error::Bounds);
    }
    write_geometry(bank, config.block, config.grid)
}
/// CUDA's per-invocation cluster builtins. Its original primary slot carries
/// the requested dimensions, and its fallback carries unit dimensions.
/// The semantic argument area and adjacent opaque fields stay untouched.
pub fn constant_geometry_cluster(
    bank: &mut [u8],
    config: &Launch,
    cluster: Cluster,
    dynamic_shared: u32,
) -> Result<()> {
    cluster.grid(config.grid)?;
    if bank.len() < 0x380 || dynamic_shared > config.shared_bytes {
        return Err(Error::Bounds);
    }
    write_geometry(bank, config.block, config.grid)?;
    for (at, dimensions) in [(0x200, [1, 1, 1]), (0x2a0, cluster.dimensions)] {
        for (axis, n) in dimensions.into_iter().enumerate() {
            bank[at + axis * 4..at + axis * 4 + 4].copy_from_slice(&n.to_le_bytes());
            bank[at + 16 + axis * 4..at + 20 + axis * 4]
                .copy_from_slice(&(n as f32).recip().to_bits().to_le_bytes());
        }
        bank[at + 12..at + 16].copy_from_slice(&dynamic_shared.to_le_bytes());
        bank[at + 28..at + 32].copy_from_slice(&config.shared_bytes.to_le_bytes());
    }
    // Original CUDA cluster CB0s carry one beside blockDim/gridDim.
    bank[0x36c..0x370].copy_from_slice(&1u32.to_le_bytes());
    Ok(())
}
fn write_geometry(bank: &mut [u8], block: [u32; 3], grid: [u32; 3]) -> Result<()> {
    for (base, dims) in [(0x360, block), (0x370, grid)] {
        for (i, value) in dims.into_iter().enumerate() {
            bank[base + i * 4..base + i * 4 + 4].copy_from_slice(&value.to_le_bytes());
        }
    }
    bank[0x36c..0x370].fill(0);
    Ok(())
}

/// Explicitly owned shader-local storage. Each TPC slot is budgeted for two
/// SMs with 64 resident warps each (architectural upper bound, not a device
/// topology claim). The owner reserves all 512 possible slots in its admitted
/// pool; current hardware uses fewer. No producer-local allocation is reused.
/// QMD fields: NVIDIA clcec0qmd.h LOW_SIZE_SHIFTED4 bits1199:1184.
/// Sizing/binding follows Mesa nvk_device.c/nvk_queue.c at 794cd9d33458.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct LocalStorage {
    pub address: u64,
    pub bytes: u64,
    pub bytes_per_thread: u32,
    pub tpc_slots: u32,
}
impl LocalStorage {
    pub fn requirements(bytes_per_thread: u32, tpc_slots: u32) -> Result<(u32, u64)> {
        if bytes_per_thread == 0
            || bytes_per_thread > 0xffff0
            || bytes_per_thread & 15 != 0
            || tpc_slots != 512
        {
            return Err(Error::Invalid);
        }
        let warp = (u64::from(bytes_per_thread) * 32 + 511) & !511;
        let tpc = (warp * 64 * 2 + 0x7fff) & !0x7fff;
        let bytes = (tpc * u64::from(tpc_slots) + 0x1ffff) & !0x1ffff;
        Ok((u32::try_from(tpc).map_err(|_| Error::Bounds)?, bytes))
    }
    pub fn layout(&self) -> Result<(u32, u64)> {
        if self.address == 0
            || self.address & 0x1ffff != 0
            || self.address >= 1 << 49
            || self.bytes_per_thread == 0
            || self.bytes_per_thread > 0xffff0
            || self.bytes_per_thread & 15 != 0
            || self.tpc_slots != 512
        {
            return Err(Error::Invalid);
        }
        let (tpc, bytes) = Self::requirements(self.bytes_per_thread, self.tpc_slots)?;
        if self.bytes < bytes || self.bytes > (1 << 49) - self.address {
            return Err(Error::Bounds);
        }
        Ok((tpc, bytes))
    }
}
/// Bind backing before dispatch on an exclusively owned, idle/fenced CEC0
/// channel. Its owner must retain this storage through the last local user.
pub fn local_pushbuffer(local: &LocalStorage) -> Result<[u32; 7]> {
    let (per_tpc, _) = local.layout()?;
    Ok([
        0x20022000 | (0x790 / 4),
        (local.address >> 32) as u32,
        local.address as u32,
        0x20032000 | (0x2e4 / 4),
        0,
        per_tpc,
        0x1ff,
    ])
}

#[cfg(test)]
mod field_tests {
    use super::set;
    #[test]
    fn word_updates_match_bit_contract_at_every_alignment_and_width() {
        // Include 64-bit fields across three words and preserve all neighbors.
        for width in 1..=64 {
            let mask = u64::MAX >> (64 - width);
            for lo in 0..=96 * 32 - width {
                for value in [0, mask, 0x9e37_79b9_a5c3_5a3c & mask] {
                    let mut actual = [0xa5c3_5a3c; 96];
                    let mut expected = actual;
                    for bit in lo..lo + width {
                        expected[bit / 32] = (expected[bit / 32] & !(1 << (bit % 32)))
                            | ((((value >> (bit - lo)) & 1) as u32) << (bit % 32));
                    }
                    set(&mut actual, lo + width - 1, lo, value).unwrap();
                    assert_eq!(actual, expected, "lo={lo} width={width}");
                }
            }
        }
        for width in 1..64 {
            let mut q = [0xa5c3_5a3c; 96];
            assert!(set(&mut q, 31 + width - 1, 31, 1 << width).is_err());
            assert_eq!(q, [0xa5c3_5a3c; 96]);
        }
    }
}

#[cfg(test)]
mod template_tests {
    use super::*;
    fn example() -> Launch {
        let mut l = Launch {
            program: 0x12345678000,
            code_bytes: 640,
            registers: 24,
            barriers: 8,
            shared_bytes: 21504,
            local_bytes: 0,
            grid: [37, 3, 2],
            block: [64, 2, 1],
            constants: [ConstantBank::default(); 8],
            release_address: 0x1abcde000,
            release_value: 73,
        };
        l.constants[0] = ConstantBank {
            address: 0x543210000,
            bytes: 916,
        };
        l.constants[3] = ConstantBank {
            address: 0x643210000,
            bytes: 128,
        };
        l
    }
    #[test]
    fn reused_descriptor_matches_fresh_addresses_geometry_and_releases() {
        let mut l = example();
        let template = qmd(&l).unwrap();
        assert_eq!((template[35] >> 17) & 31, 8);
        for address in [0x543211000, 0x1abcde001000, (1u64 << 57) - 4096] {
            for release in [1, 73, u32::MAX] {
                l.constants[0].address = address;
                l.release_value = release;
                let mut bank = [0xa5; 1024];
                let mut expected = bank;
                let words = reuse(&template, address, release, &mut bank).unwrap();
                constant_geometry(&mut expected, &l).unwrap();
                assert_eq!(words, qmd(&l).unwrap());
                assert_eq!(bank, expected);
            }
        }
        for (address, release) in [(0, 1), (3, 1), (1u64 << 57, 1), (0x543210000, 0)] {
            let mut bank = [0xa5; 1024];
            assert!(reuse(&template, address, release, &mut bank).is_err());
            assert_eq!(bank, [0xa5; 1024]);
        }
        for word in [9, 10, 14, 58] {
            let mut modified = template;
            match word {
                9 => modified[9] |= 1 << 16,
                10 => modified[10] |= 1 << 16,
                14 => modified[14] &= !(15 << 20),
                _ => modified[58] &= !1,
            };
            let mut bank = [0xa5; 1024];
            assert!(reuse(&modified, 0x543210000, 1, &mut bank).is_err());
            assert_eq!(bank, [0xa5; 1024]);
        }
        assert!(reuse(&template, 0x543210000, 1, &mut [0; 64]).is_err());
    }
    #[test]
    fn gpc_cluster_geometry_and_reuse_preserve_cta_builtins() {
        let mut l = example();
        l.grid = [6, 10, 14];
        let c = Cluster {
            dimensions: [2, 2, 2],
        };
        let local = LocalStorage {
            address: 0x700000000,
            bytes: LocalStorage::requirements(256, 512).unwrap().1,
            bytes_per_thread: 256,
            tpc_slots: 512,
        };
        let template = qmd_cluster_with_local(&l, &local, c).unwrap();
        assert_eq!((template[4] >> 23) & 7, 3);
        assert_eq!(template[64], 0x20202);
        assert_eq!(template[65], 1 << 31);
        assert_eq!([template[39], template[40], template[41]], [3, 5, 7]);
        let mut bank = [0xa5; 1024];
        constant_geometry_cluster(&mut bank, &l, c, 1028).unwrap();
        for (at, dim) in [(0x200, 1u32), (0x2a0, 2)] {
            assert_eq!(&bank[at..at + 4], &dim.to_le_bytes());
            assert_eq!(&bank[at + 12..at + 16], &1028u32.to_le_bytes());
            assert_eq!(&bank[at + 28..at + 32], &l.shared_bytes.to_le_bytes());
        }
        for (axis, n) in l.grid.into_iter().enumerate() {
            assert_eq!(&bank[0x370 + axis * 4..0x374 + axis * 4], &n.to_le_bytes());
        }
        l.constants[0].address += 4096;
        l.release_value += 1;
        let reused = reuse(
            &template,
            l.constants[0].address,
            l.release_value,
            &mut bank,
        )
        .unwrap();
        assert_eq!(reused, qmd_cluster_with_local(&l, &local, c).unwrap());
        assert_eq!(&bank[0x36c..0x370], &1u32.to_le_bytes());
        assert_eq!(&bank[0x370..0x374], &6u32.to_le_bytes());
        for dimensions in [[0, 1, 1], [64, 1, 1], [4, 2, 2]] {
            let c = Cluster { dimensions };
            let original = bank;
            assert!(qmd_cluster_with_local(&l, &local, c).is_err());
            assert!(constant_geometry_cluster(&mut bank, &l, c, 1028).is_err());
            assert_eq!(bank, original);
        }
        assert_eq!((qmd(&l).unwrap()[4] >> 23) & 7, 2);
    }
}
