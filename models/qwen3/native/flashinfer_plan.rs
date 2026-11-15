// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2023 by FlashInfer team.
// Copyright (c) 2026 ModelOS contributors.
//! Bounded owner-side KV partition decisions, adapted from FlashInfer0.7.2
//! attention/scheduler.cuh (license: LICENSES/Apache-2.0.txt). These are CPU
//! scheduling operations over this Step's live lengths, not GPU math kernels.
//! The caller supplies the admitted kernel's resource budget. No device
//! address, recorded plan, allocation or launch is consumed or published.
use crate::models::qwen3::native::{Error, Result};

/// Capacity of this planner's owned per-Request tables.
pub const MAX_REQUESTS: usize = 128;

fn requests(v: &[u32]) -> Result<()> {
    if v.is_empty() || v.len() > MAX_REQUESTS {
        return Err(Error::Invalid);
    }
    if v.iter().any(|&n| n > i32::MAX as u32) {
        return Err(Error::Bounds);
    }
    Ok(())
}
fn positive(v: &[u32]) -> Result<()> {
    if v.iter().any(|&n| n == 0 || n > i32::MAX as u32) {
        return Err(Error::Invalid);
    }
    Ok(())
}
fn div_up(n: u64, d: u32) -> u64 {
    n / u64::from(d) + u64::from(n % u64::from(d) != 0)
}
fn decode_jobs(pages: &[u32], chunk: u32, at_least_one: bool) -> Result<u32> {
    let mut jobs = 0u64;
    for &length in pages {
        let n = if at_least_one { length.max(1) } else { length };
        jobs = jobs
            .checked_add(div_up(u64::from(n), chunk))
            .ok_or(Error::Bounds)?;
    }
    u32::try_from(jobs).map_err(|_| Error::Bounds)
}

/// The original paged-decode binary search. `grid` and `kv_heads` describe
/// the current resource budget and launch Y dimension, not captured geometry.
/// The result is (pages per partition, total partitions). The caller's full
/// plan decides whether a reduction is needed and materializes bounded arrays.
pub fn partition_pages(
    grid: u32,
    kv_heads: u32,
    pages: &[u32],
    minimum: u32,
) -> Result<(u32, u32)> {
    requests(pages)?;
    positive(&[grid, kv_heads, minimum])?;
    let mut low = minimum;
    let mut high = *pages.iter().max().ok_or(Error::Invalid)?;
    while low < high {
        let middle = low + (high - low) / 2;
        let jobs = decode_jobs(pages, middle, false)?;
        if u64::from(jobs) * u64::from(kv_heads) > u64::from(grid) {
            low = middle.checked_add(1).ok_or(Error::Bounds)?;
        } else {
            high = middle;
        }
    }
    Ok((low, decode_jobs(pages, low, true)?))
}

fn prefill_jobs(packed_queries: &[u32], kv: &[u32], tile_q: u32, chunk: u32) -> Result<u64> {
    let mut jobs = 0u64;
    for (&q, &k) in packed_queries.iter().zip(kv) {
        let count = div_up(u64::from(q), tile_q)
            .checked_mul(div_up(u64::from(k.max(1)), chunk))
            .ok_or(Error::Bounds)?;
        jobs = jobs.checked_add(count).ok_or(Error::Bounds)?;
    }
    Ok(jobs)
}

/// Original eager-prefill KV partition decision. Packed Q lengths include
/// the GQA group multiplier; the original kernel's CTA tile remains an input.
/// ModelOS composes a fresh Step, so there is no CUDA-graph forced splitting.
/// Returns (split KV, KV tokens per partition), with no partial publication.
pub fn partition_prefill(
    maximum_jobs: u32,
    packed_queries: &[u32],
    kv: &[u32],
    tile_q: u32,
    minimum: u32,
) -> Result<(bool, u32)> {
    requests(packed_queries)?;
    requests(kv)?;
    positive(&[maximum_jobs, tile_q, minimum])?;
    if packed_queries.len() != kv.len() {
        return Err(Error::Invalid);
    }
    let maximum = kv.iter().copied().max().unwrap_or(1).max(1);
    let mut low = minimum;
    let mut high = maximum;
    while low < high {
        let middle = low + (high - low) / 2;
        if prefill_jobs(packed_queries, kv, tile_q, middle)? > u64::from(maximum_jobs) {
            low = middle.checked_add(1).ok_or(Error::Bounds)?;
        } else {
            high = middle;
        }
    }
    Ok((low < maximum, low))
}

/// Actual resources of the admitted SM120 kernels. Decode occupancy comes
/// from the producer's register/shared-memory admission; prefill follows the
/// original two-CTA-per-SM scheduling policy (not decode's occupancy).
#[derive(Clone, Copy)]
pub struct Resources {
    pub multiprocessors: u32,
    pub decode_blocks_per_sm: u32,
}
impl Resources {
    fn validate(self) -> Result<()> {
        if self.multiprocessors == 0
            || self.multiprocessors > 1024
            || self.decode_blocks_per_sm == 0
            || self.decode_blocks_per_sm > 32
        {
            return Err(Error::Invalid);
        }
        Ok(())
    }
}

const HEADS: u32 = 16;
const KV_HEADS: u32 = 8;
const HEAD_DIM: u32 = 128;
const MIN_CHUNK: u32 = 128;
const MAX_ROWS: u32 = 8192;
const MAX_SEQUENCE: u32 = 1152;

/// Qwen BF16, head dimension 128, GQA 2, page size 1, eager FA2 plan.
/// Bounds match the current model owner's object capacities. This is rebuilt
/// from live lengths each Step; CUDA graph, sliding window and forced-split
/// modes are deliberately not part of this model's interface.
#[derive(Clone)]
pub struct Plan {
    info: [u64; 15],
    decode: bool,
    count: usize,
    queries: [u32; MAX_REQUESTS],
    chunks: [u32; MAX_REQUESTS],
    chunk_size: u32,
    int_bytes: usize,
    float_bytes: usize,
}

fn allocate(cursor: &mut usize, bytes: usize, alignment: usize) -> Result<u64> {
    let offset = crate::models::qwen3::native::align(*cursor, alignment)?;
    *cursor = offset.checked_add(bytes).ok_or(Error::Bounds)?;
    Ok(offset as u64)
}

impl Plan {
    fn new(count: usize, decode: bool) -> Self {
        Self {
            info: [0; 15],
            decode,
            count,
            queries: [0; MAX_REQUESTS],
            chunks: [0; MAX_REQUESTS],
            chunk_size: 0,
            int_bytes: 0,
            float_bytes: 0,
        }
    }
    pub fn is_decode(&self) -> bool {
        self.decode
    }
    pub fn requests(&self) -> u32 {
        self.count as u32
    }
    pub fn rows(&self) -> u32 {
        self.queries[..self.count].iter().sum()
    }
    pub fn info(&self) -> &[u64] {
        &self.info[..if self.decode { 10 } else { 15 }]
    }
    pub fn integer_bytes(&self) -> usize {
        self.int_bytes
    }
    pub fn floating_bytes(&self) -> usize {
        self.float_bytes
    }
    pub fn jobs(&self) -> u32 {
        self.info[0] as u32
    }
    pub fn tile_q(&self) -> u32 {
        if self.decode {
            1
        } else {
            self.info[3] as u32
        }
    }
    pub fn split_kv(&self) -> bool {
        self.info[if self.decode { 9 } else { 14 }] != 0
    }

    /// No buffer write happens on an admission failure. Only integer metadata
    /// is written; temporary floating storage remains owned by the caller and
    /// is initialized by the original attention kernel before its reduction.
    /// Both GPU workspace bases must be at least 16-byte aligned.
    pub fn materialize(&self, integer: &mut [u8], float_capacity: usize) -> Result<()> {
        if integer.len() < self.int_bytes || float_capacity < self.float_bytes {
            return Err(Error::Bounds);
        }
        integer[..self.int_bytes].fill(0);
        let write = |buffer: &mut [u8], base: u64, index: usize, value: u32| {
            let at = base as usize + index * 4;
            buffer[at..at + 4].copy_from_slice(&value.to_le_bytes());
        };
        let (request, qo_tile, kv_tile, output, chunk, merge) = if self.decode {
            (self.info[3], 0, self.info[4], self.info[5], self.info[7], 0)
        } else {
            (
                self.info[4],
                self.info[5],
                self.info[6],
                self.info[8],
                self.info[9],
                self.info[7],
            )
        };
        let mut job = 0;
        let mut row = 0;
        let mut partial_rows = 0;
        write(integer, output, 0, 0);
        if !self.decode && self.split_kv() {
            write(integer, merge, 0, 0);
        }
        for r in 0..self.count {
            let tiles = if self.decode {
                1
            } else {
                div_up(u64::from(self.queries[r]) * 2, self.tile_q()) as u32
            };
            for q in 0..tiles {
                for k in 0..self.chunks[r] {
                    write(integer, request, job, r as u32);
                    if !self.decode {
                        write(integer, qo_tile, job, q);
                    }
                    write(integer, kv_tile, job, k);
                    job += 1;
                }
            }
            for _ in 0..self.queries[r] {
                row += 1;
                partial_rows += self.chunks[r];
                if !self.decode && self.split_kv() {
                    write(integer, merge, row, partial_rows);
                }
            }
            write(integer, output, r + 1, partial_rows);
        }
        if self.decode && self.split_kv() {
            let mask = self.info[6] as usize;
            integer[mask..mask + self.jobs() as usize].fill(1);
        }
        write(integer, chunk, 0, self.chunk_size);
        Ok(())
    }
}

/// Build the original SIMT decode plan from the current request KV lengths.
/// A resource change may alter the partition and reduction in the next Step.
pub fn decode_plan(lengths: &[u32], resources: Resources) -> Result<Plan> {
    resources.validate()?;
    requests(lengths)?;
    if lengths.iter().any(|&n| n > MAX_SEQUENCE) {
        return Err(Error::Bounds);
    }
    let grid = resources.multiprocessors * resources.decode_blocks_per_sm;
    let (chunk, jobs) = if lengths.len() as u32 * KV_HEADS >= grid {
        (
            lengths.iter().copied().max().unwrap().max(1),
            lengths.len() as u32,
        )
    } else {
        partition_pages(grid, KV_HEADS, lengths, MIN_CHUNK)?
    };
    let mut plan = Plan::new(lengths.len(), true);
    plan.chunk_size = chunk;
    plan.info[0] = u64::from(jobs);
    plan.info[9] = u64::from(jobs != lengths.len() as u32);
    for (i, &length) in lengths.iter().enumerate() {
        plan.queries[i] = 1;
        plan.chunks[i] = div_up(u64::from(length.max(1)), chunk) as u32;
    }
    let mut integer = 0;
    plan.info[3] = allocate(&mut integer, jobs as usize * 4, 16)?;
    plan.info[4] = allocate(&mut integer, jobs as usize * 4, 16)?;
    plan.info[5] = allocate(&mut integer, (jobs as usize + 1) * 4, 16)?;
    plan.info[7] = allocate(&mut integer, 4, 1)?;
    if plan.split_kv() {
        let mut floats = 0;
        plan.info[1] = allocate(&mut floats, (HEADS * jobs * HEAD_DIM * 4) as usize, 16)?;
        plan.info[2] = allocate(&mut floats, (HEADS * jobs * 4) as usize, 16)?;
        plan.info[6] = allocate(&mut integer, jobs as usize, 16)?;
        plan.float_bytes = floats;
    }
    plan.int_bytes = integer;
    Ok(plan)
}

/// Build the original FA2 prefill plan for ragged new KV or paged prefix KV.
/// `queries` are rows per Request and `lengths` are that attention's KV rows,
/// before any new/prefix result merge. The caller retains distinct metadata
/// for the two attentions until their GPU fences complete.
pub fn prefill_plan(queries: &[u32], lengths: &[u32], resources: Resources) -> Result<Plan> {
    resources.validate()?;
    requests(queries)?;
    requests(lengths)?;
    if queries.len() != lengths.len() {
        return Err(Error::Invalid);
    }
    if lengths.iter().any(|&n| n > MAX_SEQUENCE) {
        return Err(Error::Bounds);
    }
    let rows: u64 = queries.iter().map(|&q| u64::from(q)).sum();
    if rows == 0 || rows > u64::from(MAX_ROWS) {
        return Err(Error::Bounds);
    }
    // The admitted Qwen kernels use QK=VO=128 and BF16 on SM120. Their
    // 1x4 CTA16 layout needs 36 KiB shared storage and fits this device.
    let average = rows * 2 / queries.len() as u64;
    let tile = if average > 64 {
        128
    } else if average > 16 {
        64
    } else {
        16
    };
    let mut packed = [0; MAX_REQUESTS];
    for (i, &q) in queries.iter().enumerate() {
        packed[i] = q * 2;
    }
    let maximum_jobs = resources.multiprocessors * 2 / KV_HEADS;
    // The original binary search permits a zero CTA budget, choosing the
    // unsplit interval. Support small admitted devices without dividing by it.
    let (split, chunk) = if maximum_jobs == 0 {
        (false, lengths.iter().copied().max().unwrap().max(MIN_CHUNK))
    } else {
        partition_prefill(
            maximum_jobs,
            &packed[..queries.len()],
            lengths,
            tile,
            MIN_CHUNK,
        )?
    };
    let mut plan = Plan::new(queries.len(), false);
    plan.chunk_size = chunk;
    let mut jobs = 0;
    for i in 0..queries.len() {
        plan.queries[i] = queries[i];
        plan.chunks[i] = div_up(u64::from(lengths[i].max(1)), chunk) as u32;
        jobs += div_up(u64::from(packed[i]), tile) as u32 * plan.chunks[i];
    }
    plan.info[0] = u64::from(jobs);
    plan.info[1] = rows;
    plan.info[3] = u64::from(tile);
    plan.info[14] = u64::from(split);
    let mut integer = 0;
    plan.info[4] = allocate(&mut integer, jobs as usize * 4, 16)?;
    plan.info[5] = allocate(&mut integer, jobs as usize * 4, 16)?;
    plan.info[6] = allocate(&mut integer, jobs as usize * 4, 16)?;
    plan.info[8] = allocate(&mut integer, (queries.len() + 1) * 4, 16)?;
    plan.info[9] = allocate(&mut integer, 4, 1)?;
    if split {
        let partial_rows = div_up(u64::from(jobs) * u64::from(tile), 2) as usize;
        let mut floats = 0;
        plan.info[10] = allocate(
            &mut floats,
            HEADS as usize * partial_rows * HEAD_DIM as usize * 4,
            16,
        )?;
        plan.info[11] = allocate(&mut floats, HEADS as usize * partial_rows * 4, 16)?;
        plan.info[7] = allocate(&mut integer, (rows as usize + 1) * 4, 16)?;
        plan.float_bytes = floats;
    }
    plan.int_bytes = integer;
    Ok(plan)
}
