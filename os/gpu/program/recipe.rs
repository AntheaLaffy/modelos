// SPDX-License-Identifier: MIT
//! Kernel launch recipes carried by an Image as `modelos.recipe`.
//!
//! A frame turns a launch's arguments into a kernel's parameter frame, grid,
//! block and shared size with straight-line integer arithmetic. An entry binds
//! a frame to a program role and its constants. A selector picks the cheapest
//! entry and split count for a shape. A recipe is evaluated while a template
//! is built; replay never evaluates one.
//!
//! The record is little-endian u32 words: the magic, the frame, entry and
//! selector counts, the word offsets of the entries and the selectors, then
//! the three sections and, after the selectors, the stage count and the
//! stages. Every item starts with its own length in words and ends with its name. Registers hold the arguments, the selector's cores and
//! splits, the entry's constants, the frame's constants, then each result.
//!
//! A stage is a graph op's launches: each has a condition and is a kernel (an
//! entry, or a selector's pick), a copy, or a probe of a launch's sizes, over
//! the stage's named inputs and resolved operands. `stage` evaluates one and
//! hands each launch to the caller.
use crate::gpu::{Error, Result};
use super::CopyOperands;

const MAGIC: [u8; 8] = *b"MOSRCP01";
const REGISTERS: usize = 384;
const FRAMES_AT: usize = 7;
/// The largest parameter frame of any recipe.
pub const MAX_PARAMETERS: usize = 2304;
const NONE: u32 = u32::MAX;

/// One evaluated launch.
pub struct Launch<const N: usize = MAX_PARAMETERS> {
    pub parameters: [u8; N],
    pub bytes: usize,
    pub grid: [u32; 3],
    pub block: [u32; 3],
    pub shared: u32,
    pub workspace_bytes: u64,
    pub semaphore_bytes: u64,
}
impl<const N: usize> Launch<N> {
    pub fn bytes(&self) -> &[u8] { &self.parameters[..self.bytes] }
    fn field(&mut self, offset: usize, width: usize, value: i128) {
        self.parameters[offset..offset + width].copy_from_slice(&value.to_le_bytes()[..width]);
    }
}

/// What a stage evaluated to, for the caller to record.
pub enum Step<'a, R = &'a [u8]> {
    Kernel { role: R, parameters: &'a [u8], grid: [u32; 3], block: [u32; 3], shared: u32 },
    Copy { source: u64, destination: u64, bytes: u32 },
}

/// Ordered COPYs from a zero source, then from the initialized destination
/// prefix. A nonempty clear requires a nonempty source; each COPY fits u32.
pub fn zero_copies(source: u64, destination: u64, bytes: u64, source_bytes: u64) -> impl Iterator<Item = CopyOperands> {
    let mut cleared = 0;
    core::iter::from_fn(move || {
        if cleared == bytes {
            return None;
        }
        let n = if cleared == 0 { source_bytes } else { cleared }
            .min(bytes - cleared).min(u32::MAX as u64);
        let copy = CopyOperands {
            source: if cleared == 0 { source } else { destination },
            destination: destination + cleared,
            bytes: n as u32,
        };
        cleared += n;
        Some(copy)
    })
}

pub struct Recipe<'a> {
    frames: alloc::vec::Vec<Record<'a>>,
    entries: alloc::vec::Vec<Record<'a>>,
    selectors: alloc::vec::Vec<Record<'a>>,
    stages: alloc::vec::Vec<Stage<'a>>,
}
struct Record<'a>(&'a [[u8; 4]]);
struct Stage<'a> {
    record: Record<'a>,
    launches: alloc::vec::Vec<Record<'a>>,
    inputs: alloc::vec::Vec<&'a [u8]>,
}
impl<'a> Record<'a> {
    fn word(&self, at: usize) -> u32 { u32::from_le_bytes(self.0[at]) }
    fn value(&self, at: usize) -> i64 {
        (u64::from(self.word(at)) | u64::from(self.word(at + 1)) << 32) as i64
    }
    fn name(&self) -> &'a [u8] {
        let bytes = self.word(1) as usize;
        &self.0[self.0.len() - bytes.div_ceil(4)..].as_flattened()[..bytes]
    }
    fn text(&self, at: usize) -> &'a [u8] {
        &self.0[at + 1..].as_flattened()[..self.word(at) as usize]
    }
    fn run(&self, at: usize, instructions: u32, regs: &mut [i128; REGISTERS]) -> Result<()> {
        for i in 0..instructions as usize {
            let w = at + 5 * i;
            let (op, dst) = (self.word(w), self.word(w + 1) as usize);
            let a = regs[self.word(w + 2) as usize];
            let b = regs[self.word(w + 3) as usize];
            let c = regs[self.word(w + 4) as usize];
            let v = match op {
                0 => a + b,
                1 => a - b,
                2 => a * b,
                3 if b != 0 => -(-a).div_euclid(b),
                4 => a.checked_div(b).ok_or(Error::Invalid)?,
                5 => a.checked_rem(b).ok_or(Error::Invalid)?,
                6 => a.min(b),
                7 => a.max(b),
                8 => a & b,
                9 => i128::from(128 - a.leading_zeros()),
                10 => a << b.clamp(0, 100),
                12 => i128::from(a < b),
                13 => i128::from(a <= b),
                14 => i128::from(a == b),
                15 => {
                    if c != 0 {
                        a
                    } else {
                        b
                    }
                }
                _ => return Err(Error::Invalid),
            };
            regs[dst] = v;
        }
        Ok(())
    }

}
impl<'a> Recipe<'a> {
    /// A scalar ABI layout and its values, evaluated into the same parameter
    /// frame as Image recipes. Widths are the original ABI's scalar alignment.
    pub fn arguments<const N: usize>(fields: impl IntoIterator<Item = (usize, u64)>) -> Launch<N> {
        let mut launch = Launch { parameters: [0; N], bytes: 0, grid: [0; 3],
            block: [0; 3], shared: 0, workspace_bytes: 0, semaphore_bytes: 0 };
        for (width, value) in fields {
            let offset = (launch.bytes + width - 1) & !(width - 1);
            launch.field(offset, width, i128::from(value));
            launch.bytes = offset + width;
        }
        launch
    }
    pub fn parse(bytes: &'a [u8]) -> Result<Self> {
        let (words, rest) = bytes.as_chunks::<4>();
        if !rest.is_empty() || words.len() < FRAMES_AT || bytes[..8] != MAGIC {
            return Err(Error::Invalid);
        }
        let header = Record(words);
        // Each disk record is bounded once here; evaluation borrows its parsed slice.
        let section = |mut at: usize, count: u32, kind: usize| -> Result<(alloc::vec::Vec<Record<'a>>, usize)> {
            words.get(at..).ok_or(Error::Invalid)?;
            let mut records = alloc::vec::Vec::new();
            for _ in 0..count {
                let length = u32::from_le_bytes(*words.get(at).ok_or(Error::Invalid)?) as usize;
                let record = Record(words.get(at..at + length).ok_or(Error::Invalid)?);
                let minimum = [18, 4, 14, 7][kind];
                record.0.get(..minimum).ok_or(Error::Invalid)?;
                let w = |i| record.word(i) as usize;
                let body = match kind {
                    0 => 18 + 2*w(4) + 5*w(5) + 3*w(6) + 2*w(7) + w(8),
                    1 => 4 + 2*w(3),
                    2 => (14 + 2*w(4) + 5*w(5) + w(6)).checked_add(w(3).checked_mul(1 + 2*w(13)).ok_or(Error::Invalid)?).ok_or(Error::Invalid)?,
                    _ => 7 + 2*w(4) + 5*w(5),
                };
                record.0.get(..body.checked_add(if kind == 0 { 0 } else { w(1).div_ceil(4) }).ok_or(Error::Invalid)?).ok_or(Error::Invalid)?;
                records.push(record);
                at += length;
            }
            Ok((records, at))
        };
        let (frames, _) = section(FRAMES_AT, header.word(2), 0)?;
        let (entries, _) = section(header.word(5) as usize, header.word(3), 1)?;
        let (selectors, after) = section(header.word(6) as usize, header.word(4), 2)?;
        let mut stages = alloc::vec::Vec::new();
        if let Some(count) = words.get(after) {
            for record in section(after + 1, u32::from_le_bytes(*count), 3)?.0 {
                let mut at = 7 + 2*record.word(4) as usize + 5*record.word(5) as usize;
                let mut launches = alloc::vec::Vec::new();
                for _ in 0..record.word(6) {
                    let length = u32::from_le_bytes(*record.0.get(at).ok_or(Error::Invalid)?) as usize;
                    let launch = Record(record.0.get(at..at + length).ok_or(Error::Invalid)?);
                    launch.0.get(..8).ok_or(Error::Invalid)?;
                    let role = 8 + 5*launch.word(7) as usize + launch.word(5) as usize + launch.word(6) as usize;
                    let bytes = u32::from_le_bytes(*launch.0.get(role).ok_or(Error::Invalid)?) as usize;
                    launch.0.get(..role + 1 + bytes.div_ceil(4)).ok_or(Error::Invalid)?;
                    launches.push(launch);
                    at += length;
                }
                let mut inputs = alloc::vec::Vec::new();
                for _ in 0..record.word(2) {
                    let bytes = u32::from_le_bytes(*record.0.get(at).ok_or(Error::Invalid)?) as usize;
                    record.0.get(..at + 1 + bytes.div_ceil(4)).ok_or(Error::Invalid)?;
                    inputs.push(record.text(at));
                    at += 1 + bytes.div_ceil(4);
                }
                record.0.get(..at + (record.word(1) as usize).div_ceil(4)).ok_or(Error::Invalid)?;
                stages.push(Stage { record, launches, inputs });
            }
        }
        Ok(Self { frames, entries, selectors, stages })
    }
    fn named(records: &[Record<'_>], name: &[u8]) -> Result<usize> {
        records.iter().position(|record| record.name() == name).ok_or(Error::Missing)
    }
    /// The entry named `name`: the program role its launches run.
    pub fn entry(&self, name: &[u8]) -> Result<u32> {
        Ok(Self::named(&self.entries, name)? as u32)
    }
    pub fn entry_name(&self, index: u32) -> Result<&'a [u8]> {
        Ok(self.entries.get(index as usize).ok_or(Error::Invalid)?.name())
    }

    /// Evaluate directly into a frame sized for the caller's original ABI.
    pub fn launch_frame<const N: usize>(&self, entry: u32, args: &[i64], addresses: &[u64]) -> Result<Launch<N>> {
        let e = self.entries.get(entry as usize).ok_or(Error::Invalid)?;
        let f = &self.frames[e.word(2) as usize];
        let (bytes, arguments, constants, instructions) =
            (f.word(1) as usize, f.word(2) as usize, f.word(4), f.word(5));
        let (fields, slots, requires) = (f.word(6), f.word(7), f.word(8));
        let own = e.word(3);
        if args.len() != arguments || bytes > N {
            return Err(Error::Invalid);
        }
        let mut regs = [0i128; REGISTERS];
        for (i, value) in args.iter().map(|v| i128::from(*v))
            .chain((0..own as usize).map(|i| i128::from(e.value(4 + 2 * i))))
            .chain((0..constants as usize).map(|i| i128::from(f.value(18 + 2 * i))))
            .enumerate() {
            regs[i] = value;
        }
        let mut at = 18 + 2 * constants as usize;
        f.run(at, instructions, &mut regs)?;
        at += 5 * instructions as usize;
        let mut launch = Launch {
            parameters: [0; N],
            bytes,
            grid: [0; 3],
            block: [0; 3],
            shared: 0,
            workspace_bytes: 0,
            semaphore_bytes: 0,
        };
        let seed_at = at + 3 * fields as usize + 2 * slots as usize + requires as usize;
        let seed = f.0[seed_at..].as_flattened();
        launch.parameters[..seed.len()].copy_from_slice(seed);
        for _ in 0..fields {
            let (offset, width, source) = (f.word(at) as usize, (f.word(at + 1) & 0xff) as usize, regs[f.word(at + 2) as usize]);
            launch.field(offset, width, source);
            at += 3;
        }
        for _ in 0..slots {
            let (operand, offset) = (f.word(at) as usize, f.word(at + 1) as usize);
            let address = *addresses.get(operand).ok_or(Error::Invalid)?;
            launch.field(offset, 8, i128::from(address));
            at += 2;
        }
        let value = |index: u32| -> Result<u32> { u32::try_from(regs[index as usize]).map_err(|_| Error::Bounds) };
        for i in 0..3 {
            launch.grid[i] = value(f.word(9 + i))?;
            launch.block[i] = value(f.word(12 + i))?;
        }
        launch.shared = value(f.word(15))?;
        for (slot, field) in [(16, &mut launch.workspace_bytes), (17, &mut launch.semaphore_bytes)] {
            let index = f.word(slot);
            if index != NONE {
                *field = u64::try_from(regs[index as usize]).map_err(|_| Error::Bounds)?;
            }
        }
        Ok(launch)
    }

    /// Evaluate stage `name`: `input` names each value it declares, `operands`
    /// are the resolved addresses of the graph stage, `cores` the device's
    /// compute units. Each launch whose condition holds goes to `emit`.
    pub fn stage(
        &self,
        name: &[u8],
        cores: u32,
        input: impl Fn(&[u8]) -> Result<i64>,
        operands: &[u64],
        emit: &mut impl FnMut(Step<'_>, &mut dyn Iterator<Item = usize>) -> Result<()>,
    ) -> Result<()> {
        let stage = self.stages.iter().find(|stage| stage.record.name() == name).ok_or(Error::Missing)?;
        let s = &stage.record;
        let (inputs, count, constants, instructions) =
            (s.word(2) as usize, s.word(3) as usize, s.word(4) as usize, s.word(5));
        if operands.len() != count || inputs + count + constants > REGISTERS {
            return Err(Error::Invalid);
        }
        let constants_at = 7;
        let program = constants_at + 2 * constants;
        let mut regs = [0i128; REGISTERS];
        for (reg, name) in regs.iter_mut().zip(&stage.inputs) {
            *reg = i128::from(input(name)?);
        }
        for (i, address) in operands.iter().enumerate() {
            regs[inputs + i] = i128::from(*address);
        }
        for i in 0..constants {
            regs[inputs + count + i] = i128::from(s.value(constants_at + 2 * i));
        }
        s.run(program, instructions, &mut regs)?;
        for launch in &stage.launches {
            let (kind, when, a, b) = (launch.word(1), launch.word(2), launch.word(3), launch.word(4));
            let (n_args, n_addresses, n_instructions) = (launch.word(5) as usize, launch.word(6) as usize, launch.word(7));
            // The launch's own instructions may read what an earlier probe left.
            launch.run(8, n_instructions, &mut regs)?;
            let first = 8 + 5 * n_instructions as usize;
            let role = first + n_args + n_addresses;
            if regs[when as usize] == 0 {
                continue;
            }
            let (mut args, mut addresses) = ([0i64; 32], [0u64; 24]);
            if n_args > args.len() || n_addresses > addresses.len() {
                return Err(Error::Invalid);
            }
            for (i, arg) in args.iter_mut().take(n_args).enumerate() {
                *arg = i64::try_from(regs[launch.word(first + i) as usize]).map_err(|_| Error::Bounds)?;
            }
            for (i, address) in addresses.iter_mut().take(n_addresses).enumerate() {
                *address = u64::try_from(regs[launch.word(first + n_args + i) as usize]).map_err(|_| Error::Bounds)?;
            }
            let (args, addresses) = (&args[..n_args], &addresses[..n_addresses]);
            match kind {
                // A kernel of the entry in register `a`, run as the launch's role or the entry's name.
                0 | 3 => {
                    let entry = u32::try_from(regs[a as usize]).map_err(|_| Error::Bounds)?;
                    let given = launch.text(role);
                    let launch = self.launch_frame::<MAX_PARAMETERS>(entry, args, addresses)?;
                    if kind == 3 {
                        // A probe records nothing: it leaves the sizes the launch asks for in registers b and b + 1.
                        regs.get_mut(b as usize..b as usize + 2).ok_or(Error::Invalid)?.copy_from_slice(&[i128::from(launch.workspace_bytes), i128::from(launch.semaphore_bytes)]);
                        continue;
                    }
                    let f = &self.frames[self.entries[entry as usize].word(2) as usize];
                    let at = 18 + 2*f.word(4) as usize + 5*f.word(5) as usize + 3*f.word(6) as usize;
                    let mut pointers = (0..f.word(7) as usize).map(|i| f.word(at + 2*i + 1) as usize);
                    emit(Step::Kernel { role: if given.is_empty() { self.entry_name(entry)? } else { given }, parameters: &launch.parameters[..launch.bytes], grid: launch.grid, block: launch.block, shared: launch.shared }, &mut pointers)?;
                }
                // The selector `a` over the arguments and the device's cores: its entry in register b, its splits in b + 1.
                1 => {
                    let (entry, splits) = self.rank(self.selectors.get(a as usize).ok_or(Error::Invalid)?, args, cores)?;
                    regs.get_mut(b as usize..b as usize + 2).ok_or(Error::Invalid)?.copy_from_slice(&[i128::from(entry), i128::from(splits)]);
                }
                2 if args.len() == 1 && addresses.len() == 2 => {
                    let [source, destination, bytes] = [addresses[0], addresses[1], u64::from(u32::try_from(args[0]).map_err(|_| Error::Bounds)?)];
                    emit(Step::Copy { source, destination, bytes: bytes as u32 }, &mut core::iter::empty())?;
                }
                6 if args.len() == 2 && addresses.len() == 2 => {
                    let (source, destination) = (addresses[0], addresses[1]);
                    let bytes = u64::try_from(args[0]).map_err(|_| Error::Bounds)?;
                    let source_bytes = u64::try_from(args[1]).map_err(|_| Error::Bounds)?;
                    if bytes != 0 && source_bytes == 0 { return Err(Error::Invalid); }
                    for CopyOperands { source, destination, bytes } in zero_copies(source, destination, bytes, source_bytes) {
                        emit(Step::Copy { source, destination, bytes }, &mut core::iter::empty())?;
                    }
                }
                _ => return Err(Error::Invalid),
            }
        }
        Ok(())
    }

    /// The `(entry, splits)` of selector `name` with the lowest key for `args`
    /// on a device with `cores` compute units. A split count the library
    /// would not use is skipped.
    pub fn select(&self, name: &[u8], args: &[i64], cores: u32) -> Result<(u32, u32)> {
        self.rank(&self.selectors[Self::named(&self.selectors, name)?], args, cores)
    }
    fn rank(&self, s: &Record<'_>, args: &[i64], cores: u32) -> Result<(u32, u32)> {
        let (arguments, candidates, constants, instructions, requires) =
            (s.word(2) as usize, s.word(3), s.word(4) as usize, s.word(5), s.word(6) as usize);
        let (limit, skip) = (s.word(7), s.word(8));
        let keys = [s.word(9), s.word(10), s.word(11), s.word(12)];
        let own = s.word(13) as usize;
        let constants_at = 14;
        let program = constants_at + 2 * constants;
        let requires_at = program + 5 * instructions as usize;
        let first = requires_at + requires;
        if args.len() != arguments {
            return Err(Error::Invalid);
        }
        let mut regs = [0i128; REGISTERS];
        let load = |regs: &mut [i128; REGISTERS], candidate: usize, splits: u32| -> Result<()> {
            for (i, arg) in args.iter().enumerate() {
                regs[i] = i128::from(*arg);
            }
            regs[arguments] = i128::from(cores);
            regs[arguments + 1] = i128::from(splits);
            for i in 0..own {
                regs[arguments + 2 + i] = i128::from(s.value(candidate + 1 + 2 * i));
            }
            for i in 0..constants {
                regs[arguments + 2 + own + i] = i128::from(s.value(constants_at + 2 * i));
            }
            s.run(program, instructions, regs)
        };
        load(&mut regs, first, 1)?;
        for i in 0..requires {
            if regs[s.word(requires_at + i) as usize] == 0 {
                return Err(Error::Bounds);
            }
        }
        let limit = u32::try_from(regs[limit as usize]).map_err(|_| Error::Bounds)?;
        let mut best: Option<([i128; 4], u32, u32)> = None;
        let mut at = first;
        for _ in 0..candidates {
            for splits in 1..=limit {
                load(&mut regs, at, splits)?;
                if regs[skip as usize] != 0 {
                    continue;
                }
                let mut key = [0; 4];
                for (slot, index) in keys.iter().enumerate() {
                    key[slot] = regs[*index as usize];
                }
                if best.as_ref().is_none_or(|(old, _, _)| key < *old) {
                    best = Some((key, s.word(at), splits));
                }
            }
            at += 1 + 2 * own;
        }
        best.map(|(_, entry, splits)| (entry, splits)).ok_or(Error::Unsupported)
    }
}

#[cfg(test)]
mod tests;
