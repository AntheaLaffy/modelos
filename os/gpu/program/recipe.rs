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
//! the three sections. Every item starts with its own length in words and ends
//! with its name. Registers hold the arguments, the selector's cores and
//! splits, the entry's constants, the frame's constants, then each result.
use crate::gpu::{Error, Result};

const MAGIC: [u8; 8] = *b"MOSRCP01";
const REGISTERS: usize = 192;
const FRAMES_AT: usize = 7;
/// The largest parameter frame of any recipe.
pub const MAX_PARAMETERS: usize = 1064;
const NONE: u32 = u32::MAX;

/// One evaluated launch.
pub struct Launch {
    pub parameters: [u8; MAX_PARAMETERS],
    pub bytes: usize,
    pub grid: [u32; 3],
    pub block: [u32; 3],
    pub shared: u32,
    pub workspace_bytes: u64,
    pub semaphore_bytes: u64,
}

#[derive(Clone, Copy)]
pub struct Recipe<'a> {
    words: &'a [[u8; 4]],
}

fn register(regs: &[i128; REGISTERS], index: u32) -> Result<i128> {
    regs.get(index as usize).copied().ok_or(Error::Invalid)
}

impl<'a> Recipe<'a> {
    pub fn parse(bytes: &'a [u8]) -> Result<Self> {
        let (words, rest) = bytes.as_chunks::<4>();
        if !rest.is_empty() || words.len() < FRAMES_AT || bytes[..8] != MAGIC {
            return Err(Error::Invalid);
        }
        Ok(Self { words })
    }
    fn word(&self, at: usize) -> Result<u32> {
        self.words.get(at).map(|word| u32::from_le_bytes(*word)).ok_or(Error::Invalid)
    }
    fn value(&self, at: usize) -> Result<i64> {
        Ok((u64::from(self.word(at)?) | u64::from(self.word(at + 1)?) << 32) as i64)
    }
    /// The word offset of item `index` of a section of `count` items at `start`.
    fn item(&self, start: usize, count: u32, index: u32) -> Result<usize> {
        if index >= count {
            return Err(Error::Invalid);
        }
        let mut at = start;
        for _ in 0..index {
            at += self.word(at)? as usize;
        }
        Ok(at)
    }
    fn entry_at(&self, index: u32) -> Result<usize> {
        self.item(self.word(5)? as usize, self.word(3)?, index)
    }
    fn name_at(&self, at: usize) -> Result<&'a [u8]> {
        let bytes = self.word(at + 1)? as usize;
        let end = at + self.word(at)? as usize;
        let words = self.words.get(end.checked_sub(bytes.div_ceil(4)).ok_or(Error::Invalid)?..end).ok_or(Error::Invalid)?;
        words.as_flattened().get(..bytes).ok_or(Error::Invalid)
    }
    /// The index and word offset of the item named `name` in the section of `count` items at `start`.
    fn named(&self, start: usize, count: u32, name: &[u8]) -> Result<(u32, usize)> {
        let mut at = start;
        for index in 0..count {
            if self.name_at(at)? == name {
                return Ok((index, at));
            }
            at += self.word(at)? as usize;
        }
        Err(Error::Missing)
    }
    /// The entry named `name`: the program role its launches run.
    pub fn entry(&self, name: &[u8]) -> Result<u32> {
        Ok(self.named(self.word(5)? as usize, self.word(3)?, name)?.0)
    }
    pub fn entry_name(&self, index: u32) -> Result<&'a [u8]> {
        self.name_at(self.entry_at(index)?)
    }

    fn run(&self, at: usize, instructions: u32, regs: &mut [i128; REGISTERS]) -> Result<()> {
        for i in 0..instructions as usize {
            let w = at + 5 * i;
            let (op, dst) = (self.word(w)?, self.word(w + 1)? as usize);
            let a = register(regs, self.word(w + 2)?)?;
            let b = register(regs, self.word(w + 3)?)?;
            let c = register(regs, self.word(w + 4)?)?;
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
            *regs.get_mut(dst).ok_or(Error::Invalid)? = v;
        }
        Ok(())
    }

    /// Evaluate entry `entry` for `args` and write each address of `addresses`
    /// at the offsets its frame names.
    pub fn launch(&self, entry: u32, args: &[i64], addresses: &[u64]) -> Result<Launch> {
        let e = self.entry_at(entry)?;
        let f = self.item(FRAMES_AT, self.word(2)?, self.word(e + 2)?)?;
        let (bytes, arguments, constants, instructions) =
            (self.word(f + 1)? as usize, self.word(f + 2)? as usize, self.word(f + 4)?, self.word(f + 5)?);
        let (fields, slots, requires) = (self.word(f + 6)?, self.word(f + 7)?, self.word(f + 8)?);
        let own = self.word(e + 3)?;
        if args.len() != arguments || bytes > MAX_PARAMETERS || self.word(f + 3)? != own {
            return Err(Error::Invalid);
        }
        let mut regs = [0i128; REGISTERS];
        for (i, arg) in args.iter().enumerate() {
            regs[i] = i128::from(*arg);
        }
        let mut next = arguments;
        for i in 0..own as usize {
            regs[next + i] = i128::from(self.value(e + 4 + 2 * i)?);
        }
        next += own as usize;
        let mut at = f + 18;
        for i in 0..constants as usize {
            *regs.get_mut(next + i).ok_or(Error::Invalid)? = i128::from(self.value(at + 2 * i)?);
        }
        at += 2 * constants as usize;
        self.run(at, instructions, &mut regs)?;
        at += 5 * instructions as usize;
        let mut launch = Launch {
            parameters: [0; MAX_PARAMETERS],
            bytes,
            grid: [0; 3],
            block: [0; 3],
            shared: 0,
            workspace_bytes: 0,
            semaphore_bytes: 0,
        };
        for _ in 0..fields {
            let (offset, kind, source) = (self.word(at)? as usize, self.word(at + 1)?, register(&regs, self.word(at + 2)?)?);
            let (width, signed) = ((kind & 0xff) as usize, kind >> 8 != 0);
            let bits = 8 * width as u32;
            let (low, high) = if signed {
                (-(1i128 << (bits - 1)), (1i128 << (bits - 1)) - 1)
            } else {
                (0, (1i128 << bits) - 1)
            };
            if source < low || source > high {
                return Err(Error::Bounds);
            }
            launch.parameters.get_mut(offset..offset + width).ok_or(Error::Invalid)?.copy_from_slice(&source.to_le_bytes()[..width]);
            at += 3;
        }
        for _ in 0..slots {
            let (operand, offset) = (self.word(at)? as usize, self.word(at + 1)? as usize);
            let address = addresses.get(operand).ok_or(Error::Invalid)?;
            launch.parameters.get_mut(offset..offset + 8).ok_or(Error::Invalid)?.copy_from_slice(&address.to_le_bytes());
            at += 2;
        }
        for i in 0..requires as usize {
            if register(&regs, self.word(at + i)?)? == 0 {
                return Err(Error::Bounds);
            }
        }
        let value = |index: u32| -> Result<u32> { u32::try_from(register(&regs, index)?).map_err(|_| Error::Bounds) };
        for i in 0..3 {
            launch.grid[i] = value(self.word(f + 9 + i)?)?;
            launch.block[i] = value(self.word(f + 12 + i)?)?;
        }
        launch.shared = value(self.word(f + 15)?)?;
        for (slot, field) in [(16, &mut launch.workspace_bytes), (17, &mut launch.semaphore_bytes)] {
            let index = self.word(f + slot)?;
            if index != NONE {
                *field = u64::try_from(register(&regs, index)?).map_err(|_| Error::Bounds)?;
            }
        }
        Ok(launch)
    }

    /// The `(entry, splits)` of selector `name` with the lowest key for `args`
    /// on a device with `cores` compute units. A split count the library
    /// would not use is skipped.
    pub fn select(&self, name: &[u8], args: &[i64], cores: u32) -> Result<(u32, u32)> {
        self.rank(self.named(self.word(6)? as usize, self.word(4)?, name)?.1, args, cores)
    }
    fn rank(&self, s: usize, args: &[i64], cores: u32) -> Result<(u32, u32)> {
        let (arguments, candidates, constants, instructions, requires) =
            (self.word(s + 2)? as usize, self.word(s + 3)?, self.word(s + 4)? as usize, self.word(s + 5)?, self.word(s + 6)? as usize);
        let (limit, skip) = (self.word(s + 7)?, self.word(s + 8)?);
        let keys = [self.word(s + 9)?, self.word(s + 10)?, self.word(s + 11)?, self.word(s + 12)?];
        let own = self.word(s + 13)? as usize;
        let constants_at = s + 14;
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
                regs[arguments + 2 + i] = i128::from(self.value(candidate + 1 + 2 * i)?);
            }
            for i in 0..constants {
                regs[arguments + 2 + own + i] = i128::from(self.value(constants_at + 2 * i)?);
            }
            self.run(program, instructions, regs)
        };
        load(&mut regs, first, 1)?;
        for i in 0..requires {
            if register(&regs, self.word(requires_at + i)?)? == 0 {
                return Err(Error::Bounds);
            }
        }
        let limit = u32::try_from(register(&regs, limit)?).map_err(|_| Error::Bounds)?;
        let mut best: Option<([i128; 4], u32, u32)> = None;
        let mut at = first;
        for _ in 0..candidates {
            for splits in 1..=limit {
                load(&mut regs, at, splits)?;
                if register(&regs, skip)? != 0 {
                    continue;
                }
                let mut key = [0; 4];
                for (slot, index) in keys.iter().enumerate() {
                    key[slot] = register(&regs, *index)?;
                }
                if best.as_ref().is_none_or(|(old, _, _)| key < *old) {
                    best = Some((key, self.word(at)?, splits));
                }
            }
            at += 1 + 2 * own;
        }
        best.map(|(_, entry, splits)| (entry, splits)).ok_or(Error::Unsupported)
    }
}

#[cfg(test)]
mod tests;
