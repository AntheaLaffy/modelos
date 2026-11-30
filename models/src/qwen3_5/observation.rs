// SPDX-License-Identifier: MIT
//! Optional diagnostic copies, retained by the original scratch/Step owner.
//! Normal builds reserve no observation bytes and emit none of these copies.
use super::image::Schema;
use modelos_core::gpu::{Error, Result};

pub const FIRST: usize = 9;
pub const ATTENTION_VIEWS: usize = 9;
#[derive(Clone, Copy)]
pub struct Geometry {
    pub layers: u32,
    pub hidden: u32,
    pub intermediate: u32,
    pub packed: u32,
    pub gates: u32,
    pub value: u32,
    pub query: u32,
    pub key: u32,
    pub chunk: u32,
}
impl Geometry {
    pub fn of(schema: &Schema<'_>) -> Result<Self> {
        let f = schema.facts();
        let [kh, vh, kd, vd, _] = schema.linear_geometry()?;
        Ok(Self {
            layers: f.layers,
            hidden: f.hidden,
            intermediate: f.intermediate,
            packed: 2
                * (kh.checked_mul(kd).ok_or(Error::Bounds)?
                    + vh.checked_mul(vd).ok_or(Error::Bounds)?),
            gates: 2 * vh,
            value: vh.checked_mul(vd).ok_or(Error::Bounds)?,
            query: f.query_heads.checked_mul(f.head_dim).ok_or(Error::Bounds)?,
            key: f.kv_heads.checked_mul(f.head_dim).ok_or(Error::Bounds)?,
            chunk: schema.compiled()?.prefill(schema)?.1.chunk,
        })
    }
    pub fn attention_start(&self) -> usize {
        FIRST + self.layers as usize * 2
    }
    pub fn count(&self) -> usize {
        self.attention_start() + if self.layers > 3 { ATTENTION_VIEWS } else { 0 }
    }
    pub fn view(&self, index: usize) -> Result<(u64, u64)> {
        if index >= self.count() {
            return Err(Error::Bounds);
        }
        let mut offset = 0u64;
        for i in 0..=index {
            let columns = if i >= self.attention_start() {
                match i - self.attention_start() {
                    1 => 2 * (self.query + self.key),
                    2 | 3 | 4 => self.query,
                    7 => 2 * self.intermediate,
                    8 => self.intermediate,
                    _ => self.hidden,
                }
            } else {
                match i {
                    4 => self.packed,
                    5 => self.gates,
                    6 | 7 => self.value,
                    8 => 2 * self.intermediate,
                    _ => self.hidden,
                }
            };
            let bytes = columns as u64 * 2;
            offset = offset.checked_add(255).ok_or(Error::Bounds)? & !255;
            if i == index {
                return Ok((offset, bytes));
            }
            offset = offset.checked_add(bytes).ok_or(Error::Bounds)?;
        }
        Err(Error::Bounds)
    }
    fn prefix_bytes(&self) -> Result<u64> {
        let (at, n) = self.view(self.count() - 1)?;
        Ok((at + n + 255) & !255)
    }
    pub fn bytes(&self) -> Result<u64> {
        let (at, n) = self.prefill_view(PREFILL_VIEWS - 1)?;
        at.checked_add(n).ok_or(Error::Bounds)
    }
    /// Two actual sequences' last64 tokens, not two flattened batch rows.
    /// This fixed diagnostic tail never owns a Mapping or Request state.
    fn prefill_view(&self, index: usize) -> Result<(u64, u64)> {
        let values = self.value.checked_mul(2).ok_or(Error::Bounds)?;
        if index >= PREFILL_VIEWS || self.gates % 2 != 0 || self.packed < values || self.chunk == 0
        {
            return Err(Error::Bounds);
        }
        let keys = (self.packed - values) / 2;
        let heads = self.gates / 2;
        let mut at = self.prefix_bytes()?;
        for i in 0..=index {
            let (columns, width) = match i {
                0 => (self.hidden, 2),
                1 => (self.packed, 2),
                2 => (self.gates, 2),
                3 => (self.packed - self.value, 2),
                4 | 5 => (keys, 2),
                6..=8 => (heads, 4),
                9 => (heads.checked_mul(self.chunk).ok_or(Error::Bounds)?, 2),
                _ => (self.value, 2),
            };
            let n = u64::from(columns)
                .checked_mul(width)
                .and_then(|n| n.checked_mul(PREFILL_ROWS as u64 * 2))
                .ok_or(Error::Bounds)?;
            if i == index {
                return Ok((at, n));
            }
            at = at
                .checked_add(n)
                .and_then(|v| v.checked_add(255))
                .ok_or(Error::Bounds)?
                & !255;
        }
        Err(Error::Bounds)
    }
}
pub const PREFILL_ROWS: u32 = 64;
pub const PREFILL_VIEWS: usize = 14;
/// (sequence, first flattened token row, rows). Keep distinct sequences when
/// available. The full Work still supplies absolute position and state slot.
#[cfg(any(test, modelos_observe_stages))]
fn prefill_windows(plan: &super::prompt_tables::Plan) -> Result<[(u32, u32, u32); 2]> {
    let n = plan.shape().sequences;
    let first = if n > 2 { 1 } else { 0 };
    let mut result = [(0, 0, 0); 2];
    for (i, sequence) in [first, n - 1].into_iter().enumerate() {
        if i == 1 && sequence == first {
            continue;
        }
        let count = plan.request(sequence)?.tokens.min(PREFILL_ROWS);
        let end = plan
            .last_row(sequence)?
            .checked_add(1)
            .ok_or(Error::Bounds)?;
        result[i] = (sequence, end - count, count);
    }
    Ok(result)
}

#[cfg(modelos_observe_stages)]
#[used]
#[no_mangle]
pub static MODELOS_QWEN35_STAGE_OBSERVATION: u8 = 1;
#[cfg(modelos_observe_stages)]
#[used]
#[no_mangle]
pub static MODELOS_QWEN35_ATTENTION_OBSERVATION: u8 = 1;
#[cfg(modelos_observe_stages)]
#[used]
#[no_mangle]
pub static MODELOS_QWEN35_GDN_PREFILL_OBSERVATION: u8 = 1;

#[cfg(modelos_observe_stages)]
pub(super) fn copy_prefill(
    s: &super::layers::Scratch<'_>,
    schema: &Schema<'_>,
    plan: &super::prompt_tables::Plan,
    index: usize,
    buffer: super::workspace::Buffer,
    sink: &mut impl FnMut(super::commands::Command<'_>) -> Result<()>,
) -> Result<()> {
    let _ = unsafe { core::ptr::read_volatile(&MODELOS_QWEN35_GDN_PREFILL_OBSERVATION) };
    let (at, n) = Geometry::of(schema)?.prefill_view(index)?;
    let source = s.get(buffer)?;
    let destination = s.get(super::workspace::Buffer::Observation)?;
    let stride = source.bytes() / s.rows() as u64;
    let row = n / (2 * PREFILL_ROWS as u64);
    if row != stride
        || at
            .checked_add(n)
            .is_none_or(|end| end > destination.bytes())
    {
        return Err(Error::Bounds);
    }
    for (i, (_, start, count)) in prefill_windows(plan)?.into_iter().enumerate() {
        if count != 0 {
            if start.checked_add(count).is_none_or(|end| end > s.rows()) {
                return Err(Error::Bounds);
            }
            sink(super::commands::Command::Copy {
                source: source.address() + start as u64 * stride,
                destination: destination.address() + at + i as u64 * PREFILL_ROWS as u64 * row,
                bytes: u32::try_from(count as u64 * row).map_err(|_| Error::Bounds)?,
            })?;
        }
    }
    Ok(())
}

#[cfg(modelos_observe_stages)]
pub(super) fn copy(
    s: &super::layers::Scratch<'_>,
    schema: &Schema<'_>,
    index: usize,
    buffer: super::workspace::Buffer,
    row: u32,
    sink: &mut impl FnMut(super::commands::Command<'_>) -> Result<()>,
) -> Result<()> {
    let (at, bytes) = Geometry::of(schema)?.view(index)?;
    let source = s.get(buffer)?;
    let destination = s.get(super::workspace::Buffer::Observation)?;
    // Packed reserves the maximum of the GDN and attention widths. Each
    // original projection still writes its own contiguous row width; the
    // arena's capacity is not that operation's leading dimension.
    let offset = u64::from(row).checked_mul(bytes).ok_or(Error::Bounds)?;
    if row >= s.rows()
        || offset
            .checked_add(bytes)
            .is_none_or(|end| end > source.bytes())
        || at + bytes > destination.bytes()
    {
        return Err(Error::Bounds);
    }
    sink(super::commands::Command::Copy {
        source: source.address() + offset,
        destination: destination.address() + at,
        bytes: u32::try_from(bytes).map_err(|_| Error::Bounds)?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn fixed_tail_views_do_not_overlap_and_cover_the_same_geometry() {
        let g = Geometry {
            layers: 64,
            hidden: 5120,
            intermediate: 17408,
            packed: 16384,
            gates: 96,
            value: 6144,
            query: 6144,
            key: 1024,
            chunk: 64,
        };
        let mut end = 0;
        for i in 0..g.count() {
            let (at, n) = g.view(i).unwrap();
            assert!(at >= end);
            assert_eq!(at % 256, 0);
            end = at + n;
        }
        assert_eq!(g.attention_start(), 137);
        assert_eq!(g.count(), 146);
        assert_eq!(g.view(4).unwrap().1, 32768);
        assert_eq!(g.view(5).unwrap().1, 192);
        assert_eq!(g.view(136).unwrap().1, 10240);
        assert_eq!(g.view(138).unwrap().1, 28672);
        assert_eq!(g.view(139).unwrap().1, 12288);
        assert_eq!(g.view(144).unwrap().1, 69632);
        assert_eq!(g.view(145).unwrap().1, 34816);
        assert_eq!(g.prefix_bytes().unwrap(), 1679616);
        for i in 0..PREFILL_VIEWS {
            let (at, n) = g.prefill_view(i).unwrap();
            assert!(at >= end);
            assert_eq!(at % 256, 0);
            end = at + n;
        }
        assert_eq!(g.bytes().unwrap(), end);
        assert!(g.bytes().unwrap() >= end);
        assert!(g.view(146).is_err());
    }
    #[test]
    fn prefill_samples_follow_two_sequences_in_a_mixed_continuation() {
        use super::super::prompt_tables::{Plan, Request};
        let p = Plan::new(
            &[
                Request {
                    slot: 7,
                    tokens: 1,
                    has_initial: true,
                },
                Request {
                    slot: 3,
                    tokens: 61,
                    has_initial: true,
                },
                Request {
                    slot: 12,
                    tokens: 61,
                    has_initial: true,
                },
            ],
            64,
            19,
            2048,
        )
        .unwrap();
        assert_eq!(prefill_windows(&p).unwrap(), [(1, 1, 61), (2, 62, 61)]);
        let p = Plan::new(
            &[Request {
                slot: 3,
                tokens: 125,
                has_initial: false,
            }],
            64,
            19,
            2048,
        )
        .unwrap();
        assert_eq!(prefill_windows(&p).unwrap(), [(0, 61, 64), (0, 0, 0)]);
    }
}
