// SPDX-License-Identifier: MIT
//! Qwen BF16 KV projection from an actual private reservation. This codec
//! describes bytes only; the Engine retains its producing Step and drives the
//! original copy/MMU device. A layout is neither a snapshot nor a cache hit.
use super::native::model::Layer;
use modelos_core::memory::state::transfer::MappedRange;
use modelos_core::{
    gpu::page_tables::Mapping,
    memory::KvReservation,
    memory::Region,
    memory::SchemaWorkspace,
    memory::Version,
    model::runtime::{CheckpointLayout, StateCopy},
    Error, Result,
};

const SCHEMA_BYTES: usize = 32;
const MAGIC: [u8; 8] = *b"QWKV\0\0\0\x01";
/// A borrowed exact K/V selection. The reservation and original Mapping stay
/// pinned while this view exists; callers retain them after encoding through
/// every accepted transfer, including cancellation and uncertain completion.
pub struct KvCheckpoint<'a> {
    range: MappedRange<'a>,
    layers: &'a [Layer],
    reservation: &'a KvReservation,
    row_bytes: u64,
    layout: CheckpointLayout,
}
impl<'a> KvCheckpoint<'a> {
    /// Build from model-supplied layer addresses and the SAME Object's actual
    /// reservation. Save reads only committed inputs with no pending writer;
    /// restore projects into a fresh target and leaves its Version untouched.
    pub fn new(
        range: MappedRange<'a>,
        layers: &'a [Layer],
        kv_heads: u32,
        head_dim: u32,
        reservation: &'a KvReservation,
        copy: StateCopy,
        prompt: &[u32],
    ) -> Result<Self> {
        if layers.is_empty()
            || layers.len() > u32::MAX as usize
            || kv_heads == 0
            || head_dim == 0
            || range.mapping().object() != reservation.object()
            || reservation.writer().is_some()
        {
            return Err(Error::State);
        }
        let current = reservation.version();
        current.checkpoint().map_err(|_| Error::Invalid)?;
        let version = match copy {
            StateCopy::Save => current,
            StateCopy::SavePrefix(tokens) => {
                let n = tokens as usize;
                if tokens == 0 || u64::from(tokens) > current.position || n > prompt.len() {
                    return Err(Error::Invalid);
                }
                Version {
                    position: u64::from(tokens),
                    history: [
                        if n < 2 { -1 } else { prompt[n - 2] as i32 },
                        prompt[n - 1] as i32,
                    ],
                    ..current
                }
            }
            StateCopy::Restore(saved) => restored(current, saved)?,
        };
        let n = usize::try_from(version.position).map_err(|_| Error::Capacity)?;
        if n == 0 || !history_matches(&version, prompt) {
            return Err(Error::Invalid);
        }
        let tokens = u32::try_from(version.position).map_err(|_| Error::Capacity)?;
        if tokens == 0 || tokens > reservation.capacity() {
            return Err(Error::Invalid);
        }
        let row_bytes = u64::from(kv_heads)
            .checked_mul(u64::from(head_dim))
            .and_then(|n| n.checked_mul(2))
            .ok_or(Error::Capacity)?;
        // BF16 pairs are the selected original kernels' storage contract.
        if row_bytes & 3 != 0 {
            return Err(Error::Invalid);
        }
        let regions = u32::try_from(layers.len())
            .ok()
            .and_then(|n| n.checked_mul(2))
            .ok_or(Error::Capacity)?;
        let payload = u64::from(tokens)
            .checked_mul(row_bytes)
            .and_then(|n| n.checked_mul(u64::from(regions)))
            .ok_or(Error::Capacity)?;
        let space = workspace(SCHEMA_BYTES, regions, payload)?;
        let view = Self {
            range,
            layers,
            reservation,
            row_bytes,
            layout: CheckpointLayout {
                version,
                frozen: current,
                schema_bytes: SCHEMA_BYTES,
                space,
            },
        };
        // Validate every address and every pair before writing caller storage.
        for i in 0..regions as usize {
            let region = view.region(i)?;
            for old in 0..i {
                let old = view.region(old)?;
                if region.address < old.address + old.bytes
                    && old.address < region.address + region.bytes
                {
                    return Err(Error::Invalid);
                }
            }
        }
        Ok(view)
    }
    /// Exact model metadata; nothing is allocated, mapped or published here.
    pub fn layout(&self) -> CheckpointLayout {
        self.layout
    }
    fn region(&self, index: usize) -> Result<Region> {
        let layer = self.layers.get(index / 2).ok_or(Error::Invalid)?;
        let base = if index % 2 == 0 { layer.k } else { layer.v };
        let first = self.reservation.slot(0).map_err(|_| Error::Invalid)?;
        let offset = u64::from(first)
            .checked_mul(self.row_bytes)
            .ok_or(Error::Capacity)?;
        let bytes = self
            .layout
            .version
            .position
            .checked_mul(self.row_bytes)
            .ok_or(Error::Capacity)?;
        let address = base.checked_add(offset).ok_or(Error::Capacity)?;
        let end = address.checked_add(bytes).ok_or(Error::Capacity)?;
        if base < self.range.address()
            || address < self.range.address()
            || end
                > self
                    .range
                    .address()
                    .checked_add(self.range.bytes())
                    .ok_or(Error::Capacity)?
        {
            return Err(Error::Invalid);
        }
        Ok(Region {
            address,
            bytes,
            offset: (index as u64).checked_mul(bytes).ok_or(Error::Capacity)?,
            mirror: 0,
            role: (index % 2 + 1) as u32,
            layer: (index / 2) as u32,
        })
    }
    /// Write opaque, address-independent schema and the selected save/restore
    /// ranges. A short buffer changes neither schema nor any Region.
    pub fn encode(&self, schema: &mut [u8], regions: &mut [Region]) -> Result<CheckpointLayout> {
        let count = self.layout.space.region_capacity as usize;
        if schema.len() < SCHEMA_BYTES || regions.len() < count {
            return Err(Error::Capacity);
        }
        let mut header = [0u8; SCHEMA_BYTES];
        header[..8].copy_from_slice(&MAGIC);
        header[8..12].copy_from_slice(&(self.layers.len() as u32).to_le_bytes());
        header[12..16].copy_from_slice(
            &u32::try_from(self.row_bytes)
                .map_err(|_| Error::Capacity)?
                .to_le_bytes(),
        );
        header[16..24].copy_from_slice(&self.layout.version.position.to_le_bytes());
        header[24..32].copy_from_slice(&self.layout.space.payload_bytes.to_le_bytes());
        // The constructor checked the entire selection and the immutable
        // reservation cannot move while borrowed here.
        for (index, target) in regions[..count].iter_mut().enumerate() {
            *target = self.region(index)?;
        }
        schema[..SCHEMA_BYTES].copy_from_slice(&header);
        Ok(self.layout)
    }
}
/// Restore targets a fresh reservation and rebinds a saved, checkpointable Version.
pub(crate) fn restored(current: Version, saved: Version) -> Result<Version> {
    if current.position != 0 {
        return Err(Error::State);
    }
    saved.checkpoint().map_err(|_| Error::Invalid)?;
    Ok(saved)
}
/// The Version's position and last two tokens must be a prefix of `prompt`.
pub(crate) fn history_matches(version: &Version, prompt: &[u32]) -> bool {
    let n = version.position as usize;
    n <= prompt.len()
        && version.history[1] == prompt[n - 1] as i32
        && version.history[0] == (if n < 2 { -1 } else { prompt[n - 2] as i32 })
}
/// Metadata bytes, then one Region per selected range, as the Engine sizes them.
pub(crate) fn workspace(schema_bytes: usize, regions: u32, payload: u64) -> Result<SchemaWorkspace> {
    let schema_bytes = schema_bytes as u64;
    Ok(SchemaWorkspace {
        records: schema_bytes,
        regions: schema_bytes,
        bytes: u64::from(regions)
            .checked_mul(core::mem::size_of::<Region>() as u64)
            .and_then(|n| n.checked_add(schema_bytes))
            .ok_or(Error::Capacity)?,
        region_capacity: regions,
        map_capacity: 0,
        map_bytes: 0,
        payload_bytes: payload,
    })
}
/// Locate the initialized Mappings of this reservation's pool: its first
/// extent's, then its other extents' in VA order.
/// Multiple aliases are refused rather than guessing a model's live bank.
pub(crate) fn mapping<'a>(
    live: &'a [&'a Mapping],
    reservation: &KvReservation,
) -> Result<MappedRange<'a>> {
    reservation
        .mapped_range(live)
        .map_err(|error| match error {
            modelos_core::gpu::Error::Missing => Error::State,
            _ => Error::Invalid,
        })
}
