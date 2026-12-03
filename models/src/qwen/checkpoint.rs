// SPDX-License-Identifier: MIT
//! Borrowed Qwen state projection. The owner retains reservations and mappings
//! through the copy fence; this codec only describes bytes and Regions.
use crate::qwen3::native::model::Layer as DenseLayer;
use crate::qwen3_5::{
    image::{Layer, Schema},
    invalid, state,
};
use modelos_core::memory::state::transfer::MappedRange;
use modelos_core::{
    gpu::page_tables::Mapping,
    memory::{KvReservation, Region, SchemaWorkspace, Version},
    model::{CheckpointLayout, StateCopy},
    Error, Result,
};
const SCHEMA_BYTES: usize = 32;
const DENSE_MAGIC: [u8; 8] = *b"QWKV\0\0\0\x01";
const HEADER: usize = 80;
const MTP_HEADER: usize = 88;
const MAGIC: [u8; 8] = *b"QWHB\0\0\0\x01";
const MTP_MAGIC: [u8; 8] = *b"QWHB\0\0\0\x02";
enum Source<'a, 'image> {
    Dense {
        layers: &'a [DenseLayer],
        row_bytes: u64,
    },
    Hybrid {
        schema: &'a Schema<'image>,
        geometry: state::Layout,
        first: u32,
        slot: u32,
    },
}
pub struct Checkpoint<'a, 'image> {
    range: MappedRange<'a>,
    reservation: &'a KvReservation,
    source: Source<'a, 'image>,
    layout: CheckpointLayout,
}
impl<'a, 'image> Checkpoint<'a, 'image> {
    pub fn dense(
        range: MappedRange<'a>,
        layers: &'a [DenseLayer],
        kv_heads: u32,
        head_dim: u32,
        reservation: &'a KvReservation,
        copy: StateCopy,
        prompt: &[u32],
    ) -> Result<Self> {
        let row_bytes = u64::from(kv_heads)
            .checked_mul(u64::from(head_dim))
            .and_then(|n| n.checked_mul(2))
            .ok_or(Error::Capacity)?;
        Self::new(
            range,
            reservation,
            copy,
            prompt,
            Source::Dense { layers, row_bytes },
        )
    }
    pub fn hybrid(
        schema: &'a Schema<'image>,
        geometry: state::Layout,
        range: MappedRange<'a>,
        reservation: &'a KvReservation,
        copy: StateCopy,
        prompt: &[u32],
    ) -> Result<Self> {
        let first = reservation.slot(0).map_err(|_| Error::Invalid)?;
        let slot = geometry.canonical_slot(reservation.handle().slot);
        Self::new(
            range,
            reservation,
            copy,
            prompt,
            Source::Hybrid {
                schema,
                geometry,
                first,
                slot,
            },
        )
    }
    fn new(
        range: MappedRange<'a>,
        reservation: &'a KvReservation,
        copy: StateCopy,
        prompt: &[u32],
        source: Source<'a, 'image>,
    ) -> Result<Self> {
        let current = reservation.version();
        let version = match copy {
            StateCopy::Restore(saved) => {
                saved.checkpoint().map_err(|_| Error::Invalid)?;
                saved
            }
            StateCopy::SavePrefix(tokens) if matches!(source, Source::Dense { .. }) => {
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
            _ => current,
        };
        let limit = match source {
            Source::Dense { .. } => reservation.capacity(),
            Source::Hybrid { geometry, .. } => reservation.capacity().min(geometry.kv_tokens()),
        };
        let tokens = u32::try_from(version.position).map_err(|_| Error::Capacity)?;
        let n = tokens as usize;
        if tokens == 0
            || tokens > limit
            || n > prompt.len()
            || version.history[1] != prompt[n - 1] as i32
            || version.history[0] != (if n < 2 { -1 } else { prompt[n - 2] as i32 })
        {
            return Err(Error::Invalid);
        }

        let (schema_bytes, regions, payload) = match source {
            Source::Dense { layers, row_bytes } => {
                let regions = u32::try_from(layers.len())
                    .ok()
                    .and_then(|n| n.checked_mul(2))
                    .ok_or(Error::Capacity)?;
                let payload = u64::from(tokens)
                    .checked_mul(row_bytes)
                    .and_then(|n| n.checked_mul(u64::from(regions)))
                    .ok_or(Error::Capacity)?;
                (SCHEMA_BYTES, regions, payload)
            }
            Source::Hybrid {
                schema, geometry, ..
            } => {
                let layers = schema.layers().map_err(invalid)?;
                let mtp = geometry.has_mtp();
                let regions = layers * 2
                    + if mtp {
                        if tokens > 1 {
                            3
                        } else {
                            1
                        }
                    } else {
                        0
                    };
                let schema_bytes =
                    ((if mtp { MTP_HEADER } else { HEADER }) + layers as usize * 4 + 7) & !7;
                let [conv, recurrent] = geometry.cell_bytes();
                let [gdn, attention] = geometry.layer_counts();
                let mut payload = (conv + recurrent) * gdn as u64
                    + geometry.kv_row_bytes() * tokens as u64 * attention as u64 * 2;
                if mtp {
                    payload += (tokens as u64 - 1) * geometry.kv_row_bytes() * 2
                        + geometry.hidden_row_bytes();
                }
                (schema_bytes, regions, payload)
            }
        };
        Ok(Self {
            range,
            reservation,
            source,
            layout: CheckpointLayout {
                version,
                frozen: current,
                schema_bytes,
                space: SchemaWorkspace {
                    records: schema_bytes as u64,
                    regions: schema_bytes as u64,
                    bytes: u64::from(regions)
                        .checked_mul(core::mem::size_of::<Region>() as u64)
                        .and_then(|n| n.checked_add(schema_bytes as u64))
                        .ok_or(Error::Capacity)?,
                    region_capacity: regions,
                    map_capacity: 0,
                    map_bytes: 0,
                    payload_bytes: payload,
                },
            },
        })
    }
    pub fn layout(&self) -> CheckpointLayout {
        self.layout
    }
    fn region(&self, index: usize, offset: u64, ranks: &mut [u32; 2]) -> Result<Region> {
        match self.source {
            Source::Dense { layers, row_bytes } => {
                let layer = &layers[index / 2];
                let base = if index % 2 == 0 { layer.k } else { layer.v };
                let first = self.reservation.slot(0).map_err(|_| Error::Invalid)?;
                let bytes = self.layout.version.position * row_bytes;
                Ok(Region {
                    address: base + u64::from(first) * row_bytes,
                    bytes,
                    offset,
                    mirror: 0,
                    role: (index % 2 + 1) as u32,
                    layer: (index / 2) as u32,
                })
            }
            Source::Hybrid {
                schema,
                geometry,
                first,
                slot,
            } => {
                let layers = schema.layers().map_err(invalid)?;
                let main = layers as usize * 2;
                if index >= main {
                    let head = if self.layout.version.position > 1 {
                        index - main
                    } else {
                        2
                    };
                    let bytes = (self.layout.version.position - 1) * geometry.kv_row_bytes();
                    let (range, size, skip, role) = match head {
                        0 | 1 => {
                            let (k, v) = geometry.mtp_kv(self.range).map_err(invalid)?;
                            (
                                if head == 0 { k } else { v },
                                bytes,
                                first as u64 * geometry.kv_row_bytes(),
                                4 + head as u32,
                            )
                        }
                        2 => (
                            geometry
                                .mtp_hidden(self.range, self.reservation.handle().slot, 0)
                                .map_err(invalid)?,
                            geometry.hidden_row_bytes(),
                            0,
                            6,
                        ),
                        _ => return Err(Error::Invalid),
                    };
                    return Ok(Region {
                        address: range.address() + skip,
                        bytes: size,
                        offset,
                        mirror: 0,
                        role,
                        layer: layers,
                    });
                }
                let layer = (index / 2) as u32;
                let part = index % 2;
                let kind = schema.layer(layer).map_err(invalid)?;
                let pair = match kind {
                    Layer::GatedDelta => geometry.cell_bytes(),
                    Layer::Attention => [self.layout.version.position * geometry.kv_row_bytes(); 2],
                };
                let (banks, skip, role) = match kind {
                    Layer::GatedDelta => {
                        let (a, b) = geometry.gdn(ranks[0], self.range);
                        ranks[0] += part as u32;
                        ([a, b], slot as u64 * pair[part], part as u32)
                    }
                    Layer::Attention => {
                        let (a, b) = geometry.kv(ranks[1], self.range);
                        ranks[1] += part as u32;
                        (
                            [a, b],
                            first as u64 * geometry.kv_row_bytes(),
                            part as u32 + 2,
                        )
                    }
                };
                Ok(Region {
                    address: banks[part].address() + skip,
                    bytes: pair[part],
                    offset,
                    mirror: 0,
                    role,
                    layer,
                })
            }
        }
    }
    /// Short output buffers leave the schema and Regions untouched.
    pub fn encode(&self, schema: &mut [u8], regions: &mut [Region]) -> Result<CheckpointLayout> {
        let count = self.layout.space.region_capacity as usize;
        if schema.len() < self.layout.schema_bytes || regions.len() < count {
            return Err(Error::Capacity);
        }
        let mut header = [0; MTP_HEADER];
        let header_bytes = match self.source {
            Source::Dense { layers, row_bytes } => {
                header[..8].copy_from_slice(&DENSE_MAGIC);
                header[8..12].copy_from_slice(&(layers.len() as u32).to_le_bytes());
                header[12..16].copy_from_slice(
                    &u32::try_from(row_bytes)
                        .map_err(|_| Error::Capacity)?
                        .to_le_bytes(),
                );
                header[16..24].copy_from_slice(&self.layout.version.position.to_le_bytes());
                header[24..32].copy_from_slice(&self.layout.space.payload_bytes.to_le_bytes());
                SCHEMA_BYTES
            }
            Source::Hybrid {
                schema: model,
                geometry,
                ..
            } => {
                let f = model.facts();
                let [kh, vh, kd, vd, width] = model.linear_geometry().map_err(invalid)?;
                let [conv, recurrent] = geometry.cell_bytes();
                let header_bytes = if geometry.has_mtp() {
                    MTP_HEADER
                } else {
                    HEADER
                };
                header[..8].copy_from_slice(if geometry.has_mtp() {
                    &MTP_MAGIC
                } else {
                    &MAGIC
                });
                if geometry.has_mtp() {
                    header[80..88].copy_from_slice(&geometry.hidden_row_bytes().to_le_bytes());
                }
                for (at, n) in [
                    (8, f.key),
                    (32, conv),
                    (40, recurrent),
                    (48, self.layout.version.position),
                    (56, self.layout.space.payload_bytes),
                ] {
                    header[at..at + 8].copy_from_slice(&n.to_le_bytes());
                }
                for (at, n) in [
                    (16, f.layers),
                    (20, f.kv_heads),
                    (24, f.head_dim),
                    (28, width),
                    (64, kh),
                    (68, vh),
                    (72, kd),
                    (76, vd),
                ] {
                    header[at..at + 4].copy_from_slice(&n.to_le_bytes());
                }
                header_bytes
            }
        };
        let (mut offset, mut ranks) = (0, [0, 0]);
        for (i, target) in regions[..count].iter_mut().enumerate() {
            *target = self.region(i, offset, &mut ranks)?;
            offset += target.bytes;
        }
        schema[..self.layout.schema_bytes].fill(0);
        schema[..header_bytes].copy_from_slice(&header[..header_bytes]);
        if let Source::Hybrid { schema: model, .. } = self.source {
            for i in 0..model.facts().layers {
                let at = header_bytes + i as usize * 4;
                let kind = match model.layer(i).map_err(invalid)? {
                    Layer::GatedDelta => 0u32,
                    Layer::Attention => 1u32,
                };
                schema[at..at + 4].copy_from_slice(&kind.to_le_bytes());
            }
        }
        Ok(self.layout)
    }
}
/// Locate the initialized Mappings of this reservation's pool: its first
/// extent's, then its other extents' in VA order.
/// Multiple aliases are refused rather than guessing a model's live bank.
pub(crate) fn mapping<'a>(
    live: &'a [&'a Mapping],
    reservation: &KvReservation,
) -> Result<MappedRange<'a>> {
    reservation.mapped_range(live).map_err(|error| match error {
        modelos_core::gpu::Error::Missing => Error::State,
        _ => Error::Invalid,
    })
}

impl<'a> crate::qwen3_5::rounds::Rounds<'a> {
    pub(crate) fn checkpoint<'r>(
        &'r self,
        reservation: &'r KvReservation,
        live: &'r [&'r Mapping],
        copy: StateCopy,
        sequence: &[u32],
    ) -> Result<Option<Checkpoint<'r, 'a>>> {
        let range = mapping(live, reservation)?;
        if let StateCopy::SavePrefix(n) = copy {
            let current = reservation.version();
            if n != 0 && u64::from(n) < current.position {
                return Ok(None);
            }
        }
        Checkpoint::hybrid(
            self.model.schema(),
            self.geometry(),
            range,
            reservation,
            copy,
            sequence,
        )
        .map(Some)
    }
}
