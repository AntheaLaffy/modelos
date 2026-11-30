// SPDX-License-Identifier: MIT
//! Geometry shared by state reservation, room checks and activation.
use super::kv::{KvBacking, KV_EXTENTS};
use crate::{
    memory::{Object, Tier},
    Error, Result,
};

pub const ZERO_BYTES: u64 = 2 << 20;
/// Maximum number of backed ranges the original first-touch bitmap can name.
#[cfg(feature = "demand-faults")]
pub const TAIL_WORDS: usize = 64;

fn kv_extent_bytes(bytes: u64) -> Result<u64> {
    bytes
        .checked_add(ZERO_BYTES - 1)
        .map(|n| n & !(ZERO_BYTES - 1))
        .ok_or(Error::Capacity)
}

/// How a native activation lays its KV out and how many of its tokens get
/// backing, decided in one place (quote 464): construction, the cold room
/// check, graph residency's remaining demand, a reservation before
/// construction (a wake sized from its waiting Requests, KV beyond the VRAM
/// share, a growth) and a parked state's restore all take it from here.
#[derive(Clone, Copy)]
pub struct KvLayout {
    /// The layout the activation follows: the KV's VA, plane stride and
    /// token range, its inputs and its native metadata.
    pub state: crate::model::StateLayout,
    /// With `demand-faults`, a KV laid out at the Image's envelope backs
    /// each plane's head only: the tail beyond the heads (at VA 0 until the
    /// activation reserves the KV's VA) and the tokens the heads hold.
    #[cfg(feature = "demand-faults")]
    tail: Option<(crate::gpu::page_tables::demand::KvTail, u32)>,
}
impl From<crate::model::StateLayout> for KvLayout {
    /// `state`, every token of it backed.
    fn from(state: crate::model::StateLayout) -> Self {
        Self {
            state,
            #[cfg(feature = "demand-faults")]
            tail: None,
        }
    }
}
impl KvLayout {
    /// The layout whose tokens a native activation backs: `tokens` when the
    /// owner chose them (a wake sized from its waiting Requests, a retained
    /// capacity), else the model's startup layout (`Model::state_layout`).
    pub fn backed(
        model: &dyn crate::model::Model<'_>,
        tokens: u32,
    ) -> Result<crate::model::StateLayout> {
        if tokens != 0 {
            model.state_layout_for_tokens(tokens)
        } else {
            model.state_layout()
        }
    }
    /// The KV that backs `tokens` (`backed`), laid out as `over` lays it.
    pub fn of(model: &dyn crate::model::Model<'_>, tokens: u32) -> Result<Self> {
        Self::over(model, Self::backed(model, tokens)?)
    }
    /// `backed`'s tokens as the activation lays them out: by default the
    /// KV is `backed`, all of it backed. With `demand-faults` it is laid out
    /// at the Image's envelope (`state_layout_for_tokens` at its `kv_slots`)
    /// when its KV is whole K/V planes of both layouts (`within`): each
    /// plane's head holds `backed`'s tokens, the tokens a default build
    /// backs whole (the model's startup layout, or the tokens the owner
    /// chose from the Requests waiting for a wake), and the rest of every
    /// plane is the tail a GPU fault places. A model without a larger
    /// envelope keeps `backed` whole.
    pub fn over(
        _model: &dyn crate::model::Model<'_>,
        backed: crate::model::StateLayout,
    ) -> Result<Self> {
        #[cfg(feature = "demand-faults")]
        {
            let ceiling = _model.facts().kv_slots.saturating_sub(1);
            match _model.state_layout_for_tokens(ceiling) {
                Ok(envelope) => return Self::within(backed, envelope),
                Err(Error::Capacity) => {}
                Err(error) => return Err(error),
            }
        }
        Ok(backed.into())
    }
    /// `backed` laid out at `envelope` with only its heads backed when the
    /// KV has a tail there (`KvTail::from_layouts`) that a declaration holds
    /// (`TAIL_WORDS`); else `backed`, backed whole. Qwen3.5's KV holds its
    /// recurrent prefix before the K/V planes, which is not whole planes,
    /// so it stays backed whole.
    #[cfg(feature = "demand-faults")]
    pub fn within(
        backed: crate::model::StateLayout,
        envelope: crate::model::StateLayout,
    ) -> Result<Self> {
        use crate::gpu::page_tables::demand::{KvTail, KV_CHUNK};
        match KvTail::from_layouts(0, &backed, &envelope, KV_CHUNK).map_err(|_| Error::Invalid)? {
            Some(tail) if tail.extents() <= TAIL_WORDS as u64 * 64 => Ok(Self {
                state: envelope,
                tail: Some((tail, backed.kv_tokens)),
            }),
            _ => Ok(backed.into()),
        }
    }
    /// The KV's tail beyond its heads, at VA 0.
    #[cfg(feature = "demand-faults")]
    pub fn tail(&self) -> Option<crate::gpu::page_tables::demand::KvTail> {
        self.tail.map(|(tail, _)| tail)
    }
    /// The KV bytes reserved at activation, in whole 2 MiB extents: all of
    /// `state`'s KV, or with a tail, each plane's head.
    pub fn backing(&self) -> Result<u64> {
        #[cfg(feature = "demand-faults")]
        if let Some((tail, _)) = self.tail {
            return kv_extent_bytes(tail.head_bytes());
        }
        kv_extent_bytes(self.state.kv_bytes)
    }
    /// The KV's VA, in whole 2 MiB extents: with a tail, the envelope's.
    pub fn va_bytes(&self) -> Result<u64> {
        kv_extent_bytes(self.state.kv_bytes)
    }
    /// The tokens backed at activation, which a later wake backs again.
    pub fn backed_tokens(&self) -> u32 {
        #[cfg(feature = "demand-faults")]
        if let Some((_, tokens)) = self.tail {
            return tokens;
        }
        self.state.kv_tokens
    }
    /// The initial copy's writes, 2 MiB at most each, that zero the backed
    /// KV: the whole backing, or with a tail each plane's head.
    pub fn zero_copies(&self) -> Result<u64> {
        #[cfg(feature = "demand-faults")]
        if let Some((tail, _)) = self.tail {
            return Ok((0..tail.planes())
                .map(|plane| {
                    let (start, end) = tail.head(plane);
                    (end - start).div_ceil(ZERO_BYTES)
                })
                .sum());
        }
        Ok(self.backing()?.div_ceil(ZERO_BYTES))
    }
}

/// A room plan's actual or requested backing. The allocator chooses an
/// unreserved split using live tier ranges; an existing reservation carries
/// exact Object records in VA order. During incremental growth these are
/// the additional extents, before adoption joins the original state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StateBacking {
    Requested(Tier),
    Held([Option<Object>; KV_EXTENTS]),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StateRequirements {
    pub generation: u64,
    pub tokens: u32,
    pub page_tokens: u32,
    pub va_bytes: u64,
    pub backing_bytes: u64,
    pub alignment: u64,
    pub backing: StateBacking,
}

impl KvLayout {
    pub fn requirements(
        &self,
        generation: u64,
        preferred: Tier,
        held: Option<&KvBacking>,
    ) -> Result<StateRequirements> {
        let backing_bytes = self.backing()?;
        if generation == 0 {
            return Err(Error::Invalid);
        }
        let backing = if let Some(held) = held {
            let mut extents = [None; KV_EXTENTS];
            for (slot, extent) in extents.iter_mut().zip(held.extents()) {
                *slot = Some(*extent);
            }
            StateBacking::Held(extents)
        } else {
            StateBacking::Requested(preferred)
        };
        Ok(StateRequirements {
            generation,
            tokens: self.state.kv_tokens,
            page_tokens: self.state.page_tokens,
            va_bytes: self.va_bytes()?,
            backing_bytes,
            alignment: ZERO_BYTES,
            backing,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        memory::{ObjectMemory, Range},
        model::StateLayout,
    };

    fn memory() -> ObjectMemory<16, 32> {
        let mut memory = ObjectMemory::new(222);
        memory
            .add_range(
                Tier::Ram,
                Range {
                    address: ZERO_BYTES,
                    bytes: 8 * ZERO_BYTES,
                },
            )
            .unwrap();
        memory
    }

    fn planes(tokens: u32) -> StateLayout {
        let stride = (u64::from(tokens) + 1) * 256;
        StateLayout {
            kv_tokens: tokens,
            kv_stride: stride,
            kv_bytes: stride * 2,
            input_bytes: 4096,
            metadata_bytes: 4096,
            metadata_source_bytes: 4096,
            page_tokens: 1,
        }
    }

    #[test]
    fn a_growth_records_the_held_delta_beside_the_whole_layout() {
        let mut memory = memory();
        let layout = KvLayout::from(planes(8191));
        let delta = KvBacking::reserve_extension(&mut memory, Tier::Ram, ZERO_BYTES, ZERO_BYTES, 1)
            .unwrap();
        let requirements = layout.requirements(1, Tier::Vram, Some(&delta)).unwrap();
        assert_eq!(requirements.tokens, 8191);
        assert_eq!(requirements.backing_bytes, 2 * ZERO_BYTES);
        let StateBacking::Held(extents) = requirements.backing else {
            panic!("the actual growth extent is already held");
        };
        assert_eq!(extents[0].unwrap(), delta.extents()[0]);
        assert!(extents[1..].iter().all(Option::is_none));
        delta.retire(&mut memory).ok().unwrap();
    }

    #[cfg(feature = "demand-faults")]
    #[test]
    fn head_backing_retains_the_model_envelope_at_room_check() {
        let mut memory = memory();
        let layout = KvLayout::within(planes(63), planes(4095)).unwrap();
        let backing = KvBacking::reserve(
            &mut memory,
            Tier::Ram,
            layout.backing().unwrap(),
            ZERO_BYTES,
            layout.state.kv_tokens,
            1,
        )
        .unwrap();
        let requirements = layout.requirements(1, Tier::Vram, Some(&backing)).unwrap();
        assert_eq!(requirements.tokens, 4095);
        assert_eq!(layout.backed_tokens(), 63);
        assert!(matches!(requirements.backing, StateBacking::Held(_)));
        backing.retire(&mut memory).ok().unwrap();
    }
}
