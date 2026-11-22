// SPDX-License-Identifier: MIT
//! Original variable-length GDN tables over the sole owner's retained rows.
//! This is staging, not Request admission, a state lease or Version publication.
use super::prefill::Shape;
use modelos_core::gpu::{Error, Result};
#[derive(Clone, Copy, Debug, Default)]
pub struct Request {
    pub slot: u32,
    pub tokens: u32,
    pub has_initial: bool,
}
pub struct Tables<'a> {
    pub indices: &'a mut [i32],
    pub has_initial: &'a mut [u8],
    pub indptr: &'a mut [i32],
    pub chunk_indices: &'a mut [i32],
    pub chunk_offsets: &'a mut [i64],
}
#[derive(Clone, Copy)]
pub struct Plan {
    requests: [Request; 16],
    chunk: u32,
    shape: Shape,
}
impl Plan {
    pub fn new(
        requests: &[Request],
        chunk: u32,
        state_slots: u32,
        token_limit: u32,
    ) -> Result<Self> {
        if requests.is_empty()
            || requests.len() > 16
            || chunk == 0
            || requests.len() > state_slots as usize
            || state_slots > i32::MAX as u32
        {
            return Err(Error::Invalid);
        }
        let (mut tokens, mut chunks, mut maximum) = (0u32, 0u32, 0u32);
        for (i, r) in requests.iter().enumerate() {
            if r.slot >= state_slots
                || r.tokens == 0
                || requests[..i].iter().any(|p| p.slot == r.slot)
            {
                return Err(Error::Invalid);
            }
            tokens = tokens.checked_add(r.tokens).ok_or(Error::Bounds)?;
            chunks = chunks
                .checked_add(r.tokens.div_ceil(chunk))
                .ok_or(Error::Bounds)?;
            maximum = maximum.max(r.tokens);
        }
        if tokens > token_limit || tokens > i32::MAX as u32 || chunks > i32::MAX as u32 {
            return Err(Error::Bounds);
        }
        let mut retained = [Request::default(); 16];
        retained[..requests.len()].copy_from_slice(requests);
        Ok(Self {
            requests: retained,
            chunk,
            shape: Shape {
                tokens,
                sequences: requests.len() as u32,
                chunks,
                maximum,
            },
        })
    }
    pub fn shape(&self) -> Shape {
        self.shape
    }
    pub fn chunk(&self) -> u32 {
        self.chunk
    }
    pub fn request(&self, index: u32) -> Result<Request> {
        if index >= self.shape.sequences {
            return Err(Error::Bounds);
        }
        Ok(self.requests[index as usize])
    }
    pub fn last_row(&self, index: u32) -> Result<u32> {
        if index >= self.shape.sequences {
            return Err(Error::Bounds);
        }
        Ok(self.requests[..=index as usize]
            .iter()
            .map(|r| r.tokens)
            .sum::<u32>()
            - 1)
    }
    /// Every capacity is validated before any output changes. CPU tables stay
    /// unpublished until their owner's metadata copy and consuming Step fence.
    pub fn write(&self, t: Tables<'_>) -> Result<Shape> {
        let b = self.shape.sequences as usize;
        let n = self.shape.chunks as usize;
        if t.indices.len() < b
            || t.has_initial.len() < b
            || t.indptr.len() < b + 1
            || t.chunk_indices.len() < n.checked_mul(2).ok_or(Error::Bounds)?
            || t.chunk_offsets.len() < b + 1
        {
            return Err(Error::Bounds);
        }
        t.indptr[0] = 0;
        t.chunk_offsets[0] = 0;
        let (mut tokens, mut chunk) = (0usize, 0usize);
        for (i, r) in self.requests[..b].iter().enumerate() {
            t.indices[i] = r.slot as i32;
            t.has_initial[i] = u8::from(r.has_initial);
            for j in 0..r.tokens.div_ceil(self.chunk) {
                t.chunk_indices[chunk * 2] = i as i32;
                t.chunk_indices[chunk * 2 + 1] = j as i32;
                chunk += 1;
            }
            tokens += r.tokens as usize;
            t.indptr[i + 1] = tokens as i32;
            t.chunk_offsets[i + 1] = chunk as i64;
        }
        Ok(self.shape)
    }
}
