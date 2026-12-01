// SPDX-License-Identifier: MIT
//! Original variable-length GDN tables over the sole owner's retained rows.
//! This is staging, not Request admission, a state lease or Version publication.
use super::prefill::Shape;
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
    pub fn new(requests: &[Request], chunk: u32) -> Self {
        let (mut tokens, mut chunks, mut maximum) = (0u32, 0u32, 0u32);
        for r in requests {
            tokens += r.tokens;
            chunks += r.tokens.div_ceil(chunk);
            maximum = maximum.max(r.tokens);
        }
        let mut retained = [Request::default(); 16];
        retained[..requests.len()].copy_from_slice(requests);
        Self {
            requests: retained,
            chunk,
            shape: Shape {
                tokens,
                sequences: requests.len() as u32,
                chunks,
                maximum,
            },
        }
    }
    pub fn shape(&self) -> Shape {
        self.shape
    }
    pub fn chunk(&self) -> u32 {
        self.chunk
    }
    pub fn last_row(&self, index: u32) -> u32 {
        self.requests[..=index as usize]
            .iter()
            .map(|r| r.tokens)
            .sum::<u32>()
            - 1
    }
    /// CPU tables stay unpublished until their owner's metadata copy and consuming Step fence.
    pub fn write(&self, t: Tables<'_>) {
        let b = self.shape.sequences as usize;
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
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    fn requests() -> [Request; 3] {
        [
            Request { slot: 5, tokens: 70, has_initial: true },
            Request { slot: 2, tokens: 64, has_initial: false },
            Request { slot: 9, tokens: 1, has_initial: true },
        ]
    }
    #[test]
    fn shape_counts_tokens_chunks_and_the_longest_request() {
        let plan = Plan::new(&requests(), 64);
        let s = plan.shape();
        assert_eq!((s.tokens, s.sequences, s.chunks, s.maximum), (135, 3, 4, 70));
        assert_eq!(plan.chunk(), 64);
    }
    #[test]
    fn last_row_is_the_running_token_total_minus_one() {
        let plan = Plan::new(&requests(), 64);
        assert_eq!([plan.last_row(0), plan.last_row(1), plan.last_row(2)], [69, 133, 134]);
    }
    #[test]
    fn tables_hold_slots_prefix_sums_and_per_chunk_pairs() {
        let plan = Plan::new(&requests(), 64);
        let (mut indices, mut has_initial) = ([0i32; 3], [0u8; 3]);
        let (mut indptr, mut chunk_indices) = ([0i32; 4], [0i32; 8]);
        let mut chunk_offsets = [0i64; 4];
        plan.write(Tables {
            indices: &mut indices,
            has_initial: &mut has_initial,
            indptr: &mut indptr,
            chunk_indices: &mut chunk_indices,
            chunk_offsets: &mut chunk_offsets,
        });
        assert_eq!(indices, [5, 2, 9]);
        assert_eq!(has_initial, [1, 0, 1]);
        assert_eq!(indptr, [0, 70, 134, 135]);
        assert_eq!(chunk_indices, [0, 0, 0, 1, 1, 0, 2, 0]);
        assert_eq!(chunk_offsets, [0, 2, 3, 4]);
    }
}
