// SPDX-License-Identifier: MIT
//! Original native Qwen token/causal metadata from known prompts and reserved
//! KV token assignments. No allocator, slot policy, transfer or owner loop.
use modelos_core::memory::state::transfer::MappedRange;
use modelos_core::Work;

/// Memory's already-reserved logical tokens in one actual mapped KV pool.
/// The borrowed table and Mappings remain held through every reader's fence.
pub struct KvAssignment<'a> {
    slots: &'a [u32],
    kv: MappedRange<'a>,
    reservation: &'a modelos_core::memory::KvReservation,
}
impl<'a> KvAssignment<'a> {
    /// Bind the Memory reservation, its exact private token span and the KV's
    /// one range over every extent's mapped Object. This borrows its non-Copy
    /// pin; it cannot be released while this view lives. Valid Version still
    /// depends on the provider's actual fences.
    pub fn from_memory(
        reservation: &'a modelos_core::memory::KvReservation,
        slots: &'a [u32],
        kv: MappedRange<'a>,
    ) -> Self {
        Self {
            slots,
            kv,
            reservation,
        }
    }

    /// The exact non-Copy Memory owner, retained through writer retirement.
    pub(crate) fn reservation(&self) -> &'a modelos_core::memory::KvReservation {
        self.reservation
    }
    /// Existing logical reservation, not a generated slot or physical address.
    pub(crate) fn slots(&self) -> &'a [u32] {
        self.slots
    }
    /// The KV's one range over every extent's actual MMU-fenced Mapping,
    /// each pinning its Object.
    pub fn kv(&self) -> MappedRange<'a> {
        self.kv
    }
}

/// Exact dynamic offsets within ONE owner-charged coherent input buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layout {
    /// Exact initialized bytes; no Image or context-sized fixed array.
    pub bytes: u64,
    /// Packed query rows.
    pub rows: u32,
    /// Number of prior-context indices and indptr entries consumed by kernels.
    pub index_count: u32,
    pub indptr_count: u32,
    /// Native 64-bit token IDs, positions, slot IDs and context index array.
    pub ids: u64,
    pub positions: u64,
    pub slots: u64,
    pub indices: u64,
    /// Native u32 causal lengths/indptr and u64 extend query prefix sums.
    pub lengths: u64,
    pub indptr: u64,
    pub qo: u64,
}
impl Layout {
    /// Size the original ABI from CURRENT normalized Work in compute order.
    /// Decode Requests precede prefill Requests; a decode row has count one.
    pub fn for_work(work: &[Work], decode_rows: u32) -> Self {
        let mut rows = 0u32;
        let mut indices = 0u32;
        for (i, w) in work.iter().enumerate() {
            rows = rows + w.count;
            indices = indices
                + if i < (decode_rows as usize) {
                    w.position + 1
                } else {
                    w.position
                };
        }
        let requests = work.len() as u32;
        let extend = requests - decode_rows;
        let indptr_count = requests + 1 + u32::from(decode_rows != 0 && extend != 0);
        Self::shape(rows, indices, indptr_count, extend)
    }
    /// Caller-charged upper footprint for this Image's row/Request limits and
    /// one actual private KV pool. It emits no Work, layout or token data.
    pub fn capacity(rows: u32, requests: u32, indices: u32) -> u64 {
        Self::shape(rows, indices, requests + 2, requests).bytes
    }
    fn shape(
        rows: u32,
        indices: u32,
        indptr_count: u32,
        extend: u32,
    ) -> Self {
        let mut bytes = 0u64;
        let mut place = |count: u64, width: u64| {
            let at = (bytes + 15) & !15;
            bytes = at + (count * width);
            at
        };
        let ids = place(rows as u64, 8);
        let positions = place(rows as u64, 8);
        let slots = place(rows as u64, 8);
        let lengths = place(rows as u64, 4);
        let indptr = place(indptr_count as u64, 4);
        let qo = place(extend as u64 + 1, 8);
        // Context grows every decode, while row/request geometry stays fixed.
        // Keep that variable payload last so every operand address remains
        // stable for the same decode shape.
        let indices_offset = place(indices as u64, 8);
        Self {
            bytes,
            rows,
            index_count: indices,
            indptr_count,
            ids,
            positions,
            slots,
            indices: indices_offset,
            lengths,
            indptr,
            qo,
        }
    }
}
/// Read-only known-input data. Prompt words are the reserve-owned flat bank,
/// not generated outputs or admission's reusable slice. Engine verifies the
/// full prompt bounds/generation before normalizing Work into these rows.
pub struct Metadata<'a> {
    /// Current rows in original native compute order.
    pub work: &'a [Work],
    /// First rows are decode; phase Decode uses the complete Work length.
    pub decode_rows: u32,
    /// Reserved prompt storage indexed by handle.slot * prompt_stride.
    pub prompt_words: &'a [u32],
    pub prompt_stride: u32,
    /// Exactly one actual KV reservation per Work row group.
    pub assignments: &'a [KvAssignment<'a>],
}
fn word(out: &mut [u8], at: u64, value: u32) {
    let at = at as usize;
    out[at..at + 4].copy_from_slice(&value.to_le_bytes());
}
fn wide(out: &mut [u8], at: u64, value: u64) {
    let at = at as usize;
    out[at..at + 8].copy_from_slice(&value.to_le_bytes());
}
impl Metadata<'_> {
    /// Encode the owner's frozen batch. No transfer or readiness publication
    /// occurs here. GPU split/uneven metadata stays the
    /// original kernel's output, never a CPU heuristic or replacement kernel.
    pub fn write(&self, out: &mut [u8]) -> Layout {
        Self::write_inputs(self.work, self.decode_rows, self.prompt_words, self.prompt_stride,
            self.assignments.iter().map(KvAssignment::slots), out)
    }
    /// Encode reserved row IDs without borrowing the predecessor's assignment table.
    pub(crate) fn write_inputs<'a>(
        work: &[Work], decode_rows: u32, prompt_words: &[u32], prompt_stride: u32,
        slots: impl Iterator<Item = &'a [u32]>, out: &mut [u8],
    ) -> Layout {
        let l = Layout::for_work(work, decode_rows);
        let out = &mut out[..l.bytes as usize];
        out[l.qo as usize..l.indices as usize].fill(0);
        let mut row = 0u64;
        let mut index = 0u32;
        let mut extend = 0u32;
        let mut query = 0u64;
        let extend_base = if decode_rows != 0 && decode_rows as usize != work.len() {
            decode_rows + 1
        } else {
            0
        };
        for (i, (w, a)) in work.iter().zip(slots).enumerate() {
            let decode = i < (decode_rows as usize);
            let context = if decode { w.position + 1 } else { w.position };
            let ptr = if decode {
                i as u32
            } else {
                extend_base + extend
            };
            word(out, l.indptr + u64::from(ptr) * 4, index);
            for &slot in &a[..context as usize] {
                wide(out, l.indices + u64::from(index) * 8, u64::from(slot));
                index += 1;
            }
            word(out, l.indptr + u64::from(ptr + 1) * 4, index);
            for p in w.position..w.position + w.count {
                let token = if decode {
                    w.token
                } else {
                    prompt_words
                        [w.handle.slot as usize * prompt_stride as usize + p as usize]
                };
                wide(out, l.ids + row * 8, u64::from(token));
                wide(out, l.positions + row * 8, u64::from(p));
                wide(out, l.slots + row * 8, u64::from(a[p as usize]));
                word(out, l.lengths + row * 4, p + 1);
                row += 1;
            }
            if !decode {
                query += u64::from(w.count);
                extend += 1;
                wide(out, l.qo + u64::from(extend) * 8, query);
            }
        }
        l
    }
}
