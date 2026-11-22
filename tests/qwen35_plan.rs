// SPDX-License-Identifier: MIT
//! Original request/tile/merge indexing semantics, staged without a GPU.
use modelos_models::qwen3_5::plan::*;
struct Owned {
    q: Vec<u32>,
    kv: Vec<u32>,
    indices: Vec<u32>,
    last: Vec<u32>,
    requests: Vec<u32>,
    qt: Vec<u32>,
    kt: Vec<u32>,
    output: Vec<u32>,
    merge: Vec<u32>,
    valid: Vec<u8>,
    chunk: u32,
    total: u32,
}
impl Owned {
    fn new() -> Self {
        Self {
            q: vec![99; 3],
            kv: vec![99; 3],
            indices: vec![99; 5],
            last: vec![99; 2],
            requests: vec![99; 8],
            qt: vec![99; 8],
            kt: vec![99; 8],
            output: vec![99; 3],
            merge: vec![99; 6],
            valid: vec![99; 8],
            chunk: 99,
            total: 99,
        }
    }
    fn tables(&mut self) -> Tables<'_> {
        Tables {
            query_indptr: &mut self.q,
            kv_indptr: &mut self.kv,
            indices: &mut self.indices,
            last_page: &mut self.last,
            requests: &mut self.requests,
            query_tiles: &mut self.qt,
            kv_tiles: &mut self.kt,
            output_indptr: &mut self.output,
            merge_indptr: &mut self.merge,
            valid: &mut self.valid,
            chunk_size: &mut self.chunk,
            total_rows: &mut self.total,
        }
    }
    fn words(&self) -> Vec<u32> {
        [
            &self.q,
            &self.kv,
            &self.indices,
            &self.last,
            &self.requests,
            &self.qt,
            &self.kt,
            &self.output,
            &self.merge,
        ]
        .into_iter()
        .flatten()
        .copied()
        .chain(self.valid.iter().map(|&v| v as u32))
        .chain([self.chunk, self.total])
        .collect()
    }
}
fn config(chunk: Option<u32>) -> Configuration {
    Configuration {
        query_heads: 24,
        kv_heads: 4,
        query_tile: 16,
        page_size: 4,
        cache_pages: 64,
        kv_chunk: chunk,
    }
}
fn sequences<'a>(a: &'a [u32], b: &'a [u32]) -> [Sequence<'a>; 2] {
    [
        Sequence {
            queries: 2,
            pages: a,
            last_page: 2,
        },
        Sequence {
            queries: 3,
            pages: b,
            last_page: 4,
        },
    ]
}
#[test]
fn uneven_requests_stage_exact_query_kv_tile_partial_and_merge_tables() {
    let s = sequences(&[2, 5, 7], &[11, 13]);
    let mut o = Owned::new();
    let summary = config(Some(4)).stage(&s, o.tables()).unwrap();
    assert_eq!(
        summary,
        Summary {
            rows: 5,
            indices: 5,
            blocks: 7,
            partial_rows: 12,
            partition: true
        }
    );
    assert_eq!(o.q, [0, 2, 5]);
    assert_eq!(o.kv, [0, 3, 5]);
    assert_eq!(o.indices, [2, 5, 7, 11, 13]);
    assert_eq!(o.last, [2, 4]);
    assert_eq!(o.output, [0, 6, 12]);
    assert_eq!(o.merge, [0, 3, 6, 8, 10, 12]);
    assert_eq!(&o.requests[..7], &[0, 0, 0, 1, 1, 1, 1]);
    assert_eq!(&o.qt[..7], &[0, 0, 0, 0, 0, 1, 1]);
    assert_eq!(&o.kt[..7], &[0, 1, 2, 0, 1, 0, 1]);
    assert_eq!(o.valid, [1, 1, 1, 1, 1, 1, 1, 0]);
    assert_eq!((o.chunk, o.total), (4, 5));
}
#[test]
fn direct_path_keeps_one_partial_per_query_and_one_kv_tile() {
    let s = sequences(&[2, 5, 7], &[11, 13]);
    let mut o = Owned::new();
    let summary = config(None).stage(&s, o.tables()).unwrap();
    assert_eq!(
        summary,
        Summary {
            rows: 5,
            indices: 5,
            blocks: 3,
            partial_rows: 5,
            partition: false
        }
    );
    assert_eq!(o.output, [0, 2, 5]);
    assert_eq!(o.merge, [0, 1, 2, 3, 4, 5]);
    assert_eq!(&o.requests[..3], &[0, 1, 1]);
    assert_eq!(&o.qt[..3], &[0, 0, 1]);
    assert_eq!(&o.kt[..3], &[0, 0, 0]);
    assert_eq!((o.chunk, o.total), (10, 5));
}
#[test]
fn original_decode_chunk_search_covers_128_frontier_and_shared_cta_budget() {
    let chunk =
        |lengths: &[u64], sms| decode_chunk_size(lengths.iter().copied(), 24, 4, 16, sms).unwrap();
    assert_eq!(chunk(&[126], 170), 128);
    assert_eq!(chunk(&[128], 170), 128);
    assert_eq!(chunk(&[129], 170), 128);
    assert_eq!(chunk(&[132], 170), 128);
    assert_eq!(chunk(&[2048; 16], 170), 410); // five chunks/request, 80 <= 85 CTAs
    assert_eq!(chunk(&[20000], 170), 236); // ceil(20000/236)=85
    assert_eq!(chunk(&[128, 129, 500, 8192], 8), 8192); // four total CTAs
    let mut padded = vec![20000, 20000];
    padded.extend([1; 14]);
    assert_eq!(chunk(&padded, 170), 572); // two live plus 14 original sink rows
    assert!(decode_chunk_size([].into_iter(), 24, 4, 16, 170).is_err());
    assert!(decode_chunk_size([u32::MAX as u64 + 1].into_iter(), 24, 4, 16, 170).is_err());
    assert!(decode_chunk_size([1].into_iter(), 24, 0, 16, 170).is_err());
}
#[test]
fn original_decode_129_tokens_publishes_two_partials_and_merge_indices() {
    let pages: Vec<u32> = (1..=129).collect();
    let s = [Sequence {
        queries: 1,
        pages: &pages,
        last_page: 1,
    }];
    let chunk = decode_chunk_size([129].into_iter(), 24, 4, 16, 170).unwrap();
    let mut o = Owned::new();
    o.indices.resize(129, 99);
    let c = Configuration {
        query_heads: 24,
        kv_heads: 4,
        query_tile: 16,
        page_size: 1,
        cache_pages: 256,
        kv_chunk: Some(chunk),
    };
    assert_eq!(
        c.stage(&s, o.tables()).unwrap(),
        Summary {
            rows: 1,
            indices: 129,
            blocks: 2,
            partial_rows: 2,
            partition: true
        }
    );
    assert_eq!(o.chunk, 128);
    assert_eq!(&o.merge[..2], &[0, 2]);
    assert_eq!(&o.output[..2], &[0, 2]);
    assert_eq!(&o.kt[..2], &[0, 1]);
    assert_eq!(&o.valid[..3], &[1, 1, 0]);
    assert_eq!(o.indices, pages);
}
#[test]
fn bad_late_page_or_short_destination_leaves_every_original_word_untouched() {
    let mut o = Owned::new();
    let old = o.words();
    let bad = sequences(&[2, 5, 7], &[11, 64]);
    assert!(config(Some(4)).stage(&bad, o.tables()).is_err());
    assert_eq!(o.words(), old);
    let s = sequences(&[2, 5, 7], &[11, 13]);
    let mut t = o.tables();
    t.merge_indptr = &mut t.merge_indptr[..5];
    assert!(config(Some(4)).stage(&s, t).is_err());
    assert_eq!(o.words(), old);
    assert!(config(Some(0)).stage(&s, o.tables()).is_err());
    assert_eq!(o.words(), old);
}
