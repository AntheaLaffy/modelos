// SPDX-License-Identifier: MIT
//! Original SDK/ELF packets and owned bounds; no attention arithmetic on CPU.
use modelos_core::gpu::Error;
use modelos_core::memory::state::transfer::MappedRange;
use modelos_models::qwen3_5::attention::*;
#[path = "support/gpu_program.rs"]
mod support;
#[path = "support/capture_views.rs"]
mod views;
struct Fixture {
    attention: Attention,
    merge: Merge,
    views: Vec<(u64, u64)>,
    reference: [Vec<u8>; 2],
}
fn word(p: &mut &[u8]) -> u32 {
    let v = u32::from_le_bytes(p[..4].try_into().unwrap());
    *p = &p[4..];
    v
}
fn wide(p: &mut &[u8]) -> u64 {
    let v = u64::from_le_bytes(p[..8].try_into().unwrap());
    *p = &p[8..];
    v
}
fn launch(p: &mut &[u8]) -> Launch {
    Launch {
        grid: core::array::from_fn(|_| word(p)),
        block: core::array::from_fn(|_| word(p)),
        shared: word(p),
    }
}
fn fixture(mut p: &[u8]) -> Fixture {
    let w: [u32; 22] = core::array::from_fn(|_| word(&mut p));
    let floats: [f64; 3] = core::array::from_fn(|_| f64::from_bits(wide(&mut p)));
    let l = launch(&mut p);
    let ml = launch(&mut p);
    let views = (0..20).map(|_| (wide(&mut p), wide(&mut p))).collect();
    let a = Attention {
        rows: w[0],
        requests: w[1],
        heads: w[2],
        query_dim: w[3],
        output_dim: w[4],
        cache: CacheShape {
            pages: w[5],
            page_size: w[6],
            heads: w[7],
            indices: w[8],
            key_strides: w[11..14].try_into().unwrap(),
            value_strides: w[14..17].try_into().unwrap(),
        },
        query_strides: [w[9], w[10]],
        plan: PlanShape {
            blocks: w[17],
            partial_rows: w[18],
            partition: w[19] != 0,
        },
        same_kv_strides: w[20] != 0,
        window_left: w[21] as i32,
        sm_scale: floats[0],
        rope_rcp_scale: floats[1],
        rope_rcp_theta: floats[2],
        launch: l,
    };
    assert_eq!(p.len(), 444);
    Fixture {
        merge: Merge {
            rows: a.rows,
            partial_rows: a.plan.partial_rows,
            heads: a.heads,
            head_dim: a.output_dim,
            launch: ml,
        },
        attention: a,
        views,
        reference: [p[..384].to_vec(), p[384..].to_vec()],
    }
}
fn bank() -> Vec<Fixture> {
    let data = std::fs::read(
        std::env::var_os("MODELOS_ATTENTION_BINDINGS").expect("original attention bank"),
    )
    .unwrap();
    assert_eq!(&data[..8], b"MOSATTN1");
    let mut p = &data[8..];
    let n = word(&mut p);
    let f = (0..n)
        .map(|_| {
            let size = word(&mut p) as usize;
            let f = fixture(&p[..size]);
            p = &p[size..];
            f
        })
        .collect();
    assert!(p.is_empty());
    f
}
impl Fixture {
    fn buffers<'a>(&self, v: &[MappedRange<'a>]) -> Buffers<'a> {
        let o = |i: usize| {
            if self.views[i].1 == 0 {
                None
            } else {
                Some(v[i])
            }
        };
        Buffers {
            query: v[0],
            cache: CacheBuffers {
                key: v[1],
                value: v[2],
                indices: v[3],
                indptr: v[4],
                last_page: v[5],
                rope_offsets: o(6),
            },
            query_indptr: v[7],
            output: v[8],
            lse: o(9),
            plan: PlanBuffers {
                requests: v[10],
                query_tiles: v[11],
                kv_tiles: v[12],
                merge_indptr: v[13],
                output_indptr: v[14],
                valid_mask: o(15),
                chunk_size: v[16],
                total_rows: o(17),
            },
        }
    }
    fn merge_buffers<'a>(&self, v: &[MappedRange<'a>]) -> MergeBuffers<'a> {
        MergeBuffers {
            partial: v[8],
            lse: v[9],
            indptr: v[13],
            output: v[18],
            output_lse: if self.views[19].1 == 0 {
                None
            } else {
                Some(v[19])
            },
            total_rows: if self.views[17].1 == 0 {
                None
            } else {
                Some(v[17])
            },
        }
    }
    fn mapped_views(&self) -> Vec<(u64, u64)> {
        self.views
            .iter()
            .enumerate()
            .map(|(i, &(a, n))| {
                if n == 0 {
                    (0x700000000 + i as u64 * 4096, 4)
                } else {
                    (a, n)
                }
            })
            .collect()
    }
    fn sixteen_rows(&mut self) {
        let a = &mut self.attention;
        a.rows = 16;
        a.requests = 16;
        a.cache.pages = 32769;
        a.cache.indices = 32768;
        a.plan.blocks = 16;
        a.plan.partial_rows = 16;
        a.launch.grid[0] = 16;
        self.merge.rows = 16;
        self.merge.partial_rows = 16;
        assert_eq!(a.query_strides, [a.heads * a.query_dim, a.query_dim]);
        assert_eq!(a.cache.page_size, 1);
        let sizes = [
            16 * a.heads as u64 * a.query_dim as u64 * 2,
            a.cache.pages as u64 * a.cache.key_strides[0] as u64,
            a.cache.pages as u64 * a.cache.value_strides[0] as u64,
            32768 * 4,
            17 * 4,
            16 * 4,
            0,
            17 * 4,
            16 * a.heads as u64 * a.output_dim as u64 * 2,
            16 * a.heads as u64 * 4,
            16 * 4,
            16 * 4,
            16 * 4,
            17 * 4,
            17 * 4,
            16,
            4,
            4,
            16 * a.heads as u64 * a.output_dim as u64 * 2,
            0,
        ];
        self.views = sizes
            .into_iter()
            .enumerate()
            .map(|(i, n)| {
                (
                    if n == 0 {
                        0
                    } else {
                        0x400000000 + i as u64 * (1 << 30)
                    },
                    n,
                )
            })
            .collect();
    }
}
#[test]
fn fast_divisor_matches_unsigned_division_at_edges_and_all_bit_widths() {
    for d in [1, 2, 3, 4, 6, 7, 8, 31, 257, 65537, u32::MAX] {
        let w = fast_divisor(d).unwrap();
        assert_eq!((w[0], w[4]), (d, d));
        for n in [0, 1, d - 1, d, u32::MAX - 1, u32::MAX]
            .into_iter()
            .chain((0..32).map(|i| 1u32 << i))
        {
            // Same CCCL uint32 division consumer used by the original kernel.
            let got = if w[1] == 0 {
                n >> w[3]
            } else {
                let v = if n == u32::MAX { n } else { n + w[2] };
                (((v as u64 * w[1] as u64) >> 32) as u32) >> w[3]
            };
            assert_eq!(got, n / d, "divisor={d}, dividend={n}");
        }
    }
    assert!(fast_divisor(0).is_err());
}
#[test]
#[ignore = "set MODELOS_ATTENTION_BINDINGS to original source bank; run with --include-ignored"]
fn all_original_attention_and_merge_packets_match_the_generated_sdk_abi() {
    let f = bank();
    assert!(!f.is_empty());
    let mut bytes = 0;
    for f in &f {
        let mut owner = support::Owner::new();
        let rv = f.mapped_views();
        let maps = views::captured_maps(&mut owner, &rv);
        let v = views::capture_views(&maps, &rv);
        let a = f.attention.build(f.buffers(&v)).unwrap();
        let m = f.merge.build(f.merge_buffers(&v)).unwrap();
        assert_eq!(a.parameters(), f.reference[0]);
        assert_eq!(m.parameters(), f.reference[1]);
        for (grid, block, shared, l) in [
            (a.grid, a.block, a.shared, f.attention.launch),
            (m.grid, m.block, m.shared, f.merge.launch),
        ] {
            assert_eq!((grid, block, shared), (l.grid, l.block, l.shared));
        }
        bytes += a.parameters().len() + m.parameters().len();
    }
    println!(
        "original attention pairs={} parameter_bytes={bytes} differences=0",
        f.len()
    );
}
#[test]
#[ignore = "set MODELOS_ATTENTION_BINDINGS to original source bank; run with --include-ignored"]
fn sixteen_owned_rows_change_geometry_and_reject_short_plan_query_cache_or_lse() {
    let mut f = bank().remove(0);
    f.sixteen_rows();
    let mut owner = support::Owner::new();
    let rv = f.mapped_views();
    let maps = views::captured_maps(&mut owner, &rv);
    let v = views::capture_views(&maps, &rv);
    let a = f.attention.build(f.buffers(&v)).unwrap();
    let m = f.merge.build(f.merge_buffers(&v)).unwrap();
    for at in [36, 360, 376] {
        assert_eq!(
            u32::from_le_bytes(a.parameters()[at..at + 4].try_into().unwrap()),
            16
        );
    }
    for (at, i) in [
        (0, 0),
        (64, 1),
        (72, 2),
        (112, 7),
        (304, 10),
        (312, 11),
        (320, 12),
        (368, 17),
    ] {
        assert_eq!(
            u64::from_le_bytes(a.parameters()[at..at + 8].try_into().unwrap()),
            v[i].address()
        );
    }
    assert_eq!(
        u32::from_le_bytes(m.parameters()[40..44].try_into().unwrap()),
        16
    );
    for i in [0, 1, 3, 9, 10, 18] {
        let mut short = views::capture_views(&maps, &rv);
        short[i] = MappedRange::new(short[i].mapping(), 0, short[i].bytes() - 1).unwrap();
        let refused = if i == 18 {
            f.merge.build(f.merge_buffers(&short)).is_err()
        } else {
            f.attention.build(f.buffers(&short)).is_err()
        };
        assert!(refused, "short view {i}");
    }
}
#[test]
#[ignore = "set MODELOS_ATTENTION_BINDINGS to original source bank; run with --include-ignored"]
fn direct_output_and_optional_arrays_keep_the_original_nonpartitioned_contract() {
    let mut f = bank().remove(0);
    f.sixteen_rows();
    f.attention.plan.partition = false;
    f.attention.plan.partial_rows = 1;
    for i in [9, 15, 17] {
        f.views[i] = (0, 0);
    }
    let mut owner = support::Owner::new();
    let rv = f.mapped_views();
    let maps = views::captured_maps(&mut owner, &rv);
    let mut v = views::capture_views(&maps, &rv);
    let a = f.attention.build(f.buffers(&v)).unwrap();
    assert_eq!(a.parameters()[380], 0);
    for at in [128, 344, 368] {
        assert_eq!(&a.parameters()[at..at + 8], &[0; 8]);
    }
    v[8] = MappedRange::new(v[8].mapping(), 0, f.views[8].1 / 16).unwrap();
    assert!(matches!(
        f.attention.build(f.buffers(&v)),
        Err(Error::Bounds)
    ));
}
