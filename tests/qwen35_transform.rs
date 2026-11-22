// SPDX-License-Identifier: MIT
use modelos_core::memory::state::transfer::MappedRange;
use modelos_models::qwen3_5::transform::{QkBuffers, QkRope, QkStrides, RopeBuffers, SigmoidGate};
#[path = "support/gpu_program.rs"]
mod support;
#[path = "support/capture_views.rs"]
mod views;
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
fn buffers<'a>(v: &[MappedRange<'a>]) -> QkBuffers<'a> {
    QkBuffers {
        query_gate: v[0],
        key: v[1],
        query_output: v[2],
        key_output: v[3],
        gate: v[4],
        query_weight: v[5],
        key_weight: v[6],
        cos_sin: v[7],
        positions: v[8],
        axis_map: v[9],
    }
}
fn strides(w: &[u32]) -> QkStrides {
    QkStrides {
        query_gate: w[0],
        key: w[1],
        query_output: w[2],
        key_output: w[3],
        gate: w[4],
        cos_sin: w[5],
        position_axis: w[6],
    }
}
#[test]
#[ignore = "set MODELOS_TRANSFORM_BINDINGS to original serving bank; run with --include-ignored"]
fn every_original_transform_matches_parameters_and_launch() {
    let data = std::fs::read(
        std::env::var_os("MODELOS_TRANSFORM_BINDINGS").expect("original QK/gate source bank"),
    )
    .unwrap();
    assert_eq!(&data[..8], b"MOSQKG01");
    let mut p = &data[8..];
    let count = word(&mut p);
    assert!(count > 0);
    let mut bytes = 0;
    for _ in 0..count {
        let n = word(&mut p);
        let w: Vec<_> = (0..n).map(|_| word(&mut p)).collect();
        let n = word(&mut p);
        let objects: Vec<_> = (0..n).map(|_| (wide(&mut p), wide(&mut p))).collect();
        let mut owner = support::Owner::new();
        let maps = views::captured_maps(&mut owner, &objects);
        let v = views::capture_views(&maps, &objects);
        let (args, grid, block, shared) = if w[0] == 1 {
            let c = QkRope {
                query_heads: w[2],
                kv_heads: w[3],
                head_dim: w[4],
                rotary_dim: w[5],
                threads: w[6],
                shared: w[7],
            }
            .build(w[1], w[8], strides(&w[9..]), buffers(&v))
            .unwrap();
            (c.parameters().to_vec(), c.grid, c.block, c.shared)
        } else if w[0] == 3 {
            let b = RopeBuffers {
                query_gate: v[0],
                key: v[1],
                query_output: v[2],
                key_output: v[3],
                gate: v[4],
                query_weight: v[5],
                key_weight: v[6],
                cos_sin: v[7],
                positions: v[8],
            };
            let c = QkRope {
                query_heads: w[2],
                kv_heads: w[3],
                head_dim: w[4],
                rotary_dim: w[5],
                threads: w[6],
                shared: w[7],
            }
            .build_rope(w[1], w[8], b)
            .unwrap();
            (c.parameters().to_vec(), c.grid, c.block, c.shared)
        } else {
            let c = SigmoidGate {
                hidden: w[2],
                head_dim: w[3],
                tile: w[4],
                threads: w[5],
            }
            .build(w[1], w[6], w[7], v[0], v[1], v[2])
            .unwrap();
            (c.parameters().to_vec(), c.grid, c.block, c.shared)
        };
        let expected_grid = core::array::from_fn(|_| word(&mut p));
        let expected_block = core::array::from_fn(|_| word(&mut p));
        let expected_shared = word(&mut p);
        let n = word(&mut p) as usize;
        assert_eq!(
            (grid, block, shared),
            (expected_grid, expected_block, expected_shared)
        );
        assert_eq!(args, &p[..n]);
        p = &p[n..];
        bytes += n;
    }
    assert!(p.is_empty());
    println!("original QK/gate transforms={count} parameter_bytes={bytes} differences=0");
}
#[test]
fn sixteen_rows_use_live_three_axis_positions_and_strided_projection_views() {
    let words = [14336, 14336, 6144, 1024, 6144, 64, 16];
    let sizes = [
        (15 * 14336 + 12288) * 2,
        (15 * 14336 + 1024) * 2,
        16 * 6144 * 2,
        16 * 1024 * 2,
        16 * 6144 * 2,
        512,
        512,
        128 * 64 * 4,
        3 * 16 * 8,
        32 * 8,
    ];
    let objects: Vec<_> = sizes
        .iter()
        .enumerate()
        .map(|(i, &n)| (0x400000000 + i as u64 * (1 << 28), n))
        .collect();
    let mut owner = support::Owner::new();
    let maps = views::captured_maps(&mut owner, &objects);
    let v = views::capture_views(&maps, &objects);
    let qk = QkRope {
        query_heads: 24,
        kv_heads: 4,
        head_dim: 256,
        rotary_dim: 64,
        threads: 128,
        shared: 16,
    };
    let c = qk.build(16, 128, strides(&words), buffers(&v)).unwrap();
    assert_eq!(c.grid, [16, 28, 1]);
    for (i, view) in v.iter().enumerate() {
        assert_eq!(
            &c.parameters()[i * 8..i * 8 + 8],
            &view.address().to_le_bytes()
        );
    }
    assert_eq!(&c.parameters()[104..108], &16u32.to_le_bytes());
    assert_eq!(&c.parameters()[108..], &[0; 20]);
    for role in 0..10 {
        let mut short = views::capture_views(&maps, &objects);
        short[role] = MappedRange::new(short[role].mapping(), 0, short[role].bytes() - 1).unwrap();
        assert!(
            qk.build(16, 128, strides(&words), buffers(&short)).is_err(),
            "role {role}"
        );
    }
    let mut bad = words;
    bad[6] = 15;
    assert!(qk.build(16, 128, strides(&bad), buffers(&v)).is_err());
}
#[test]
fn sigmoid_gate_preserves_head_stride_and_supports_in_place_output() {
    let objects = [
        (0x400000000, 16 * 6144 * 2),
        (0x500000000, (15 * 12288 + 23 * 512 + 256) * 2),
    ];
    let mut owner = support::Owner::new();
    let maps = views::captured_maps(&mut owner, &objects);
    let v = views::capture_views(&maps, &objects);
    let gate = SigmoidGate {
        hidden: 6144,
        head_dim: 256,
        tile: 1024,
        threads: 128,
    };
    let c = gate.build(16, 12288, 512, v[0], v[1], v[0]).unwrap();
    assert_eq!(c.grid, [16, 6, 1]);
    assert_eq!(&c.parameters()[..8], &c.parameters()[8..16]);
    assert_eq!(&c.parameters()[24..28], &12288u32.to_le_bytes());
    assert_eq!(&c.parameters()[28..32], &512u32.to_le_bytes());
    let short = MappedRange::new(v[1].mapping(), 0, v[1].bytes() - 1).unwrap();
    assert!(gate.build(16, 12288, 512, v[0], short, v[0]).is_err());
}
