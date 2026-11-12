// SPDX-License-Identifier: MIT
use modelos_gpu_native::{vllm_copy::*, Cubin, Error};
fn word(p: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(p[at..at + 4].try_into().unwrap())
}
fn raw(hex: &str) -> Vec<u8> {
    hex.as_bytes()
        .chunks_exact(2)
        .map(|b| u8::from_str_radix(std::str::from_utf8(b).unwrap(), 16).unwrap())
        .collect()
}
#[test]
fn live_offset_descriptors_express_both_full_group_transposes() {
    for direction in [Direction::ToGroupMajor, Direction::ToHeadMajor] {
        let c = GroupCopy {
            direction,
            sequences: 16,
            source: 0x100000000,
            destination: 0x200000000,
        };
        let l = c.build().unwrap();
        let p = l.parameters;
        assert_eq!(word(&p, 0), 65536);
        assert_eq!(word(&p, 8), 4);
        assert_eq!(
            (l.grid, l.block, l.dynamic_shared),
            ([128, 1, 1], [128, 1, 1], 0)
        );
        assert_eq!(&p[512..520], c.destination.to_le_bytes());
        assert_eq!(&p[520..528], c.source.to_le_bytes());
        // Independent semantic tensor indexing for every element. Evaluate
        // CPU descriptor offsets only, without emulating GPU arithmetic/math.
        for b in 0..16 {
            for h in 0..8 {
                for g in 0..4 {
                    for d in 0..128 {
                        let head = ((b * 8 + h) * 4 + g) * 128 + d;
                        let group = ((b * 4 + g) * 8 + h) * 128 + d;
                        let (dest, src) = match direction {
                            Direction::ToGroupMajor => (group, head),
                            Direction::ToHeadMajor => (head, group),
                        };
                        let mut remaining = dest;
                        let mut offsets = [0; 2];
                        for dim in 0..4 {
                            let size = word(&p, 12 + dim * 12);
                            assert_eq!(word(&p, 16 + dim * 12), 1);
                            assert_eq!(word(&p, 20 + dim * 12), size.trailing_zeros());
                            let index = remaining % size;
                            remaining /= size;
                            offsets[0] += index * word(&p, 312 + dim * 8);
                            offsets[1] += index * word(&p, 316 + dim * 8);
                        }
                        assert_eq!(remaining, 0);
                        assert_eq!(offsets, [dest * 2, src * 2]);
                    }
                }
            }
        }
    }
    let mut c = GroupCopy {
        direction: Direction::ToGroupMajor,
        sequences: 16,
        source: 0x100000000,
        destination: 0x200000000,
    };
    c.destination = c.source + 16;
    assert!(matches!(c.build(), Err(Error::Invalid)));
    c.destination = 1 << 57;
    assert!(matches!(c.build(), Err(Error::Bounds)));
    c.destination = (1 << 57) - 16;
    assert!(matches!(c.build(), Err(Error::Bounds)));
    c.destination = 0;
    assert!(matches!(c.build(), Err(Error::Invalid)));
    c.destination = 0x200000001;
    assert!(matches!(c.build(), Err(Error::Invalid)));
    c.sequences = 1;
    assert!(matches!(c.build(), Err(Error::Unsupported)));
}
#[test]
fn all_original_group_copy_live_fields_and_launches_match() {
    let report = "/workspaces/modelos/jobs/core-qwen8b-codex-vllm-capture-r7/provenance-r2.json";
    if !std::path::Path::new(report).is_file() {
        eprintln!("SKIP external original r7 witnesses absent");
        return;
    }
    let code = r#"import hashlib,json,sys
checked={}
for e in json.load(open(sys.argv[1]))['executions']:
 for k in e['kernels']:
  if 'direct_copy_kernel_cuda' not in k['name']:continue
  c=k['loaded_module_candidates'][0];p=k['provenance']['launch']['parameters']
  assert len(p)==2 and [(a['offset'],a['size']) for a in p]==[(0,4),(8,536)]
  if c['file'] not in checked:checked[c['file']]=hashlib.sha256(open(c['file'],'rb').read()).hexdigest()
  assert checked[c['file']]==c['sha256']
  print(k['name'],c['file'],c['sha256'],*k['grid'],*k['block'],k['dynamic_shared'],p[0]['hex'],p[1]['hex'])
"#;
    let out = std::process::Command::new("python3")
        .args(["-c", code, report])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let mut counts = [0, 0];
    for line in std::str::from_utf8(&out.stdout).unwrap().lines() {
        let x: Vec<_> = line.split_whitespace().collect();
        assert_eq!(x[0], ENTRY);
        assert_eq!(x[2], CUBIN_SHA256);
        let a = raw(x[10]);
        let b = raw(x[11]);
        assert_eq!(a.len(), 4);
        assert_eq!(b.len(), 536);
        let direction = match word(&b, 16) {
            8 => {
                counts[0] += 1;
                Direction::ToGroupMajor
            }
            4 => {
                counts[1] += 1;
                Direction::ToHeadMajor
            }
            _ => panic!("unexpected source layout"),
        };
        let wide = |at: usize| u64::from_le_bytes(b[at..at + 8].try_into().unwrap());
        let l = GroupCopy {
            direction,
            sequences: 16,
            source: wide(512),
            destination: wide(504),
        }
        .build()
        .unwrap();
        assert_eq!(&l.parameters[..4], a);
        // dims4; only four initialized dividers and strides are accessed by
        // original OffsetCalculator::get(). Remaining dimensions/capture
        // bytes contain unrelated stack data and are canonical zero here.
        for (start, end) in [(0, 52), (304, 336), (504, 520)] {
            assert_eq!(&l.parameters[8 + start..8 + end], &b[start..end]);
        }
        let v: Vec<u32> = x[3..10].iter().map(|s| s.parse().unwrap()).collect();
        assert_eq!(l.grid, v[..3]);
        assert_eq!(l.block, v[3..6]);
        assert_eq!(l.dynamic_shared, v[6]);
        let bytes = std::fs::read(x[1]).unwrap();
        let cubin = Cubin::parse(&bytes).unwrap();
        let kernel = cubin.kernel(ENTRY).unwrap();
        let mut args: Vec<_> = kernel
            .parameters()
            .map(|a| {
                let a = a.unwrap();
                (a.offset, a.bytes)
            })
            .collect();
        args.sort_unstable();
        assert_eq!(args, [(0, 4), (8, 536)]);
        let mut cb = vec![0; 4096];
        kernel
            .arguments(&mut cb, &[&l.parameters[..4], &l.parameters[8..]])
            .unwrap();
        assert_eq!(
            &cb[kernel.parameter_base as usize..kernel.parameter_base as usize + 544],
            l.parameters
        );
    }
    assert_eq!(counts, [36, 36]);
    eprintln!(
        "Matched72 original group copy live descriptors and geometry {:?}",
        counts
    );
}
