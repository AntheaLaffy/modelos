use modelos_core::memory::state::transfer::MappedRange;
// SPDX-License-Identifier: MIT
extern crate std;
use super::*;
use crate::flash::{
    self,
    mtp::tensor as W,
    native_hc::{Row, MAX_ROWS, MULTI_BYTES, PARAMETERS, ROW_BYTES},
    program::Registry,
};
use core::cell::UnsafeCell;
use modelos_core::{
    gpu::{entry::DriverWindows, execution::Key, launch::LocalStorage, program::Storage},
    image::{FileRange, ProgramPayload},
    memory::Tier,
    Handle, Work,
};
use std::vec::Vec;
#[path = "../../../tests/support/flash_catalogue.rs"]
mod catalogue;
#[path = "../../../tests/support/gpu_program.rs"]
mod support;
use support::Owner;
#[path = "../../../tests/support/flash_registry.rs"]
mod flash_registry;

fn source() -> &'static serde_json::Value {
    static SOURCE: std::sync::OnceLock<serde_json::Value> = std::sync::OnceLock::new();
    SOURCE.get_or_init(||{
        let output=std::process::Command::new("python3").current_dir("/workspaces/repository").arg("-c").arg(r#"
import json
from pathlib import Path
from kernels.capture.offload.prefill_state import OriginalPrograms
r=Path('/workspaces/modelos/jobs/item9-flash-agent-8k-20261123')
recipe=json.loads(Path('kernels/capture/image/rebuild.json').read_text())['graphs']['/local-nvme/model-disks/flash-parts.json']['offload_data']
a=OriginalPrograms(recipe['prefill_executable'],r/'capture-linked',r/'family/programs',r/'family/controls',kernel_modules=recipe['prefill_kernel_modules'])
out=[]
for p in a.programs['programs']:
 if not p['name'].startswith('mtp-draft-'):continue
 for c in a.invocations(p['name'],tolerate_missing=True):
  if c['values'] is None or not any(k in c['name'] for k in ('gr_down_v4_kernel','gr_up_v4_kernel')):continue
  pub=next(v for v in p['publications'] if v['seq']==c['publication'])
  raw=a.parameter_bytes(pub,c['constant0']+0x380,1376)
  out.append(dict(name=c['name'],parameters=list(raw),grid=c['grid'],block=c['block']))
print(json.dumps(out))
"#).output().unwrap();
        assert!(output.status.success(),"{}",std::string::String::from_utf8_lossy(&output.stderr));
        serde_json::from_slice(&output.stdout).unwrap()
    })
}
fn buffers<'a>(phase: Phase, rows: u32, previous: bool, arena: &'a Mapping) -> Buffers<'a> {
    let r = u64::from(rows);
    let mut offset = 0;
    let mut take = |bytes| {
        let p = MappedRange::new(arena, offset, bytes).unwrap();
        offset = (offset + bytes).next_multiple_of(256);
        p
    };
    let residual = take(r * 10240 * 4);
    let low = take(r * 320 * 4);
    let scales = take(r * 4 * 4);
    let injection = if phase == Phase::Output {
        None
    } else {
        Some(take(r * 4 * 4))
    };
    let mixed = take(r * 2560 * 4);
    let scratch = take(r * 4 * 2 * (320 + 4) * 4 + r * 4 * 4);
    let previous = previous.then(|| (take(r * 2560 * 4), take(r * 4 * 4)));
    Buffers {
        phase,
        read: ReadBuffers {
            rows,
            residual,
            low,
            scales,
            injection,
            mixed,
            scratch,
            previous,
        },
    }
}
fn short(r: MappedRange<'_>) -> MappedRange<'_> {
    MappedRange::new(
        r.mapping(),
        r.address() - r.mapping().virtual_address(),
        r.bytes() - 1,
    )
    .unwrap()
}
struct Observed {
    bytes: Vec<u8>,
    grid: [u32; 3],
    block: [u32; 3],
    shared: u32,
}
fn calls(model: &Model<'_>, p: &Buffers<'_>, maps: &[&Mapping]) -> Vec<Observed> {
    let mut out = Vec::new();
    model
        .native_mtp_hc_calls(p, maps, &mut |c| {
            assert!(c.cluster.is_none());
            out.push(Observed {
                bytes: c.parameters.to_vec(),
                grid: c.grid,
                block: c.block,
                shared: c.shared,
            });
            Ok(())
        })
        .unwrap();
    out
}
fn dense_pool(model: &Model<'_>, owner: &mut Owner) -> Mapping {
    let w = model.prompt().weights();
    let g = w.geometry().unwrap();
    let first = w.draft_tensor(W::EMBEDDING).unwrap().native;
    let last = w.draft_tensor(W::HIDDEN_NORM).unwrap().data + u64::from(g.n) * u64::from(g.hc) * 4;
    owner.map(first, last - first)
}

#[test]
fn mtp_hc_uses_own_source_tensors_and_checks_pending_writes_before_emission() {
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(|| {
            let data = flash::runtime::tests::physical_parts().unwrap();
            let mut model = Model::parse(&data).unwrap();
            model.prompt = flash::Prompt::parse(catalogue::load()).unwrap();
            let mut owner = Owner::new();
            let pool = dense_pool(&model, &mut owner);
            let arena = owner.map(0xb800000000, 2 << 20);
            let maps = [&pool, &arena];
            let w = model.prompt().weights();
            let phases = [
                (Phase::Attention, W::HC_NORM),
                (Phase::Ffn, W::FFN_NORM),
                (Phase::Output, W::MIXER_NORM),
            ];
            let mut found = [0; 3];
            for c in source().as_array().unwrap() {
                let mut raw: Vec<u8> = serde_json::from_value(c["parameters"].clone()).unwrap();
                assert_eq!(raw.len(), PARAMETERS);
                let norm = flash::record::<u64>(&raw, 40).unwrap();
                let index = phases
                    .iter()
                    .position(|(_, r)| w.draft_tensor(*r).unwrap().data == norm)
                    .unwrap();
                let rows = flash::record::<u32>(&raw, (MAX_ROWS * ROW_BYTES + 8) as u64).unwrap();
                let p = buffers(phases[index].0, rows, raw[16] != 0, &arena);
                let actual = calls(&model, &p, &maps);
                let at = if c["name"].as_str().unwrap().contains("gr_down_v4_kernel") {
                    0
                } else {
                    1
                };
                let a = &actual[at];
                for i in 0..rows as usize {
                    let base = i * ROW_BYTES;
                    for off in [0, 8, 24, 32, 80, 88, 96, 104] {
                        raw[base + off..base + off + 8]
                            .copy_from_slice(&a.bytes[base + off..base + off + 8]);
                    }
                    // Original unnamed C++ padding is not part of the ABI.
                    for (off, n) in [(0, 16), (16, 1), (24, 48), (72, 4), (80, 88)] {
                        assert_eq!(
                            &raw[base + off..base + off + n],
                            &a.bytes[base + off..base + off + n]
                        );
                    }
                }
                for off in [MAX_ROWS * ROW_BYTES, MULTI_BYTES, MULTI_BYTES + 8] {
                    raw[off..off + 8].copy_from_slice(&a.bytes[off..off + 8]);
                }
                assert_eq!(
                    &raw[MAX_ROWS * ROW_BYTES..MAX_ROWS * ROW_BYTES + 12],
                    &a.bytes[MAX_ROWS * ROW_BYTES..MAX_ROWS * ROW_BYTES + 12]
                );
                assert_eq!(&raw[MULTI_BYTES..], &a.bytes[MULTI_BYTES..]);
                assert_eq!(c["grid"], serde_json::json!(a.grid));
                assert_eq!(c["block"], serde_json::json!(a.block));
                found[index] += 1;
            }
            assert!(found.iter().all(|n| *n > 0));
            std::println!("Original MTP HC launches by attention/FFN/output phase: {found:?}");
            for (phase, _) in phases {
                for rows in 1..=8 {
                    for previous in [false, true] {
                        let p = buffers(phase, rows, previous, &arena);
                        let a = calls(&model, &p, &maps);
                        assert_eq!(a.len(), 2);
                        assert_eq!(a[0].grid, [21, 4, 1]);
                        assert_eq!(a[1].grid, [160, 1, 1]);
                        assert_eq!((a[0].shared, a[1].shared), (rows * 2560 * 4, 0));
                        for i in 0..rows as usize {
                            let r =
                                flash::record::<Row>(&a[0].bytes, (i * ROW_BYTES) as u64).unwrap();
                            assert_eq!(r.apply, previous);
                            assert_eq!(r.residual_out, r.residual);
                            assert_eq!(
                                r.residual,
                                p.read.residual.address() + i as u64 * 10240 * 4
                            );
                            assert_eq!(r.inject == 0, phase == Phase::Output);
                            assert_eq!(r.injection_out == 0, phase == Phase::Output);
                        }
                        let mut bad = Vec::new();
                        bad.push(Buffers {
                            read: ReadBuffers {
                                low: short(p.read.low),
                                ..p.read
                            },
                            ..p
                        });
                        bad.push(Buffers {
                            read: ReadBuffers {
                                scratch: short(p.read.scratch),
                                ..p.read
                            },
                            ..p
                        });
                        bad.push(Buffers {
                            read: ReadBuffers {
                                scales: p.read.low,
                                ..p.read
                            },
                            ..p
                        });
                        if phase != Phase::Output {
                            bad.push(Buffers {
                                read: ReadBuffers {
                                    injection: None,
                                    ..p.read
                                },
                                ..p
                            });
                        } else {
                            // The source may pass dummy_inj_ to a no-injection
                            // mixer. It is unused and can alias another output.
                            let dummy = Buffers {
                                read: ReadBuffers {
                                    injection: Some(p.read.scales),
                                    ..p.read
                                },
                                ..p
                            };
                            let a = calls(&model, &dummy, &maps);
                            assert_eq!(flash::record::<Row>(&a[0].bytes, 0).unwrap().inject, 0);
                        }
                        if let Some((bo, inj)) = p.read.previous {
                            bad.push(Buffers {
                                read: ReadBuffers {
                                    previous: Some((short(bo), inj)),
                                    ..p.read
                                },
                                ..p
                            });
                        }
                        for (case, q) in bad.into_iter().enumerate() {
                            let accepted = case == 2
                                || q.read
                                    .previous
                                    .zip(p.read.previous)
                                    .is_some_and(|(a, b)| a.0.bytes() < b.0.bytes());
                            let mut emitted = 0;
                            let result = model.native_mtp_hc_calls(&q, &maps, &mut |_| {
                                emitted += 1;
                                Ok(())
                            });
                            assert_eq!(result.is_ok(), accepted, "case {case}");
                            assert_eq!(emitted, if accepted { 2 } else { 0 });
                        }
                        for operands in [&maps[..], &maps[..1], &maps[1..]] {
                            let accepted = operands.iter().any(|m| core::ptr::eq(*m, &pool));
                            let mut emitted = 0;
                            let result = model.native_mtp_hc_calls(&p, operands, &mut |_| {
                                emitted += 1;
                                Ok(())
                            });
                            assert_eq!(result.is_ok(), accepted);
                            assert_eq!(emitted, if accepted { 2 } else { 0 });
                        }
                    }
                }
            }
        })
        .unwrap()
        .join()
        .unwrap();
}
