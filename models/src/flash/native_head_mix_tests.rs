// SPDX-License-Identifier: MIT
extern crate std;
#[path = "../../../tests/support/flash_catalogue.rs"]
mod catalogue;
#[path = "../../../tests/support/gpu_program.rs"]
mod support;
use super::*;
use crate::flash::{self, native_hc};
use core::cell::RefCell;
use modelos_core::model::graph::{self, Graph, Places, Resolved, MAX_BUFFERS};
use std::vec::Vec;

fn source() -> &'static serde_json::Value {
    static SOURCE: std::sync::OnceLock<serde_json::Value> = std::sync::OnceLock::new();
    SOURCE.get_or_init(|| {
        let output=std::process::Command::new("python3").current_dir("/workspaces/repository").arg("-c").arg(r#"
import json
from pathlib import Path
from kernels.capture.offload.prefill_state import OriginalPrograms
r=Path('/workspaces/modelos/jobs/item9-flash-agent-8k-20261123')
c=json.loads(Path('kernels/capture/image/rebuild.json').read_text())['graphs']['/local-nvme/model-disks/flash-parts.json']['offload_data']
a=OriginalPrograms(c['prefill_executable'],r/'capture-linked',r/'family/programs',r/'family/controls',kernel_modules=c['prefill_kernel_modules'])
out=[]
for rows in (1,2,4,5,6):
 p=next(p for p in a.programs['programs'] if p['name'].startswith(f'window-{rows}-'))
 calls=a.invocations(p['name'],tolerate_missing=True,ordinals=set(range(p['qmds']-24,p['qmds'])))
 v=[v for v in calls if 'gr_up_v4_kernel' in v['name']][-1]
 pub=next(pub for pub in p['publications'] if pub['seq']==v['publication'])
 raw=a.parameter_bytes(pub,v['constant0']+0x380,1376)
 out.append(dict(rows=rows,name=v['name'],parameters=list(raw),grid=v['grid'],block=v['block']))
print(json.dumps(out))
"#).output().unwrap();
        assert!(output.status.success(),"{}",std::string::String::from_utf8_lossy(&output.stderr));
        serde_json::from_slice(&output.stdout).unwrap()
    })
}

fn source_bytes(rows: u32) -> Vec<u8> {
    source()
        .as_array()
        .unwrap()
        .iter()
        .find(|v| v["rows"] == rows)
        .unwrap()["parameters"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as u8)
        .collect()
}

#[test]
fn final_mixer_source_has_global_weights_and_no_injection_or_write() {
    let data = flash::runtime::tests::physical_parts().unwrap();
    let model = Model::parse(&data).unwrap();
    let weights = model.prompt().weights();
    let globals = [1, 2, 3].map(|role| weights.global(role).unwrap());
    for rows in [1, 2, 4, 5, 6] {
        let raw = source_bytes(rows);
        for i in 0..rows {
            let p =
                flash::record::<native_hc::Row>(&raw, u64::from(i) * native_hc::ROW_BYTES as u64)
                    .unwrap();
            assert!(!p.apply);
            assert_eq!(
                (p.norm, p.down, p.up),
                (globals[0].data, globals[1].data, globals[2].data)
            );
            assert_eq!(
                (
                    p.inject,
                    p.injection_out,
                    p.previous_output,
                    p.previous_injection
                ),
                (0, 0, 0, 0)
            );
            assert_eq!(
                (
                    p.q8_down,
                    p.q8_up,
                    p.q8_inject,
                    p.q8_mixed,
                    p.q8_count,
                    p.down_scale,
                    p.up_scale
                ),
                (0, 0, 0, 0, 0, 0, 0)
            );
        }
        assert_eq!(
            flash::record::<u32>(
                &raw,
                (native_hc::MAX_ROWS * native_hc::ROW_BYTES + 8) as u64
            )
            .unwrap(),
            rows
        );
    }
}

struct Ports<'a>(&'a Mapping);
impl Places for Ports<'_> {
    fn weight(&self, _: u32, _: u32) -> modelos_core::Result<(u64, u64)> {
        unreachable!()
    }
    fn state(&self, _: u32) -> modelos_core::Result<(u64, u64)> {
        unreachable!()
    }
    fn live(&self, _: u32, role: u32) -> modelos_core::Result<(u64, u64)> {
        assert_eq!(role, flash::vocabulary::MTP_RESIDUAL);
        Ok((self.0.virtual_address(), self.0.bytes()))
    }
}
struct Slice<'m, 'a, 'image> {
    model: &'m Model<'image>,
    maps: &'m [&'a Mapping],
    calls: RefCell<Vec<(Vec<u8>, [u32; 3], [u32; 3], u32)>>,
}
impl Slice<'_, '_, '_> {
    fn emit(&self, op: &str, _: u32, rows: u32, o: &[Resolved]) -> modelos_core::Result<()> {
        assert_eq!(op, "native_head_mix");
        let range = |i: usize| flash::program::locate(self.maps, o[i].value, o[i].bytes).unwrap();
        self.model
            .native_head_mix_calls(
                &Mix {
                    rows,
                    residual: range(0),
                    low: range(1),
                    scales: range(2),
                    mixed: range(3),
                    scratch: range(4),
                },
                &[],
                self.maps,
                &mut |c| {
                    self.calls.borrow_mut().push((
                        c.parameters.to_vec(),
                        c.grid,
                        c.block,
                        c.shared,
                    ));
                    Ok(())
                },
            )
            .map_err(|_| modelos_core::Error::Invalid)
    }
}

#[test]
fn native_head_graph_mixes_all_widths_without_mutating_raw_residuals() {
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(|| {
            let data = flash::runtime::tests::physical_parts().unwrap();
            let mut model = Model::parse(&data).unwrap();
            model.prompt = flash::Prompt::parse(catalogue::load()).unwrap();
            let g = model.prompt().weights().geometry().unwrap();
            let mut owner = support::Owner::new();
            let mut spans = Vec::new();
            for role in 1..=3 {
                let w = model.prompt().weights().global(role).unwrap();
                let size =
                    u64::from(w.ne0) * u64::from(w.ne1.max(1)) * if w.kind == 0 { 4 } else { 2 };
                spans.push((w.data & !4095, (w.data + size).next_multiple_of(4096)));
            }
            spans.sort();
            let mut merged: Vec<(u64, u64)> = Vec::new();
            for (lo, hi) in spans {
                if let Some(last) = merged.last_mut().filter(|last| lo <= last.1) {
                    last.1 = last.1.max(hi);
                } else {
                    merged.push((lo, hi));
                }
            }
            let weights: Vec<_> = merged
                .into_iter()
                .map(|(lo, hi)| owner.map(lo, hi - lo))
                .collect();
            let residual = owner.map(0xb800000000, 8 * u64::from(g.n) * u64::from(g.hc) * 4);
            let mut bytes = std::vec![0;flash::arch::GRAPH_BYTES];
            let n = flash::arch::decode_head_mix(&model, &mut bytes).unwrap();
            let graph = Graph::parse(&bytes[..n]).unwrap();
            for rows in 1..=8 {
                let mut offsets = [0; MAX_BUFFERS];
                let n = graph.layout(rows, &mut offsets).unwrap();
                let arena = owner.map(0xa000000000, n);
                let mut maps: Vec<_> = weights.iter().collect();
                maps.extend([&residual, &arena]);
                let slice = Slice {
                    model: &model,
                    maps: &maps,
                    calls: RefCell::new(Vec::new()),
                };
                assert_eq!(
                    graph::compose(
                        &graph,
                        &Ports(&residual),
                        0..1,
                        1 << flash::arch::segment::HEAD,
                        rows,
                        arena.virtual_address(),
                        core::convert::identity,
                        |op, layer, rows, operands| slice.emit(op, layer, rows, operands),
                    )
                    .unwrap(),
                    1
                );
                let calls = slice.calls.borrow();
                assert_eq!(calls.len(), 2);
                assert_eq!(calls[0].1, [21, 4, 1]);
                assert_eq!(calls[0].2, [256, 1, 1]);
                assert_eq!(calls[0].3, rows * 2560 * 4);
                assert_eq!(calls[1].1, [160, 1, 1]);
                assert_eq!(calls[1].2, [256, 1, 1]);
                assert_eq!(calls[1].3, 0);
                assert_eq!(calls[0].0, calls[1].0);
                for i in 0..rows {
                    let p = flash::record::<native_hc::Row>(
                        &calls[0].0,
                        u64::from(i) * native_hc::ROW_BYTES as u64,
                    )
                    .unwrap();
                    assert_eq!(
                        p.residual,
                        residual.virtual_address() + u64::from(i) * 10240 * 4
                    );
                    assert_eq!(p.residual_out, p.residual);
                    assert!(!p.apply);
                    assert_eq!(
                        (
                            p.inject,
                            p.injection_out,
                            p.previous_output,
                            p.previous_injection
                        ),
                        (0, 0, 0, 0)
                    );
                }
                if [1, 2, 4, 5, 6].contains(&rows) {
                    let mut raw = source_bytes(rows);
                    // Relocate only original operand pointers; scalar and null
                    // fields retain the original final-mixer conventions.
                    for i in 0..rows as usize {
                        let base = i * native_hc::ROW_BYTES;
                        for offset in [0, 8, 40, 48, 56, 80, 88, 104] {
                            raw[base + offset..base + offset + 8]
                                .copy_from_slice(&calls[0].0[base + offset..base + offset + 8]);
                        }
                        for (offset, size) in [(0, 16), (16, 1), (24, 48), (72, 4), (80, 88)] {
                            assert_eq!(
                                &calls[0].0[base + offset..base + offset + size],
                                &raw[base + offset..base + offset + size]
                            );
                        }
                    }
                }
                drop(calls);
                let range = |offset: u64, size| MappedRange::new(&arena, offset, size).unwrap();
                let p = Mix {
                    rows,
                    residual: MappedRange::new(&residual, 0, residual.bytes()).unwrap(),
                    low: range(offsets[0], u64::from(rows) * 320 * 4),
                    scales: range(offsets[1], u64::from(rows) * 4 * 4),
                    mixed: range(offsets[2], u64::from(rows) * 2560 * 4),
                    scratch: range(offsets[3], u64::from(rows) * 4 * (2 * 324 + 1) * 4),
                };
                let mut emitted = 0;
                let mut refuse = |_: Call<'_>| {
                    emitted += 1;
                    Ok(())
                };
                let alias = Mix {
                    mixed: p.residual,
                    ..p
                };
                assert_eq!(
                    model.native_head_mix_calls(&alias, &[], &maps, &mut refuse),
                    Err(Error::Invalid)
                );
                assert_eq!(emitted, 0);
                drop(slice);
                drop(maps);
                owner.retire(arena);
            }
            owner.retire(residual);
            for w in weights {
                owner.retire(w);
            }
        })
        .unwrap()
        .join()
        .unwrap();
}
