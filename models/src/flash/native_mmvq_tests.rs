// SPDX-License-Identifier: MIT
//! Retained original ELF/argument evidence, and actual mapping admission.
extern crate std;
use super::*;
use std::vec::Vec;

#[test]
fn native_projection_arguments_and_all_registered_variants_bind_original_entries() {
    let output=std::process::Command::new("python3")
        .current_dir("/workspaces/repository").arg("-c").arg(r#"
import json,re
from pathlib import Path
from kernels.capture.offload.prefill_state import OriginalPrograms
from models.flash.programs import NATIVE_MMVQ_KERNELS,functions
r=Path('/workspaces/modelos/jobs/item9-flash-agent-8k-20261123')
recipe=json.loads(Path('kernels/capture/image/rebuild.json').read_text())['graphs']['/local-nvme/model-disks/flash-parts.json']['offload_data']
a=OriginalPrograms(recipe['prefill_executable'],r/'capture-linked',r/'family/programs',r/'family/controls',kernel_modules=recipe['prefill_kernel_modules'])
names=sorted({n for module in recipe['prefill_kernel_modules'] for n in functions(Path(module).read_bytes()) if 'native_mmvq_cu' in n})
for role,space,ident,targs,*source in NATIVE_MMVQ_KERNELS:
 pattern=re.compile('^_ZN'+re.escape(space)+'.*?'+re.escape(f'{len(ident)}{ident}{targs}')+'E')
 assert len([n for n in names if pattern.search(n) and source[0] in n])==1,role
out=[]
for rows in [1,2,4,5,6]:
 p=next(p for p in a.programs['programs'] if p['name'].startswith(f'window-{rows}-'))
 seen=set()
 for c in a.invocations(p['name'],ordinals=set(range(512))):
  name=c['name']
  if not any(k in name for k in ('27native_quantize_q8_1_kernelE','29native_q8_1_interleave_kernelE','23native_q4_k_mmvq_kernelI','23native_q6_k_mmvq_kernelI','23native_q5_k_mmvq_kernelI','25native_iq4_xs_mmvq_kernelI','24native_mmvq_multi_kernelINS1_9Q4K','24native_mmvq_multi_kernelINS1_9Q6K','24native_mmvq_multi_kernelINS1_9Q5K','24native_mmvq_multi_kernelINS1_11IQ4XS','21native_mmvq_il_kernelINS1_5IlQ4K','21native_mmvq_il_kernelINS1_5IlQ6K','21native_mmvq_il_kernelINS1_5IlQ5K','21native_mmvq_il_kernelINS1_7IlIQ4XS')):continue
  if name in seen:continue
  seen.add(name)
  size=max(off+n for _,off,n in c['layout'])
  pub=next((v for v in p['publications'] if v['seq']==c['publication']),None)
  raw=a.parameter_bytes(pub,c['constant0']+0x380,size)
  warp=re.search(r'(?:IlQ[456]K|IlIQ4XS)ELi\d+ELi(\d+)EEE',name)
  kind=12 if 'q4_k_' in name or 'Q4K' in name else 13 if 'q5_k_' in name or 'Q5K' in name else 23 if 'iq4_xs_' in name or 'IQ4XS' in name else 14
  out.append(dict(rows=rows,kind=kind,warp_rows=int(warp[1]) if warp else 0,name=name,parameters=list(raw),grid=c['grid'],block=c['block']))
print(json.dumps(dict(calls=out,names=names,entries=len(NATIVE_MMVQ_KERNELS))))
"#).output().unwrap();
    assert!(
        output.status.success(),
        "{}",
        std::string::String::from_utf8_lossy(&output.stderr)
    );
    let source: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(source["entries"], 136);
    let names: Vec<_> = source["names"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap())
        .collect();
    for inputs in [512, 2560] {
        for kind in [12, 13, 14, 23] {
            for columns in 1..=8 {
                for warp_rows in [0, 1, 2, 4] {
                    let s = Selection::new(
                        PromptNativeMmvq {
                            kind,
                            columns,
                            outputs: 10240,
                            warp_rows,
                        },
                        inputs,
                    )
                    .unwrap();
                    assert_eq!(
                        names
                            .iter()
                            .filter(|n| n.contains(s.symbol.as_str()))
                            .count(),
                        1,
                        "{}",
                        s.symbol
                    );
                }
            }
        }
    }
    let calls = source["calls"].as_array().unwrap();
    assert!(calls.len() >= 20, "{}", calls.len());
    for call in calls {
        let name = call["name"].as_str().unwrap();
        let raw: Vec<u8> = call["parameters"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u8)
            .collect();
        let mut padded = raw.clone();
        padded.resize(48, 0);
        let rows = call["rows"].as_u64().unwrap() as u32;
        let (parameters, grid, block) = if name.contains(QUANTIZE_KEY) {
            let q = crate::flash::record::<Quantize>(&padded, 0).unwrap();
            assert_eq!(q.elements % rows, 0);
            assert_eq!(
                q8_bytes(q.elements / rows, rows).unwrap(),
                u64::from(q.elements / 32) * 36
            );
            (
                q.parameters().bytes().to_vec(),
                [q.elements.div_ceil(256), 1, 1],
                [256, 1, 1],
            )
        } else if name.contains(INTERLEAVE_KEY) {
            let i = crate::flash::record::<Interleave>(&padded, 0).unwrap();
            let original = Interleave::new(i.input, i.block_major, i.blocks * 32, rows).unwrap();
            assert_eq!(
                (i.position_major, i.scales, i.columns_padded),
                (
                    original.position_major,
                    original.scales,
                    original.columns_padded
                )
            );
            (
                original.parameters().bytes().to_vec(),
                [i.elements.div_ceil(256), 1, 1],
                [256, 1, 1],
            )
        } else {
            let il = name.contains("native_mmvq_il_kernel");
            let base = if il { 32 } else { 24 };
            let inputs = u32::from_le_bytes(raw[base..base + 4].try_into().unwrap());
            let outputs = u32::from_le_bytes(raw[base + 4..base + 8].try_into().unwrap());
            let ptr = |at: usize| u64::from_le_bytes(raw[at..at + 8].try_into().unwrap());
            let selection = Selection::new(
                PromptNativeMmvq {
                    kind: call["kind"].as_u64().unwrap() as u32,
                    columns: rows,
                    outputs,
                    warp_rows: call["warp_rows"].as_u64().unwrap() as u32,
                },
                inputs,
            )
            .unwrap();
            assert!(
                name.contains(selection.symbol.as_str()),
                "{name} {}",
                selection.symbol
            );
            // IQ4_XS reads position-major; K-quants read block-major. Reconstruct the
            // original view's base from that pointer; plain input is unused
            // by the IL kernel after the interleave has completed.
            let interleave = if il && rows > 1 {
                {
                    let shape = Interleave::new(0, 0, inputs, rows).unwrap();
                    let base = ptr(8)
                        - if call["kind"] == 23 {
                            shape.position_major
                        } else {
                            0
                        };
                    Some(Interleave::new(0, base, inputs, rows).unwrap())
                }
            } else {
                None
            };
            let dot = Dot {
                weights: ptr(0),
                input: if il && rows > 1 { 0 } else { ptr(8) },
                output: ptr(if il { 24 } else { 16 }),
                inputs,
                outputs,
            };
            (
                selection
                    .parameters(dot, interleave.as_ref())
                    .unwrap()
                    .bytes()
                    .to_vec(),
                selection.grid,
                selection.block,
            )
        };
        assert_eq!(raw, parameters, "{name}");
        assert_eq!(call["grid"], serde_json::json!(grid), "{name}");
        assert_eq!(call["block"], serde_json::json!(block), "{name}");
    }
}

#[path = "../../../tests/support/gpu_program.rs"]
mod support;
#[test]
fn quantize_and_interleave_admit_actual_mappings_and_refuse_aliases() {
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(|| {
            let data = crate::flash::runtime::tests::physical_parts().unwrap();
            let model = Model::parse(&data).unwrap();
            let mut owner = support::Owner::new();
            let input = owner.map(0xb900000000, 1 << 20);
            let quantized = owner.map(0xb910000000, 1 << 20);
            let interleaved = owner.map(0xb920000000, 1 << 20);
            let view = |m, bytes| MappedRange::new(m, 0, bytes).unwrap();
            let operands = [&input, &quantized, &interleaved];
            for rows in 1..=8 {
                let mut calls = Vec::new();
                let mut sink = |c: Call<'_>| {
                    calls.push((c.index, c.parameters.to_vec(), c.grid, c.block));
                    Ok(())
                };
                let q = QuantizeInput {
                    inputs: 2560,
                    rows,
                    input: view(&input, 1 << 20),
                    output: view(&quantized, 1 << 20),
                };
                model
                    .native_quantize_calls(&q, 17, &[], &operands, &mut sink)
                    .unwrap();
                let i = InterleaveInput {
                    inputs: 2560,
                    rows,
                    input: view(&quantized, 1 << 20),
                    output: view(&interleaved, 1 << 20),
                };
                if rows > 1 {
                    model
                        .native_interleave_calls(&i, 18, &[], &operands, &mut sink)
                        .unwrap();
                }
                assert_eq!(calls[0].0, 17);
                assert_eq!(calls[0].2, [rows * 10, 1, 1]);
                if rows > 1 {
                    assert_eq!(calls[1].0, 18);
                }
                let mut submitted = false;
                let mut reject = |_: Call<'_>| {
                    submitted = true;
                    Ok(())
                };
                let bad = QuantizeInput {
                    output: view(&input, 1 << 20),
                    ..q
                };
                assert!(model
                    .native_quantize_calls(&bad, 17, &[], &operands, &mut reject)
                    .is_err());
                let short = QuantizeInput {
                    output: view(&quantized, 4),
                    ..q
                };
                assert!(model
                    .native_quantize_calls(&short, 17, &[], &operands, &mut reject)
                    .is_err());
                if rows > 1 {
                    let bad = InterleaveInput {
                        output: view(&quantized, 1 << 20),
                        ..i
                    };
                    assert!(model
                        .native_interleave_calls(&bad, 18, &[], &operands, &mut reject)
                        .is_err());
                }
                assert!(!submitted);
            }
        })
        .unwrap()
        .join()
        .unwrap();
}

#[path = "../../../tests/support/flash_catalogue.rs"]
mod catalogue;
#[test]
fn shared_down_binds_original_iq4_nl_and_q8_0_at_compiled_depth() {
    let prompt = crate::flash::Prompt::parse(catalogue::load()).unwrap();
    // Observation calls name the retained capture's VAs. Read those views
    // through the existing fixture/typed reader, rather than interpreting
    // the native catalogue's relative offsets as recorded addresses.
    let targets: std::vec::Vec<_> = [0, 47]
        .into_iter()
        .map(|layer| {
            let w = prompt.weights().tensor(layer, 31).unwrap();
            (w.native, w.kind)
        })
        .collect();
    let output=std::process::Command::new("python3").current_dir("/workspaces/repository").arg("-c").arg(r#"
import json,sys
from pathlib import Path
from kernels.capture.offload.prefill_state import OriginalPrograms
targets=dict(json.loads(sys.argv[1]))
r=Path('/workspaces/modelos/jobs/item9-flash-agent-8k-20261123')
c=json.loads(Path('kernels/capture/image/rebuild.json').read_text())['graphs']['/local-nvme/model-disks/flash-parts.json']['offload_data']
a=OriginalPrograms(c['prefill_executable'],r/'capture-linked',r/'family/programs',r/'family/controls',kernel_modules=c['prefill_kernel_modules'])
out=[]
for rows in (1,2,4,5,6):
 p=next(p for p in a.programs['programs'] if p['name'].startswith(f'window-{rows}-'))
 seen=set()
 for call in a.invocations(p['name'],tolerate_missing=True):
  if 'native_mmvq_cu' not in call['name'] or not call['values'] or call['values'][0] not in targets:continue
  kind=targets[call['values'][0]]
  if kind in seen:continue
  pub=next(pub for pub in p['publications'] if pub['seq']==call['publication'])
  size=max(off+n for _,off,n in call['layout']);raw=a.parameter_bytes(pub,call['constant0']+0x380,size)
  if raw is None:continue
  seen.add(kind);out.append(dict(rows=rows,kind=kind,name=call['name'],parameters=list(raw),grid=call['grid'],block=call['block']))
  if len(seen)==2:break
print(json.dumps(out))
"#).arg(serde_json::to_string(&targets).unwrap()).output().unwrap();
    assert!(
        output.status.success(),
        "{}",
        std::string::String::from_utf8_lossy(&output.stderr)
    );
    let source: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(source.as_array().unwrap().len(), 10);
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(move || {
            let data = crate::flash::runtime::tests::physical_parts().unwrap();
            let mut model = crate::flash::Model::parse(&data).unwrap();
            model.prompt = crate::flash::Prompt::parse(catalogue::load()).unwrap();
            let mut owner = support::Owner::new();
            for (layer, kind) in [(0, 20), (47, 8)] {
                let weight = model.prompt().weights().tensor(layer, 31).unwrap();
                assert_eq!((weight.kind, weight.ne0, weight.ne1), (kind, 640, 2560));
                let base = weight.native & !4095;
                let block = (0..model.prompt().weights().blocks())
                    .map(|i| model.prompt().weights().block(i).unwrap())
                    .find(|b| b.kind == kind)
                    .unwrap();
                let weight_bytes = u64::from(weight.ne0 / block.elements)
                    * u64::from(weight.ne1)
                    * u64::from(block.bytes);
                let weight_map = owner.map(
                    base,
                    (weight.native + weight_bytes).next_multiple_of(4096) - base,
                );
                let input = owner.map(0xb800000000, 8 * 20 * 36);
                let out = owner.map(0xa000000000, 8 * 2560 * 4);
                let maps = [&weight_map, &input, &out];
                for rows in 1..=8 {
                    fn range(m: &Mapping, bytes: u64) -> MappedRange<'_> {
                        MappedRange::new(m, 0, bytes).unwrap()
                    }
                    let mut calls = Vec::new();
                    model
                        .native_mmvq_calls(
                            &Projection {
                                weight: WeightId::Layer { layer, role: 31 },
                                rows,
                                input: range(&input, q8_bytes(640, rows).unwrap()),
                                interleaved: None,
                                output: range(&out, u64::from(rows) * 2560 * 4),
                            },
                            &[],
                            &maps,
                            &mut |c| {
                                let declared = model.prompt().kernel(c.index).unwrap().unwrap();
                                let module = model.prompt().module(declared.module).unwrap();
                                let cubin = modelos_core::gpu::cubin::Cubin::parse(module).unwrap();
                                assert_eq!(
                                    cubin.kernel(declared.name).unwrap().parameter_bytes as usize,
                                    c.parameters.len()
                                );
                                calls.push((
                                    std::string::String::from(declared.name),
                                    c.parameters.to_vec(),
                                    c.grid,
                                    c.block,
                                ));
                                Ok(())
                            },
                        )
                        .unwrap();
                    assert_eq!(calls.len(), 1);
                    if let Some(original) = source
                        .as_array()
                        .unwrap()
                        .iter()
                        .find(|c| c["kind"] == kind && c["rows"] == rows)
                    {
                        assert_eq!(calls[0].0, original["name"].as_str().unwrap());
                        let mut raw: Vec<u8> = original["parameters"]
                            .as_array()
                            .unwrap()
                            .iter()
                            .map(|v| v.as_u64().unwrap() as u8)
                            .collect();
                        for at in [0, 8, 16] {
                            raw[at..at + 8].copy_from_slice(&calls[0].1[at..at + 8]);
                        }
                        assert_eq!(raw, calls[0].1);
                        assert_eq!(original["grid"], serde_json::json!(calls[0].2));
                        assert_eq!(original["block"], serde_json::json!(calls[0].3));
                    }
                }
                owner.retire(out);
                owner.retire(input);
                owner.retire(weight_map);
            }
        })
        .unwrap()
        .join()
        .unwrap();
}
