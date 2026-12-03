// SPDX-License-Identifier: MIT
//! Retained original ELF/argument evidence, and actual mapping admission.
extern crate std;
use super::*;
use std::vec::Vec;

fn binding(row: &serde_json::Value) -> PromptNativeMmvq {
    let v: Vec<u32> = serde_json::from_value(row.clone()).unwrap();
    PromptNativeMmvq { kind: v[0], inputs: v[1], columns: v[2], outputs: v[3],
        kernel: v[4], layout: v[5], grid: v[6..9].try_into().unwrap(), block: v[9..12].try_into().unwrap() }
}

#[test]
fn native_projection_arguments_and_all_registered_variants_bind_original_entries() {
    let source = crate::flash::runtime::tests::original_capture(r#"
import json,re,struct
from models.flash.programs import NATIVE_MMVQ_KERNELS,STABLE_KERNELS,functions
from models.flash.prompt import encode,HEADER,NATIVE_HEADER,NATIVE_MMVQ
entries=[(0,r[0]) for r in STABLE_KERNELS]
def selected(k,n,c,o,r):
 data=encode([b'original-a',b'original-b'],entries,[(0,)*10],[(0,0)],nv_module=0,nv_asm=1,chunk=8,parallel=False,weights=b'',native_mmvq=dict(device_class=1201,rows=[(k,n,c,o,r)]))
 return NATIVE_MMVQ.unpack_from(data,NATIVE_HEADER.unpack_from(data,HEADER.size)[1])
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
  base=32 if 'native_mmvq_il_kernel' in name else 24
  selection=selected(kind,struct.unpack_from('<I',raw,base)[0],rows,struct.unpack_from('<I',raw,base+4)[0],int(warp[1]) if warp else 0) if 'mmvq_kernel' in name or 'mmvq_multi_kernel' in name or 'mmvq_il_kernel' in name else None
  out.append(dict(rows=rows,kind=kind,selection=selection,name=name,parameters=list(raw),grid=c['grid'],block=c['block']))
variants=[selected(k,n,c,10240,r) for n in [512,2560] for k in [12,13,14,23] for c in range(1,9) for r in [0,1,2,4]]
print(json.dumps(dict(calls=out,names=names,entries=len(NATIVE_MMVQ_KERNELS),variants=variants)))
"#);
    assert_eq!(source["entries"], 136);
    let names: Vec<_> = source["names"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap())
        .collect();
    for row in source["variants"].as_array().unwrap() {
        let s = binding(row);
        assert_eq!(names.iter().filter(|n| n.ends_with(crate::flash::runtime::tests::kernel_name(s.kernel))).count(), 1);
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
        let (parameters, grid, block) = if name.contains(crate::flash::runtime::tests::kernel_name(QUANTIZE_KEY)) {
            let q = unsafe { modelos_core::image::record::<Quantize>(&padded, 0) }.unwrap();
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
        } else if name.contains(crate::flash::runtime::tests::kernel_name(INTERLEAVE_KEY)) {
            let i = unsafe { modelos_core::image::record::<Interleave>(&padded, 0) }.unwrap();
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
            let selection = binding(&call["selection"]);
            assert!(
                name.ends_with(crate::flash::runtime::tests::kernel_name(selection.kernel)),
                "{name} {}",
                selection.kernel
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
