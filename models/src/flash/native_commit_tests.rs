// SPDX-License-Identifier: MIT
//! Original Commit ELF/argument contracts, without model arithmetic or GPU work.
extern crate std;
use super::*;
use std::vec::Vec;
#[path = "../../../tests/support/flash_catalogue.rs"]
mod catalogue;

#[test]
fn indexed_copy_uses_the_original_stride_before_index_and_length_abi() {
    // Six active rows in an eight-row window: the accepted-column table has
    // ten cells per record, but Commit copies only eight cells from it.
    let parameters = CopyIndexed {
        output: 0x1000, input: 0x2000, stride: 10, index: 0x3000, elements: 8,
    }.parameters();
    let words: Vec<_> = parameters.bytes().chunks_exact(8)
        .map(|bytes| u64::from_le_bytes(bytes.try_into().unwrap())).collect();
    // Original verify_kernels.cu: dst, src, stride, int32_t *index, n.
    let mut table = Vec::new();
    for keep in 1..=8i32 {
        let keep = keep.min(6);
        table.extend([keep, keep - 1]);
        table.extend((0..8).map(|row| if row < keep { 159 + row } else { -1 }));
    }
    let count = 1usize;
    let start = count * words[2] as usize;
    let copied = &table[start..start + words[4] as usize];
    assert_eq!(copied, &[2, 1, 159, 160, -1, -1, -1, -1]);
    assert_eq!(words, [0x1000, 0x2000, 10, 0x3000, 8]);
}

fn source() -> &'static serde_json::Value {
    static SOURCE: std::sync::OnceLock<serde_json::Value> = std::sync::OnceLock::new();
    SOURCE.get_or_init(|| {
        let out = std::process::Command::new("python3").current_dir("/workspaces/repository").arg("-c").arg(r#"
import json,re
from pathlib import Path
from kernels.capture.offload.prefill_state import OriginalPrograms
from models.flash.programs import NATIVE_COMMIT_KERNELS
r=Path('/workspaces/modelos/jobs/item9-flash-agent-8k-20261123')
c=json.loads(Path('kernels/capture/image/rebuild.json').read_text())['graphs']['/local-nvme/model-disks/flash-parts.json']['offload_data']
a=OriginalPrograms(c['prefill_executable'],r/'capture-linked',r/'family/programs',r/'family/controls',kernel_modules=c['prefill_kernel_modules'])
names=sorted({v[0] for candidates in a.found.values() for v in candidates})
registered=[]
for role,space,ident,targs,origin in NATIVE_COMMIT_KERNELS:
 pattern=re.compile('^_ZN'+re.escape(space)+'.*?'+re.escape(f'{len(ident)}{ident}{targs}')+'E')
 hits=[n for n in names if origin in n and pattern.search(n)]
 assert len(hits)==1,(role,hits)
 registered.append(hits[0])
windows=[]
for width in (1,2,4,5,6):
 p=next(p for p in a.programs['programs'] if p['name'].startswith(f'window-{width}-'))
 calls=[]
 for call in a.invocations(p['name'],tolerate_missing=True,ordinals=set(range(max(0,p['qmds']-256),p['qmds']))):
  if call['name'] not in registered:continue
  pub=next(v for v in p['publications'] if v['seq']==call['publication'])
  size=max(off+n for _,off,n in call['layout'])
  raw=a.parameter_bytes(pub,call['constant0']+0x380,size)
  assert raw is not None
  calls.append(dict(name=call['name'],layout=call['layout'],parameters=list(raw),grid=call['grid'],block=call['block']))
 windows.append(dict(rows=width,calls=calls))
print(json.dumps(dict(registered=registered,windows=windows)))
"#).output().unwrap();
        assert!(out.status.success(), "{}", std::string::String::from_utf8_lossy(&out.stderr));
        serde_json::from_slice(&out.stdout).unwrap()
    })
}
#[test]
fn native_commit_arguments_match_original_layers_snapshots_and_keep_pointers() {
    assert_eq!(core::mem::size_of::<ConvLayers>(), CONV_BYTES);
    assert_eq!(core::mem::size_of::<StepLayers>(), STEP_BYTES);
    assert_eq!(core::mem::size_of::<IndexLayers>(), 768);
    assert_eq!(core::mem::size_of::<IndexAppendLayers>(), INDEX_BYTES);
    assert_eq!(core::mem::offset_of!(IndexAppendLayers, layers), 40);
    assert_eq!(core::mem::offset_of!(IndexAppendLayers, table), 848);
    assert_eq!(core::mem::size_of::<CopyIndexed>(), COPY_BYTES);
    let s = source();
    let names = s["registered"].as_array().unwrap();
    assert_eq!(names.len(), 5);
    let prompt = crate::flash::Prompt::parse(catalogue::load()).unwrap();
    for key in [
        CONV_KEY,
        STEP_KEY,
        index_key(false),
        index_key(true),
        COPY_KEY,
    ] {
        let name = names
            .iter()
            .find(|n| n.as_str().unwrap().ends_with(key))
            .unwrap()
            .as_str()
            .unwrap();
        assert!(prompt.kernel_role(key).is_ok(), "{name}");
    }
    for window in s["windows"].as_array().unwrap() {
        let calls = window["calls"].as_array().unwrap();
        if window["rows"] == 1 {
            assert!(calls.is_empty(), "the original solo window self-commits");
            continue;
        }
        assert_eq!(calls.len(), 4);
        let mut keep = None;
        for call in calls {
            let raw: Vec<u8> = call["parameters"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap() as u8)
                .collect();
            let name = call["name"].as_str().unwrap();
            let actual = if name.ends_with(CONV_KEY) {
                let p = crate::flash::record::<ConvLayers>(&raw, 0).unwrap();
                assert_eq!(p.channels, 10240);
                assert_eq!(call["grid"], serde_json::json!([40, 36, 1]));
                assert_eq!(call["block"], serde_json::json!([256, 1, 1]));
                keep = Some(p.keep);
                p.parameters().bytes().to_vec()
            } else if name.ends_with(STEP_KEY) {
                let p = crate::flash::record::<StepLayers>(&raw, 0).unwrap();
                assert_eq!((p.channels, p.key_heads, p.value_heads), (10240, 16, 48));
                assert_eq!(Some(p.keep), keep);
                assert_eq!(call["grid"], serde_json::json!([48, 4, 36]));
                assert_eq!(call["block"], serde_json::json!([32, 4, 1]));
                p.parameters().bytes().to_vec()
            } else if name.ends_with(index_key(true)) {
                let p = crate::flash::record::<IndexAppendLayers>(&raw, 0).unwrap();
                assert_eq!(Some(p.positions - 8), keep);
                assert_eq!((p.position_stride, p.steps, p.first), (1, 8, 0));
                for table in [
                    &p.layers.gamma,
                    &p.layers.tail_source,
                    &p.layers.tail,
                    &p.layers.dead,
                    &p.layers.pooled,
                    &p.layers.block_positions,
                ] {
                    assert!(table[..12].iter().all(|&v| v != 0));
                    assert!(table[12..].iter().all(|&v| v == 0));
                }
                assert_eq!(call["grid"], serde_json::json!([12, 1, 1]));
                assert_eq!(call["block"], serde_json::json!([256, 1, 1]));
                p.parameters().bytes().to_vec()
            } else {
                assert!(name.ends_with(COPY_KEY));
                let p = crate::flash::record::<CopyIndexed>(&raw, 0).unwrap();
                assert_eq!(Some(p.index - 4), keep);
                assert_eq!(p.elements, p.stride);
                assert_eq!(call["grid"], serde_json::json!([64, 1, 1]));
                assert_eq!(call["block"], serde_json::json!([256, 1, 1]));
                p.parameters().bytes().to_vec()
            };
            assert_eq!(actual.len(), raw.len());
            for param in call["layout"].as_array().unwrap() {
                let offset = param[1].as_u64().unwrap() as usize;
                let mut size = param[2].as_u64().unwrap() as usize;
                // RopeTab's last four bytes are C++ structure padding.
                if name.ends_with(index_key(true)) && offset == 848 {
                    size = 20;
                }
                assert_eq!(
                    &actual[offset..offset + size],
                    &raw[offset..offset + size],
                    "{name} parameter {param}"
                );
            }
        }
    }
}
