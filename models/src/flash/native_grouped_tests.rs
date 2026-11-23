// SPDX-License-Identifier: MIT
//! Original grouped Expert layout/ELF conformance; this is host argument data,
//! not a receipt that pointer tables or Expert blobs have been transferred.
extern crate std;
use super::*;
use std::vec::Vec;
#[path = "../../../tests/support/flash_catalogue.rs"]
mod catalogue;
#[path = "../../../tests/support/gpu_program.rs"]
mod support;

fn source() -> &'static serde_json::Value {
    static SOURCE: std::sync::OnceLock<serde_json::Value> = std::sync::OnceLock::new();
    SOURCE.get_or_init(|| {
        let output=std::process::Command::new("python3").current_dir("/workspaces/repository").arg("-c").arg(r#"
import json,re,struct
from pathlib import Path
from kernels.capture.offload.prefill_state import OriginalPrograms
from models.flash.programs import NATIVE_MOE_KERNELS
r=Path('/workspaces/modelos/jobs/item9-flash-agent-8k-20261123')
c=json.loads(Path('kernels/capture/image/rebuild.json').read_text())['graphs']['/local-nvme/model-disks/flash-parts.json']['offload_data']
a=OriginalPrograms(c['prefill_executable'],r/'capture-linked',r/'family/programs',r/'family/controls',kernel_modules=c['prefill_kernel_modules'])
names=sorted({v[0] for candidates in a.found.values() for v in candidates})
registered=[]
for role,space,ident,targs,origin in NATIVE_MOE_KERNELS:
 if not role.startswith('native_grouped'):continue
 pattern=re.compile('^_ZN'+re.escape(space)+'.*?'+re.escape(f'{len(ident)}{ident}{targs}')+'E')
 matches=[n for n in names if pattern.search(n) and origin in n]
 assert len(matches)==1,(role,matches)
 registered+=matches
out=[]
for rows in (1,2,4,5,6):
 p=next(p for p in a.programs['programs'] if p['name'].startswith(f'window-{rows}-'))
 seen=set()
 for call in a.invocations(p['name'],tolerate_missing=True):
  phase=next((phase for key,phase in (('native_gu_swiglu_kernel','gu'),('native_down_multi_kernel','down')) if key in call['name']),None)
  if phase is None:continue
  pub=next(pub for pub in p['publications'] if pub['seq']==call['publication'])
  size=max(off+n for _,off,n in call['layout']);raw=a.parameter_bytes(pub,call['constant0']+0x380,size)
  if raw is None:continue
  gu,down=struct.unpack_from('<II',raw,40)
  key=(phase,gu,down,call['grid'][1])
  if key in seen:continue
  seen.add(key)
  out.append(dict(rows=rows,phase=phase,name=call['name'],parameters=list(raw),layout=call['layout'],grid=call['grid'],block=call['block']))
print(json.dumps(dict(calls=out,registered=registered)))
"#).output().unwrap();
        assert!(output.status.success(),"{}",std::string::String::from_utf8_lossy(&output.stderr));
        serde_json::from_slice(&output.stdout).unwrap()
    })
}
#[test]
fn original_grouped_argument_data_retains_layout_and_both_entry_maps() {
    assert_eq!(core::mem::size_of::<ExpertLayout>(), 88);
    assert_eq!(core::mem::size_of::<Grouped>(), 136);
    assert_eq!(core::mem::offset_of!(Grouped, layout), 40);
    assert_eq!(core::mem::offset_of!(Grouped, output), 128);
    let data = crate::flash::runtime::tests::physical_parts().unwrap();
    let model = crate::flash::Model::parse(&data).unwrap();
    let layouts: Vec<_> = (0..model.experts().layers())
        .map(|l| ExpertLayout::from_format(&model.experts().format(l).unwrap()).unwrap())
        .collect();
    let source = source();
    let registered = source["registered"].as_array().unwrap();
    assert_eq!(registered.len(), 11);
    for kind in [18, 21, 22] {
        for staged in [false, true] {
            let key = grouped_gu_key(kind, staged).unwrap();
            assert_eq!(
                registered
                    .iter()
                    .filter(|v| v.as_str().unwrap().ends_with(key))
                    .count(),
                1
            );
        }
    }
    assert_eq!(
        registered
            .iter()
            .filter(|v| v
                .as_str()
                .unwrap()
                .ends_with(grouped_gu_key(23, false).unwrap()))
            .count(),
        1
    );
    for kind in [20, 42] {
        for sub16 in [false, true] {
            let key = grouped_down_key(kind, sub16).unwrap();
            assert_eq!(
                registered
                    .iter()
                    .filter(|v| v.as_str().unwrap().ends_with(key))
                    .count(),
                1
            );
        }
    }
    let calls = source["calls"].as_array().unwrap();
    assert!(!calls.is_empty());
    for call in calls {
        let raw: Vec<u8> = call["parameters"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u8)
            .collect();
        let args = crate::flash::record::<Grouped>(&raw, 0).unwrap();
        let layout = layouts
            .iter()
            .find(|l| (l.gu_type, l.down_type) == (args.layout.gu_type, args.layout.down_type))
            .unwrap();
        assert_eq!(*layout, args.layout);
        let encoded = args.parameters();
        assert_eq!(encoded.bytes().len(), raw.len());
        // C++ alignment padding before d_signs is not an argument value.
        assert_eq!(&encoded.bytes()[..116], &raw[..116]);
        assert_eq!(&encoded.bytes()[120..], &raw[120..]);
        let name = call["name"].as_str().unwrap();
        let flag = name.contains("ELb1EEE");
        let key = if call["phase"] == "gu" {
            grouped_gu_key(args.layout.gu_type, flag).unwrap()
        } else {
            grouped_down_key(args.layout.down_type, flag).unwrap()
        };
        assert!(name.ends_with(key), "{name} != {key}");
        assert_eq!(
            call["block"],
            serde_json::json!([if call["phase"] == "gu" { 512 } else { 256 }, 1, 1])
        );
        for field in call["layout"].as_array().unwrap() {
            let at = field[1].as_u64().unwrap() as usize;
            let bytes = field[2].as_u64().unwrap() as usize;
            assert_eq!(
                (at, bytes),
                match field[0].as_u64().unwrap() {
                    0 => (0, 8),
                    1 => (8, 8),
                    2 => (16, 8),
                    3 => (24, 8),
                    4 => (32, 8),
                    5 => (40, 88),
                    6 => (128, 8),
                    _ => unreachable!(),
                }
            );
        }
    }
}

#[test]
fn mapped_grouped_calls_retain_blobs_tables_and_original_two_launch_dataflow() {
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(|| {
            let data = crate::flash::runtime::tests::physical_parts().unwrap();
            let mut model = crate::flash::Model::parse(&data).unwrap();
            model.prompt = crate::flash::Prompt::parse(catalogue::load()).unwrap();
            let mut owner = support::Owner::new();
            let tables_map = owner.map(0xc800000000, 5 * 4096);
            let range =
                |page: u64, bytes| MappedRange::new(&tables_map, page * 4096, bytes).unwrap();
            let tables = GroupTables {
                pointers: range(0, 640),
                starts: range(1, 324),
                counts: range(2, 4),
                tokens: range(3, 320),
                destinations: range(4, 320),
            };
            let mixed_map = owner.map(0xc810000000, 8 * 80 * 36);
            let hidden_map = owner.map(0xc820000000, 80 * 20 * 36);
            let output_map = owner.map(0xc830000000, 80 * 2560 * 4);
            let private_map = owner.map(0xc840000000, 4096);
            fn full(m: &Mapping) -> MappedRange<'_> {
                MappedRange::new(m, 0, m.bytes()).unwrap()
            }
            let mut formats = std::collections::BTreeSet::new();
            for layer in 0..model.experts().layers() {
                let f = model.experts().format(layer).unwrap();
                let blob_map = owner.map(0xc900000000 + u64::from(layer) * (16 << 20), f.bytes);
                // CPU fixture only: the owner contract is represented, not a GPU
                // publication or receipt that mock memory contains an Expert.
                let blobs = [unsafe {
                    crate::flash::expert::ExpertBlob::after_transfer(
                        &model,
                        layer,
                        0,
                        full(&blob_map),
                    )
                    .unwrap()
                }];
                let maps = [
                    &tables_map,
                    &mixed_map,
                    &hidden_map,
                    &output_map,
                    &private_map,
                    &blob_map,
                ];
                for rows in 1..=8 {
                    let groups = unsafe {
                        PublishedGroups::after_publication(
                            &model,
                            layer,
                            rows,
                            rows * 10,
                            &blobs,
                            tables,
                        )
                        .unwrap()
                    };
                    let mut work = GroupWork {
                        mixed: full(&mixed_map),
                        hidden: full(&hidden_map),
                        output: full(&output_map),
                        grid_y: 4,
                        staged: f.gu_type == 22,
                        sub16: true,
                    };
                    let mut calls = Vec::new();
                    let mut sink = |c: crate::flash::program::Call<'_>| {
                        calls.push((c.parameters.to_vec(), c.grid, c.block));
                        Ok(())
                    };
                    model
                        .native_grouped_calls(
                            &groups,
                            &work,
                            &[full(&private_map)],
                            &maps,
                            &mut sink,
                        )
                        .unwrap();
                    assert_eq!(calls.len(), 2);
                    let gu = crate::flash::record::<Grouped>(&calls[0].0, 0).unwrap();
                    let down = crate::flash::record::<Grouped>(&calls[1].0, 0).unwrap();
                    assert_eq!(gu.input, work.mixed.address());
                    assert_eq!(gu.output, work.hidden.address());
                    assert_eq!(down.input, gu.output);
                    assert_eq!(down.output, work.output.address());
                    assert_eq!(gu.entries, tables.tokens.address());
                    assert_eq!(down.entries, tables.destinations.address());
                    assert_eq!(gu.pointers, down.pointers);
                    assert_eq!(gu.starts, down.starts);
                    assert_eq!(gu.counts, down.counts);
                    assert_eq!(gu.layout, ExpertLayout::from_format(&f).unwrap());
                    assert_eq!(gu.layout, down.layout);
                    assert_eq!(calls[0].1, [20, 4, 1]);
                    assert_eq!(calls[0].2, [512, 1, 1]);
                    assert_eq!(calls[1].1, [if f.down_type == 20 { 80 } else { 160 }, 4, 1]);
                    assert_eq!(calls[1].2, [256, 1, 1]);
                    for call in source()["calls"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .filter(|c| c["rows"] == rows && c["grid"][1] == 4)
                    {
                        let raw: Vec<u8> = call["parameters"]
                            .as_array()
                            .unwrap()
                            .iter()
                            .map(|v| v.as_u64().unwrap() as u8)
                            .collect();
                        let original = crate::flash::record::<Grouped>(&raw, 0).unwrap();
                        if (original.layout.gu_type, original.layout.down_type)
                            != (f.gu_type, f.down_type)
                        {
                            continue;
                        }
                        let index = if call["phase"] == "gu" { 0 } else { 1 };
                        assert_eq!(call["grid"], serde_json::json!(calls[index].1));
                        assert_eq!(call["block"], serde_json::json!(calls[index].2));
                        assert_eq!(original.layout, gu.layout);
                        formats.insert((f.gu_type, f.down_type));
                    }
                    let mut noop = |_: crate::flash::program::Call<'_>| -> Result<()> {
                        panic!("invalid group emitted a launch")
                    };
                    assert!(model
                        .native_grouped_calls(
                            &groups,
                            &work,
                            &[full(&private_map)],
                            &maps[..5],
                            &mut noop
                        )
                        .is_err());
                    assert!(model
                        .native_grouped_calls(&groups, &work, &[work.hidden], &maps, &mut noop)
                        .is_err());
                    work.hidden = work.output;
                    assert!(model
                        .native_grouped_calls(&groups, &work, &[], &maps, &mut noop)
                        .is_err());
                    work.hidden = full(&hidden_map);
                    work.grid_y = rows * 10 + 1;
                    assert!(model
                        .native_grouped_calls(&groups, &work, &[], &maps, &mut noop)
                        .is_err());
                }
            }
            assert_eq!(formats.len(), 7);
        })
        .unwrap()
        .join()
        .unwrap();
}
