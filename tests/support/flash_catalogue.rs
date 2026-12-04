// SPDX-License-Identifier: MIT
extern crate std;
use std::vec::Vec;

/// Exercise the production encoder and retained original modules in memory.
/// This fixture can add newly declared entries while the canonical producer
/// queues behind a running guest; it writes no second catalogue/build file.
pub fn load() -> &'static [u8] {
    static CATALOGUE: std::sync::OnceLock<Vec<u8>> = std::sync::OnceLock::new();
    CATALOGUE.get_or_init(|| build(false))
}
/// Original source weights/native rotary, without captured placement metadata.
pub fn relative() -> &'static [u8] {
    static CATALOGUE: std::sync::OnceLock<Vec<u8>> = std::sync::OnceLock::new();
    CATALOGUE.get_or_init(|| build(true))
}
fn build(relative: bool) -> Vec<u8> {
    let output=std::process::Command::new("python3").current_dir(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap()).arg("-c").arg(r#"
import json,re,struct,sys
from pathlib import Path
from models.flash.prompt import HEADER,MODULE,ENTRY,MMQ,QUANTIZE,NATIVE_HEADER,NATIVE_MMVQ,encode
from models.flash.programs import STABLE_KERNELS,functions,modules as source_modules
from tools.paths import paths,build_locks
from kernels.capture.image.metadata import source_arguments
from models.flash.state import prepare as prepare_state
from models.flash.weights import prepare as prepare_weights
with build_locks(paths['build']):
 raw=Path('/workspaces/core/mtp-build/capture/flash-8k/flash-prompt-modules.bin').read_bytes()
h=HEADER.unpack_from(raw)
# Use the production metadata reader when a newly exposed optional tensor
# suffix is not yet in the canonical cold catalogue. No weight bytes move.
if sys.argv[1]=='1':
 from tests.support.flash_image import source_weights
 weights,bound=source_weights()
else:
 recipe=json.loads(Path('kernels/capture/image/rebuild.json').read_text())['graphs']['/local-nvme/model-disks/flash-live8/flash-parts.json']['offload_data']
 manifest=json.loads(Path(recipe['manifest']).read_text())
 profile=json.loads(Path(recipe['prefill_state']).read_text())
 _,state=prepare_state(recipe['prefill_state'])
 weights,bound=prepare_weights(manifest['source_pack'],Path(manifest['source_catalog']).with_name('catalog.json'),manifest,
  execution=state['execution'],arguments=source_arguments(manifest['source_run']),draft_profile=profile.get('draft_qsa'))
modules=[raw[a:a+n] for a,n in (MODULE.unpack_from(raw,h[8]+i*MODULE.size) for i in range(h[4]))]
entries=[]
for i in range(h[5]):
 m,n=struct.unpack_from('<II',raw,h[9]+i*((h[10]-h[9])//h[5]))
 entries.append((m,None if m==0xffffffff else raw[n:raw.index(b'\0',n)].decode('ascii')))
name='_ZN6sglang11speculative16VerifyTreeGreedyIliEEvPT_S3_S3_PT0_S5_S5_S5_S5_jjj'
if not any(n==name for _,n in entries):
 modules.append((paths['build']/'speculation/greedy.cubin').read_bytes());entries.append((len(modules)-1,name))
old_entries=entries
entries=[]
found=[functions(m) for m in modules]
for _,space,ident,targs,*source in STABLE_KERNELS:
 pattern=re.compile(('^_ZN'+re.escape(space)+'.*?'+re.escape(f'{len(ident)}{ident}{targs}')+'E') if space else '^'+re.escape(ident)+'$')
 matches=[(m,n) for m,fs in enumerate(found) for n in fs if pattern.search(n) and (not source or source[0] in n)]
 if not matches:
  recipe=json.loads(Path('kernels/capture/image/rebuild.json').read_text())['graphs']['/local-nvme/model-disks/flash-live8/flash-parts.json']['offload_data']
  for original in source_modules(recipe['prefill_executable']):
   fs=functions(original)
   hits=[n for n in fs if pattern.search(n) and (not source or source[0] in n)]
   if hits:
    modules.append(original);found.append(fs);matches=[(len(modules)-1,hits[0])];break
 assert len({n for _,n in matches})<=1,(ident,targs,matches)
 entries.append(matches[0] if matches else (0xffffffff,None))
entries.extend(e for e in old_entries if e not in entries)
remap={i:entries.index(e) for i,e in enumerate(old_entries)}
mmq=[(*r[:8],remap[r[8]],remap[r[9]]) for i in range(h[6]) for r in [MMQ.unpack_from(raw,h[10]+i*MMQ.size)]]
quantize=[tuple(remap[k] if k<h[5] else len(entries) for k in QUANTIZE.unpack_from(raw,h[11]+i*QUANTIZE.size)) for i in range(h[7])]
count,at,device,_=NATIVE_HEADER.unpack_from(raw,HEADER.size)
original={r[:3]:r[3] for i in range(count) for r in [struct.unpack_from('<4I',raw,at+i*16)]}
native=dict(device_class=device,rows=[(k,n,c,o,original[k,c,o]) for k,n,c,o in bound['native_mmvq_shapes']])
sys.stdout.buffer.write(encode(modules,entries,mmq,quantize,nv_module=h[14],nv_asm=h[15],chunk=h[16],parallel=h[17],
    weights=weights,native_mmvq=native))
"#).arg(if relative {"1"} else {"0"}).output().unwrap();
    assert!(
        output.status.success(),
        "{}",
        std::string::String::from_utf8_lossy(&output.stderr)
    );
    output.stdout
}

/// Resolve a public fixture alias while the original recording stays in place.
pub fn source_path(alias: &str) -> std::path::PathBuf {
    let path = std::path::PathBuf::from(alias);
    if path.exists() {
        return path;
    }
    if let Ok(mapping) =
        std::fs::read_to_string("/workspaces/.agent-state/operator/identifier-map.tsv")
    {
        for row in mapping.lines() {
            if let Some((original, public)) = row.split_once('\t') {
                if public == alias && std::path::Path::new(original).exists() {
                    return original.into();
                }
            }
        }
    }
    path
}

/// Attach the current production catalogue to an in-memory archived directory.
/// Captured state, QMDs and ports remain the same; no Image file is written.
pub fn attach(data: &mut Vec<u8>) -> usize {
    let origin = u64::from_le_bytes(data[data.len()-24..data.len()-16].try_into().unwrap()) as usize;
    let directory_bytes = u64::from_le_bytes(data[data.len()-16..data.len()-8].try_into().unwrap()) as usize;
    let mut directory = data[origin..origin+directory_bytes].to_vec();
    let state_record = u32::from_le_bytes(directory[84..88].try_into().unwrap()) as u64;
    let [at, _]: [u64; 2] = unsafe { modelos_core::image::record(&directory, state_record).unwrap() };
    let at = at as usize;
    let bytes = u32::from_le_bytes(data[at+92..at+96].try_into().unwrap()) as usize;
    let mut state = data[at..at+bytes].to_vec();
    state.extend_from_slice(&[0; 16]); // Explicit captured Tensor storage and identity bank.
    let catalogue = load();
    data.truncate(origin);
    for (field, bytes) in [(92, catalogue), (84, state.as_slice())] {
        data.resize(data.len().next_multiple_of(8), 0);
        let record = u32::from_le_bytes(directory[field..field+4].try_into().unwrap()) as usize;
        directory[record..record+8].copy_from_slice(&(data.len() as u64).to_le_bytes());
        directory[record+8..record+16].copy_from_slice(&(bytes.len() as u64).to_le_bytes());
        data.extend_from_slice(bytes);
    }
    let origin = data.len().next_multiple_of(8); data.resize(origin, 0);
    directory[16..24].copy_from_slice(&(origin as u64).to_le_bytes());
    data.extend_from_slice(&directory);
    let total = (data.len()+32).next_multiple_of(512); data.resize(total-32, 0);
    data.extend_from_slice(b"MOSFLEND"); data.extend_from_slice(&(origin as u64).to_le_bytes());
    data.extend_from_slice(&(directory_bytes as u64).to_le_bytes());
    data.extend_from_slice(&1u32.to_le_bytes()); data.extend_from_slice(&0u32.to_le_bytes());
    origin
}
