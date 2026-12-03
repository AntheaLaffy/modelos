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
import json,re,sys
from pathlib import Path
from models.flash.prompt import HEADER,MODULE,ENTRY,MMQ,QUANTIZE,NATIVE_HEADER,NATIVE_MMVQ,encode
from models.flash.programs import NATIVE_COMMIT_KERNELS,NATIVE_MMVQ_KERNELS,NATIVE_QSA_KERNELS,NATIVE_MOE_KERNELS,NATIVE_HEAD_KERNELS,NATIVE_POST_KERNELS,NATIVE_EXPERT_INPUT_KERNELS,NATIVE_MTP_EXPERT_KERNELS,NATIVE_PLE_KERNELS,NATIVE_MTP_HEAD_KERNELS,functions,modules as source_modules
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
 weights,_=source_weights()
else:
 recipe=json.loads(Path('kernels/capture/image/rebuild.json').read_text())['graphs']['/local-nvme/model-disks/flash-live8/flash-parts.json']['offload_data']
 manifest=json.loads(Path(recipe['manifest']).read_text())
 profile=json.loads(Path(recipe['prefill_state']).read_text())
 _,state=prepare_state(recipe['prefill_state'])
 weights,_=prepare_weights(manifest['source_pack'],Path(manifest['source_catalog']).with_name('catalog.json'),manifest,
  execution=state['execution'],arguments=source_arguments(manifest['source_run']),draft_profile=profile.get('draft_qsa'))
modules=[raw[a:a+n] for a,n in (MODULE.unpack_from(raw,h[8]+i*MODULE.size) for i in range(h[4]))]
entries=[]
for i in range(h[5]):
 m,n=ENTRY.unpack_from(raw,h[9]+i*ENTRY.size)
 entries.append((m,None if m==0xffffffff else raw[n:raw.index(b'\0',n)].decode('ascii')))
name='_ZN6sglang11speculative16VerifyTreeGreedyIliEEvPT_S3_S3_PT0_S5_S5_S5_S5_jjj'
if not any(n==name for _,n in entries):
 modules.append((paths['build']/'speculation/greedy.cubin').read_bytes());entries.append((len(modules)-1,name))
names={n for _,n in entries}
found=None
for _,space,ident,targs,source in NATIVE_COMMIT_KERNELS+NATIVE_MMVQ_KERNELS+NATIVE_QSA_KERNELS+NATIVE_MOE_KERNELS+NATIVE_HEAD_KERNELS+NATIVE_POST_KERNELS+NATIVE_EXPERT_INPUT_KERNELS+NATIVE_MTP_EXPERT_KERNELS+NATIVE_PLE_KERNELS+NATIVE_MTP_HEAD_KERNELS:
 pattern=re.compile('^_ZN'+re.escape(space)+'.*?'+re.escape(f'{len(ident)}{ident}{targs}')+'E')
 if any(n and pattern.search(n) and source in n for n in names):continue
 if found is None:found=[functions(m) for m in modules]
 matches=[(m,n) for m,fs in enumerate(found) for n in fs if pattern.search(n) and source in n]
 if not matches:
  import json
  recipe=json.loads(Path('kernels/capture/image/rebuild.json').read_text())['graphs']['/local-nvme/model-disks/flash-live8/flash-parts.json']['offload_data']
  originals=source_modules(recipe['prefill_executable'])
  for original in originals:
   names_in_module=functions(original)
   hits=[n for n in names_in_module if pattern.search(n) and source in n]
   if hits:
    assert len(hits)==1
    modules.append(original);found.append(names_in_module);matches=[(len(modules)-1,hits[0])];break
 assert len(matches)==1,(ident,targs,matches)
 entries.append(matches[0]);names.add(matches[0][1])
if len(entries)==h[5] and weights==raw[h[18]:h[18]+h[19]]:sys.stdout.buffer.write(raw)
else:
 mmq=[MMQ.unpack_from(raw,h[10]+i*MMQ.size) for i in range(h[6])]
 quantize=[QUANTIZE.unpack_from(raw,h[11]+i*QUANTIZE.size) for i in range(h[7])]
 count,at,device,_=NATIVE_HEADER.unpack_from(raw,HEADER.size)
 native=dict(device_class=device,rows=[NATIVE_MMVQ.unpack_from(raw,at+i*NATIVE_MMVQ.size) for i in range(count)])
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
    let prompt_record = u32::from_le_bytes(directory[92..96].try_into().unwrap()) as usize;
    let catalogue = load();
    directory[prompt_record..prompt_record+8].copy_from_slice(&(origin as u64).to_le_bytes());
    directory[prompt_record+8..prompt_record+16].copy_from_slice(&(catalogue.len() as u64).to_le_bytes());
    data.truncate(origin); data.extend_from_slice(catalogue);
    let origin = data.len().next_multiple_of(8); data.resize(origin, 0);
    directory[16..24].copy_from_slice(&(origin as u64).to_le_bytes());
    data.extend_from_slice(&directory);
    let total = (data.len()+32).next_multiple_of(512); data.resize(total-32, 0);
    data.extend_from_slice(b"MOSFLEND"); data.extend_from_slice(&(origin as u64).to_le_bytes());
    data.extend_from_slice(&(directory_bytes as u64).to_le_bytes());
    data.extend_from_slice(&1u32.to_le_bytes()); data.extend_from_slice(&0u32.to_le_bytes());
    origin
}
