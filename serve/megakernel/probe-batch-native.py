"""Pinned fresh-boot L1 probe with the batch image, plan and result marker."""
import hashlib,json,os,subprocess
from pathlib import Path
repo=Path(__file__).resolve().parents[2];base=Path('/workspaces/megakernel/batch');launch=Path(os.environ.get('MEGAKERNEL_L1_BUILD',str(base/'paged-native')))
os.environ['L1_UEFI']='0'  # Match the stock recorder's witnessed BIOS boot.
source=subprocess.check_output(['git','-C',str(repo),'show','43f1df1:serve/gpu-l1/probe-modelos.py'],text=True)
source=source.replace("REPORT=Path('/workspaces/repository/docs/gpu-serve')","REPORT=Path('/workspaces/repository/docs/megakernel')")
source=source.replace("boot=LOG/'modelos-l1-probe.log'","boot=Path('/workspaces/megakernel/batch/native/probe.log')")
source=source.replace("archive=Path('/workspaces/traces/l1')","archive=Path('/workspaces/megakernel/traces')")
source=source.replace('/workspaces/models/qwen3-0.6b/qwen3-bf16.bin',str(base/'qwen3-fp16-2048.bin'))
model=json.loads((base/'model.json').read_text())
source=source.replace('15f274d4434191168c6f15fa249181aec8691cec378ae066e9e8843a9b171efb',model['sha256'])
source=source.replace('memmap=1164292K$',f'memmap={(model["bytes"]+4095)//4096*4}K$')
source=source.replace('/workspaces/repository/serve/gpu-l1/resource-trace.json',str(launch/'resource-trace.json'))
cfg=json.loads((launch/'host-config.json').read_text())
marker=f'L1_DPS_BATCH_NATIVE_PASS policy={cfg["policy"]} max_batch={cfg["max_batch"]} shapes={cfg["shapes"]} cpl=0 mm=none no_libcuda=1'
source=source.replace('L1_PARALLEL_PASS modes=2 cases=5 tokens_per_mode=320 cpl=0 mm=none',marker)
source=source.replace('multi-CTA multi-warp Qwen decode graph versus cooperative persistent queue','DPS paged batch with identical host ownership protocol')
if os.environ.get('MEGAKERNEL_NO_ROM')=='1':
    assert "f'vfio-pci,host={device}'" in source
    source=source.replace("f'vfio-pci,host={device}'","f'vfio-pci,host={device},rombar=0'")
print('BATCH_PROBE_SOURCE_SHA256',hashlib.sha256(source.encode()).hexdigest(),flush=True)
exec(compile(source,str(repo/'serve/gpu-l1/probe-modelos.py'),'exec'))
