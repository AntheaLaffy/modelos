#!/usr/bin/env python3
"""Pin the exact KHO/driver source lines used by the kexec experiment."""
from pathlib import Path
import hashlib,json,subprocess
out=Path('/workspaces/kexec/source-audit.json')
roots={'stock':Path('/workspaces/kexec/linux-stock'),'modelos':Path('/workspaces/kexec/linux-modelos'),'nvidia':Path('/workspaces/src/nvidia-stock')}
files={'stock':['include/linux/kexec_handover.h','kernel/Kconfig.kexec','kernel/kexec_handover.c','kernel/kexec_core.c','mm/memblock.c'], 'modelos':['include/linux/kexec_handover.h','kernel/Kconfig.kexec','kernel/kexec_handover.c'], 'nvidia':['kernel-open/nvidia/nv-pci.c','kernel-open/nvidia/nv.c']}
result={}
terms=('kho_preserve','kho_restore','kho_add_subtree','kho_retrieve_subtree','kho_parse_enable','KEXEC_HANDOVER','device_shutdown','nv_pci_shutdown','rm_shutdown_adapter','NV_FLAG_TRIGGER_FLR','os_pci_trigger_flr','pci_clear_master')
for name,root in roots.items():
 result[name]={'commit':subprocess.check_output(['git','-C',str(root),'rev-parse','HEAD'],text=True).strip(),'files':{}}
 for namefile in files[name]:
  p=root/namefile;b=p.read_bytes()
  result[name]['files'][namefile]={'sha256':hashlib.sha256(b).hexdigest(),'matches':[{'line':n,'text':line.strip()}for n,line in enumerate(b.decode().splitlines(),1) if any(t in line for t in terms)]}
out.write_text(json.dumps(result,indent=2)+'\n');print(out)
