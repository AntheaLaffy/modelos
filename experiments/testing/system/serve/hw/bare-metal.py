#!/usr/bin/env python3
"""Read-only bare-metal prerequisites; never loads/reboots/rebinds anything."""
import argparse,json,lzma,os,platform,shutil
from pathlib import Path

def collect(config):
 text=config.read_text();options={}
 for line in text.splitlines():
  if line.startswith('CONFIG_')and'='in line:
   key,value=line.split('=',1);options[key]=value
  elif line.startswith('# CONFIG_')and line.endswith(' is not set'):options[line.split()[1]]='n'
 keys=['BLOCK','BLK_DEV_NVME','NVME_CORE','R8169','PHYLIB','REALTEK_PHY','MDIO_DEVICE','KEXEC','KEXEC_FILE','KEXEC_HANDOVER','WATCHDOG','ITCO_WDT','EFI_STUB','PCI','NET','INET','NR_CPUS']
 pci=[]
 for p in Path('/sys/bus/pci/devices').iterdir():
  try:
   cls=(p/'class').read_text().strip()
   if cls not in ('0x020000','0x010802','0x030000'):continue
   pci.append(dict(bdf=p.name,pci_class=cls,vendor=(p/'vendor').read_text().strip(),device=(p/'device').read_text().strip(),driver=(p/'driver').resolve().name))
  except OSError:pass
 module=next(Path('/workspaces/build/perf/root/usr/lib/modules').rglob('r8169.ko.xz'))
 source=(config.parent.parent/'linux').resolve()/'drivers/net/ethernet/realtek/r8169_main.c'
 return dict(read_only=True,host_kernel=platform.release(),host_cmdline=Path('/proc/cmdline').read_text().strip(),pci=pci,
  config=str(config),trimmed_options={key:options.get('CONFIG_'+key,'absent (dependency disabled)')for key in keys},
  trimmed_source_has_8126='0x8126'in source.read_text(),linux_6_12_r8169_has_8126_alias=b'pci:v000010ECd00008126'in lzma.decompress(module.read_bytes()),
  linux_6_12_nvme_module=bool(list(module.parents[3].rglob('nvme.ko.xz'))),
  namespace_net_devices=sorted(p.name for p in Path('/sys/class/net').iterdir()),kubectl=shutil.which('kubectl'),
  bootloader_observation='Workspace mount namespace; host /boot, EFI variables, GRUB env and host pod inventory unverified',
  host_grubenv_visible=Path('/boot/grub/grubenv').is_file(),host_efi_variables_visible=Path('/sys/firmware/efi/efivars').is_dir(),
  kexec_load_disabled=Path('/proc/sys/kernel/kexec_load_disabled').read_text().strip(),
  automatic_fallback='not demonstrated; one-shot GRUB needs writable env + independent tested watchdog/BMC reset; kexec alone cannot recover a hang')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--config',type=Path,default=Path('/workspaces/hw/eval-image/native/.config'));p.add_argument('--output',type=Path,required=True);a=p.parse_args();assert a.output.resolve().is_relative_to('/workspaces/hw')
 data=collect(a.config);a.output.write_text(json.dumps(data,indent=2)+'\n');print(json.dumps(data,indent=2))
