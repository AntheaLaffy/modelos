#!/usr/bin/env python3
"""Report the M2 ELF/config removal checks and fixed-stack undefined symbols."""
import argparse,hashlib,json,re,subprocess
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('build',type=Path);p.add_argument('--stack',type=Path);a=p.parse_args()
vmlinux=a.build/'vmlinux';config=(a.build/'.config').read_text()
nm=subprocess.check_output(['nm','--defined-only',str(vmlinux)],text=True)
names=[line.split()[-1]for line in nm.splitlines()if line.split()]
patterns={'tcp_v4_rcv':r'^tcp_v4_rcv(?:\.|$)','net_rx_action':r'^net_rx_action(?:\.|$)','alloc_skb_family':r'alloc_skb','virtnet_poll':r'^virtnet_poll(?:\.|$)'}
result=dict(vmlinux=str(vmlinux),vmlinux_sha256=hashlib.sha256(vmlinux.read_bytes()).hexdigest(),config_sha256=hashlib.sha256((a.build/'.config').read_bytes()).hexdigest(),config_net_disabled='# CONFIG_NET is not set' in config,config_inet_disabled='CONFIG_INET=y' not in config,polled_driver='CONFIG_MODELOS_POLL_NET=y' in config,symbols={key:[name for name in names if re.search(pattern,name)]for key,pattern in patterns.items()},present=[name for name in ['mos_net_init','mos_net_poll','mos_net_flush','mos_net_read','mos_net_write','mos_nic_init','mos_nic_receive','mos_nic_send']if name in names])
if a.stack:result['stack_undefined']=subprocess.check_output(['nm','-u',str(a.stack)],text=True).splitlines()
result['pass']=result['config_net_disabled']and result['config_inet_disabled']and result['polled_driver']and not any(result['symbols'].values())
print(json.dumps(result,indent=2))
raise SystemExit(0 if result['pass']else 1)
