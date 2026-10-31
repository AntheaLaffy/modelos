#!/usr/bin/env python3
"""Check the linked x86 image for removed CPU user entries; no runtime tripwire."""
import argparse,json,re,struct,subprocess
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('vmlinux');a=p.parse_args();path=Path(a.vmlinux)
b=path.read_bytes();assert b[:6]==b'\x7fELF\x02\x01'
h=struct.unpack_from('<16sHHIQQQIHHHHHH',b); shoff,shentsize,shnum=h[6],h[11],h[12]
sections=[struct.unpack_from('<IIQQQQIIQQ',b,shoff+i*shentsize) for i in range(shnum)]
syms={}
for sh in sections:
 if sh[1]!=2:continue
 st=sections[sh[6]]; strings=b[st[4]:st[4]+st[5]]
 for pos in range(sh[4],sh[4]+sh[5],sh[9]):
  name,info,other,idx,value,size=struct.unpack_from('<IBBHQQ',b,pos)
  end=strings.find(b'\0',name); syms[strings[name:end].decode(errors='replace')]=(idx,value,size)
idx,value,size=syms['gdt_page'];sh=sections[idx];off=sh[4]+value-sh[3]
# x86-64 Linux default CPU-user code/data selectors occupy GDT entries 4..6.
user_gdt={str(i):hex(struct.unpack_from('<Q',b,off+i*8)[0]) for i in (4,5,6)}
patterns=[r'^entry_SYSCALL',r'^entry_INT80',r'^do_syscall_',r'^sys_call_table$',r'^__x64_sys_',r'^__ia32_sys_',r'^start_thread$',r'^user_mode_thread$',r'^swapgs_restore_regs_and_return_to_usermode$',r'^exit_to_user_mode',r'^irqentry_exit_to_user_mode',r'^do_user_addr_fault$',r'^handle_mm_fault$',r'^do_mmap$',r'^kernel_execve$']
remaining=sorted(n for n in syms if any(re.search(p,n) for p in patterns))
text=subprocess.check_output(['objdump','-d','--no-show-raw-insn',str(path)],text=True)
insns=[line.strip() for line in text.splitlines() if re.search(r'^\s*[0-9a-f]+:\s+(?:syscall|sysret[ql]?|sysenter|sysexit[ql]?)(?:\s|$)',line)]
r={'file':str(path),'default_user_gdt':user_gdt,'remaining_user_entry_symbols':remaining,'cpu_syscall_return_instructions':insns,'kernel_iret_instructions':sum(bool(re.search(r':\s+iret',l)) for l in text.splitlines()),'definition':'Static final-ELF check, not a runtime transition counter or hardware proof. Kernel IRET remains for IRQ/NMI return.'}
print(json.dumps(r,indent=2))
assert all(v=='0x0' for v in user_gdt.values()),user_gdt
assert not remaining,remaining
assert not insns,insns

