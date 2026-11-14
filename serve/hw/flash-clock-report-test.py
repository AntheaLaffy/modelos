#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Actual Flash completion-clock helper: no serving RPC, diagnostic receipts kept."""
from pathlib import Path
import subprocess,tempfile
root=Path(__file__).resolve().parents[2]
s=(root/'serve/core/engine.c').read_text();start=s.index('static void flash_clock_report(')
opening=s.index('{',start);depth,end=1,opening+1
while depth:
    depth+=(s[end]=='{')-(s[end]=='}');end+=1
actual=s[start:end]
code=r'''
#include <assert.h>
#include <stdint.h>
typedef uint32_t u32;
static unsigned calls,reports;static int status;
static int m3_gpu_clock_samples(u32 k[12]) {
 calls++;for(unsigned i=0;i<12;i++)k[i]=i;return status;
}
#define pr_info(...) (++reports)
'''+actual+r'''
int main(void) {
 (void)m3_gpu_clock_samples;
 flash_clock_report();status=-5;flash_clock_report();
#if defined(MOS_PREFILL_PROFILE) && MOS_PREFILL_PROFILE
 assert(calls==2 && reports==2);
#else
 assert(!calls && !reports);
#endif
 return 0;
}
'''
with tempfile.TemporaryDirectory(prefix='modelos-flash-clock-report-') as directory:
    binary=Path(directory)/'check'
    for flags in ([],['-DMOS_PREFILL_PROFILE=0'],['-DMOS_PREFILL_PROFILE=2']):
        subprocess.run(['cc',*flags,'-std=gnu11','-Wall','-Wextra','-Werror','-x','c','-','-o',str(binary)],input=code,text=True,check=True)
        subprocess.run([str(binary)],check=True)
print('PASS actual Flash clock helper: default/PF0 no GSP call; diagnostics retain success/error receipts')
