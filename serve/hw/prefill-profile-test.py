#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Actual completion reducer: unordered stamps, missing launches and clock origin."""
from pathlib import Path
import subprocess
import tempfile

root = Path(__file__).resolve().parents[2]
source = (root / 'serve/offload/prefill.c').read_text()
start = source.index('static int stamp_order(')
end = source.index('/* The prompt tokens', start)
prefix = r'''
#include <assert.h>
#include <stdint.h>
#include <stdbool.h>
#include <string.h>
#include <stdarg.h>
#include <stdio.h>
typedef uint8_t u8;typedef uint16_t u16;typedef uint32_t u32;typedef unsigned long long u64;
#include "serve/offload/prefill-profile.h"
#define MOS_PREFILL_KERNELS 3
#define PF_SEM_START 352
#define READ_ONCE(x) (x)
static const struct {const char *name;} mos_prefill_entries[3]={{"exact<A>"},{"exact_B"},{"unused"}};
struct buffer {void *cpu;};
struct prefill_path {
 struct buffer stamp,stage,push;u32 stamp_n;u64 launches;
 u16 stamp_k[4],stamp_layer[4];u8 stamp_phase[4];
};
struct joint_owner {struct prefill_path prefill;};
static char output[8192];static unsigned used;
static void emit(const char *fmt,...) {
 va_list ap;va_start(ap,fmt);used+=vsnprintf(output+used,sizeof(output)-used,fmt,ap);va_end(ap);
}
#define pr_info emit
static int mos_role_sort_u32(u32 *order,u32 n,int (*cmp)(u32,u32,const void *),const void *ctx) {
 for(u32 i=1;i<n;i++)for(u32 j=i;j&&cmp(order[j-1],order[j],ctx)>0;j--){u32 v=order[j];order[j]=order[j-1];order[j-1]=v;}return 0;
}
'''
main = r'''
int main(void) {
 static u8 scratch[(4<<20)+64];u64 stamps[8]={0},push[64]={0};
 struct joint_owner o={0};struct prefill_path *p=&o.prefill;
 p->stage.cpu=scratch;p->stamp.cpu=stamps;p->push.cpu=push;p->stamp_n=4;p->launches=5;
 /* Exact A ends at 200 and 700200; B ends at 700250. Fourth is missing.
  * A's 700000ns delta stays with A; no threshold turns it into a gap. */
 stamps[1]=700200;stamps[3]=200;stamps[5]=700250;
 p->stamp_k[0]=p->stamp_k[1]=0;p->stamp_k[2]=1;
 p->stamp_phase[0]=PF_PHASE_ATTN;p->stamp_phase[1]=PF_PHASE_ATTN;p->stamp_phase[2]=PF_PHASE_EXPERT;
 p->stamp_layer[0]=7;p->stamp_layer[1]=0;p->stamp_layer[2]=8;
 push[(PF_SEM_START+8)/8]=100;
 prefill_stamp_report(&o);
 assert(strstr(output,"launches=5 recorded=4 stamped=3 missing=2 start_valid=1 span_ns=700150"));
 assert(strstr(output,"phase=attention completion_delta_ns=700100 launches=2"));
 assert(strstr(output,"phase=expert completion_delta_ns=50 launches=1"));
 assert(strstr(output,"completion_delta_ns=700100 peak_delta_ns=700000 peak_layer=7 peak_phase=attention launches=2 kernel_id=0 kernel=exact<A>"));
 /* An absent/incompatible origin is explicit, first delta cannot be inferred. */
 used=0;output[0]=0;push[(PF_SEM_START+8)/8]=300;
 prefill_stamp_report(&o);
 assert(strstr(output,"start_valid=0 span_ns=700050"));
 assert(strstr(output,"phase=attention completion_delta_ns=700000 launches=2"));
 used=0;output[0]=0;memset(stamps,0,sizeof(stamps));prefill_stamp_report(&o);
 assert(strstr(output,"none launches=5 recorded=4 stamped=0"));
 return 0;
}
'''
with tempfile.TemporaryDirectory(prefix='modelos-prefill-profile-') as directory:
    binary = Path(directory) / 'check'
    subprocess.run(['cc', '-std=gnu11', '-Wall', '-Wextra', '-Werror',
                    '-Wno-misleading-indentation', '-I', str(root), '-x', 'c', '-',
                    '-o', str(binary)], input=prefix+source[start:end]+main,
                   text=True, check=True)
    subprocess.run([str(binary)], check=True)
print('PASS actual completion reducer: exact entries, no cutoff, missing stamps and clock origin')
