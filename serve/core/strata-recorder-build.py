#!/usr/bin/env python3
"""Specialize the existing recorder; generated binaries and traces stay on PVC."""
import argparse
import importlib.util
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[2]
p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--out', type=Path, default=Path('/workspaces/build/core-strata/segmented-recorder'))
a = p.parse_args()
assert a.out.resolve().is_relative_to('/workspaces')
a.out.mkdir(parents=True, exist_ok=True)
spec = importlib.util.spec_from_file_location('image_recorder', ROOT/'serve/kernels/image-recorder.patch.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
out = a.out/'recorder.c'
module.source(ROOT, out)
text = out.read_text()


def replace(old, new, count=1):
    global text
    assert text.count(old) == count, (old[:100], text.count(old), count)
    text = text.replace(old, new)


declarations = '''
static int mos_model_caller(void *);
void modelos_strata_model_range(unsigned,unsigned,void *,uint64_t);
static int mos_segment_attach(uint64_t,uintptr_t,size_t);
static void mos_segment_retire(uint64_t);
static int mos_segment_flush(uint64_t,uint64_t,int);
static int mos_gpu_reference(uint64_t,uint64_t,uint64_t,uint64_t,uint64_t,unsigned);
static void mos_capture_stats(void);
static uint64_t mos_record_count[64],mos_record_bytes[64],mos_staging_refs,mos_staging_bytes;
struct mos_control_candidate {uint64_t address,command,field;};
static __thread struct mos_control_candidate mos_control_pending[64];
static __thread unsigned mos_control_pending_count;
static void mos_control_result(uint64_t,unsigned,void *,size_t,int);
static int mos_control_inline_known(unsigned,uint64_t,unsigned,const void *,size_t);
static int mos_staging_reference(const struct record *,const void *);
static uint64_t mos_role_cpu_hash(uint64_t,size_t,const unsigned char *,unsigned,uint64_t);
static void mos_role_retire(void *);
static int mos_private_fault(uintptr_t);
static int mos_private_trap(void *);
static void mos_private_step(uintptr_t,void *);
static void mos_uvm_pool(uint64_t);
static void mos_capture_progress(void);
static uint64_t mos_now(void);
static void mos_output_append(const void *,size_t);
static void mos_output_finish(void);
static void mos_output_sync(void);
struct mos_timer { unsigned kind; uint64_t start; };
static struct { uint64_t calls,ns; } mos_timing[6];
static struct mos_timer mos_timer_begin(unsigned);
static void mos_timer_end(struct mos_timer *);
#define MOS_TIMER(k) struct mos_timer mos_t __attribute__((cleanup(mos_timer_end)))=mos_timer_begin(k)
'''
# Aggregate recorder writes are bounded even when several threads flush.
# A partial/capped trace must fail capture, never become a Model Image.
replace('static void write_all(const void *p, size_t n)\n{', '''static uint64_t mos_capture_bytes;
static void write_all(const void *p, size_t n)
{
    const uint64_t limit=8ULL<<30;
    uint64_t previous=__atomic_fetch_add(&mos_capture_bytes,n,__ATOMIC_RELAXED);
    if(n>limit || previous>limit-n){
        const char message[]="STRATA_CAPTURE_LIMIT: 8 GiB recorder budget exhausted\\n";
        syscall(SYS_write,2,message,sizeof(message)-1);
        mos_capture_stats();
        _exit(209);
    }''')
replace('        if (got <= 0) { sink = -1; break; }',
        '        if (got <= 0) { _exit(210); }')
replace('''    while (sink >= 0 && n) {
        ssize_t got = syscall(SYS_write, sink, p, n);
        if (got < 0 && errno == EINTR) continue;
        if (got <= 0) { _exit(210); }
        p = (const char *)p + got; n -= got;
    }''','    if(sink>=0 && n)mos_output_append(p,n);')
replace('__attribute__((destructor)) static void finalize(void)\n{',
        '__attribute__((destructor)) static void finalize(void)\n{\n    mos_capture_stats();')
replace('event(16,next_seq(),store_count,stores_flushed,0,0,0,NULL,0);image_flush();\n    pthread_mutex_unlock(&lock);\n}',
        'event(16,next_seq(),store_count,stores_flushed,0,0,0,NULL,0);image_flush();\n    pthread_mutex_unlock(&lock);mos_output_finish();\n}')
replace('static void image_before_doorbell(void)\n{','static void image_before_doorbell(void)\n{\n    MOS_TIMER(1);')
replace('    inside = 1;\n    unsigned cmd = _IOC_NR(request);','    MOS_TIMER(0);\n    inside = 1;\n    unsigned cmd = _IOC_NR(request);')
replace('    else event(10,next_seq(),1,0,0,0,0,"modelos-l1-v1",13);',
        '    else {event(10,next_seq(),1,0,0,0,0,"modelos-l1-v1",13);image_flush();fprintf(stderr,"STRATA_CAPTURE_OUTPUT async-32MiB-v1\\n");}')
replace('    size_t bytes=sizeof(*record)+record->size;',
        '    if(mos_staging_reference(record,data))return;\n    if(record->kind<64){mos_record_count[record->kind]++;mos_record_bytes[record->kind]+=sizeof(*record)+record->size;}\n    size_t bytes=sizeof(*record)+record->size;')
replace('        uintptr_t address=(uintptr_t)info->si_addr;',
        '        uintptr_t address=(uintptr_t)info->si_addr;\n        int mos_fault=mos_private_fault(address);if(mos_fault){if(mos_fault==2)mos_private_step(address,context);return;}')
replace('static void trap(int sig,siginfo_t *info,void *context)\n{',
        'static void trap(int sig,siginfo_t *info,void *context)\n{\n    if(mos_private_trap(context))return;')
replace('            uint64_t id=image_cpu_view(p->base,p->length);',
        '            uint64_t id=image_cpu_view(p->base,p->length);mos_uvm_pool(id);')
replace('static void image_before_doorbell(void);', 'static void image_before_doorbell(void);'+declarations)
replace('image_host_maps[id]=1;image_host_previous[id]=calloc(bytes,1);',
        'image_host_maps[id]=1;if(!mos_segment_attach(id,address,bytes))image_host_previous[id]=calloc(bytes,1);')
replace('image_host_maps[id]=1;image_host_previous[id]=calloc(size,1);',
        'image_host_maps[id]=1;if(!mos_segment_attach(id,(uintptr_t)cpu,size))image_host_previous[id]=calloc(size,1);')
replace('        if(!(m->prot&PROT_READ))continue;\n        for(size_t offset=0;offset<m->size;offset+=4096){',
        '        if(!(m->prot&PROT_READ))continue;\n        if(mos_segment_flush(m->id,seq,0))continue;\n        for(size_t offset=0;offset<m->size;offset+=4096){')
replace('        unsigned changed=0;\n        for(size_t offset=',
        '        if(mos_segment_flush(m->id,seq,1))continue;\n        unsigned changed=0;\n        for(size_t offset=')
replace('event(6,next_seq(),(uintptr_t)p,n,maps[i].id,0,0,NULL,0);',
        'mos_segment_retire(maps[i].id);event(6,next_seq(),(uintptr_t)p,n,maps[i].id,0,0,NULL,0);')
replace('image_host_maps[id]=0;free(image_host_previous[id]);',
        'mos_segment_retire(id);image_host_maps[id]=0;free(image_host_previous[id]);')
replace('                if(nonzero)event(8,seq,(uintptr_t)mirror->p+offset+at,a->mirror,offset+at,0,0,page,n);',
        '                if(nonzero){if(!mos_gpu_reference(seq,address+offset+at,a->mirror,offset+at,hash,n))event(8,seq,(uintptr_t)mirror->p+offset+at,a->mirror,offset+at,0,0,page,n);}')
replace('    struct record r = {0x31544c4d, kind, seq, a, b, c, result, error, size};',
        '    if(kind==9)fprintf(stderr,"STRATA_CAPTURE_OMISSION seq=%llu a=%llx b=%llx c=%llx result=%lld error=%u bytes=%u\\n",(unsigned long long)seq,(unsigned long long)a,(unsigned long long)b,(unsigned long long)c,(long long)result,error,size);\n    struct record r = {0x31544c4d, kind, seq, a, b, c, result, error, size};')
# The pinned libcuda marshaler copies a scalar header and inline entries into
# this exact 532-byte envelope. Verify its size, header-copy and ioctl sites;
# active entries are inline; header padding and inactive tail are not pointers.
driver=Path('/workspaces/modelos/baselines/stock-root/usr/lib/libcuda.so.615.78.08')
with driver.open('rb') as library:
    for offset,expected in (
        (0x4c63fd,'bf14020000418b5b10'),
        (0x4c6419,'c1e304'),
        (0x4c6428,'81fb00020000'),
        (0x4c6453,'498d4714'),
        (0x4c6462,'498b7318'),
        (0x4c653d,'498b4b18'),
        (0x4c6434,'418b03418907410fb6430441884704418b430841894708418b431041894710'),
        (0x4c64e6,'c78528ffffff26a080204c89bd30ffffffc78538ffffff14020000')):
        library.seek(offset)
        assert library.read(len(expected)//2)==bytes.fromhex(expected),'libcuda inline-control ABI changed'
replace('    } else {\n        for(size_t i=0;i+8<=bytes;i+=8) {','    } else if(mos_control_inline_known(kind,seq,cmd,arg,bytes)) {\n        /* Entire inline payload is already captured by buffer(). */\n    } else {\n        for(size_t i=0;i+8<=bytes;i+=8) {')
replace('''            if(p>=0x700000000000ULL && p<0x800000000000ULL)
                event(9,seq,p,cmd,0x2000+i,-1,ENOTSUP,NULL,0);''','''            if(p>=0x700000000000ULL && p<0x800000000000ULL){
                if(kind==11){
                    if(mos_control_pending_count==64){event(9,seq,p,cmd,0x2000+i,-1,ENOSPC,NULL,0);continue;}
                    mos_control_pending[mos_control_pending_count++]=(struct mos_control_candidate){p,cmd,0x2000+i};
                }else event(9,seq,p,cmd,0x2000+i,-1,ENOTSUP,NULL,0);
            }''')
replace('    nested(11,seq,cmd,payload,payload_size);','    mos_control_pending_count=0;\n    nested(11,seq,cmd,payload,payload_size);')
replace('    nested(12,seq,cmd,payload,payload_size);','    mos_control_result(seq,cmd,payload,payload_size,result);\n    nested(12,seq,cmd,payload,payload_size);')
replace('        control_pointees(kind,seq,p.cmd,p.params,p.paramsSize);',
        '        if(kind==11 || p.status==NV_OK)control_pointees(kind,seq,p.cmd,p.params,p.paramsSize);')
text += '\n'+(ROOT/'serve/core/strata-control.c').read_text()
text += '\n'+(ROOT/'serve/core/strata-segments.c').read_text()
text += '\n'+(ROOT/'serve/core/strata-roles.c').read_text()
text += '\n'+(ROOT/'serve/core/strata-staging.c').read_text()
text += '\n'+(ROOT/'serve/core/strata-output.c').read_text()
text += '\n'+(ROOT/'serve/core/strata-window.c').read_text()
text += '\n'+(ROOT/'serve/core/strata-mtp-observe.c').read_text()
text += '\n'+(ROOT/'serve/core/strata-model-memory.c').read_text()
out.write_text(text)
nv = Path('/workspaces/modelos/sources/nvidia-stock')
subprocess.run(['gcc', '-shared', '-fPIC', '-O2', '-Wall', '-Wextra', '-pthread', str(out), '-ldl',
    '-I/workspaces/kernels', '-I'+str(nv/'src/common/sdk/nvidia/inc'),
    '-I'+str(nv/'kernel-open/common/inc'), '-I'+str(nv/'kernel-open/nvidia-uvm'),
    '-I'+str(nv/'src/nvidia/arch/nvalloc/unix/include'), '-o', str(a.out/'recorder.new.so')], check=True)
(a.out/'recorder.new.so').replace(a.out/'recorder.so')
print('STRATA_SEGMENTED_RECORDER', a.out/'recorder.so')
