#!/usr/bin/env python3
"""Execute real native relocation functions with CPU transport fixtures.

--patch applies a proposed integration diff in memory, without changing or
copying another lane's source. No GPU code is compiled or executed.
"""
import argparse
from pathlib import Path
import subprocess
import tempfile
from transfer_test_support import library

ROOT = Path(__file__).resolve().parents[2]
import sys
sys.path.insert(0,str(ROOT))
from serve.offload.checkpoint_test_support import placement_object


def proposed(source, patch, path):
    selected = False
    before, after = [], []

    def flush():
        nonlocal source
        if before:
            old, new = ''.join(before), ''.join(after)
            if source.count(old) != 1:
                raise ValueError('patch context no longer unique/current')
            source = source.replace(old, new, 1)
        before.clear()
        after.clear()

    for line in patch.splitlines(keepends=True):
        if line.startswith('--- '):
            flush()
            selected = line[4:].strip() == 'a/' + path
        elif line.startswith('+++ '):
            continue
        elif line.startswith('@@ '):
            flush()
        elif selected:
            if line.startswith((' ', '-')):
                before.append(line[1:])
            if line.startswith((' ', '+')):
                after.append(line[1:])
    flush()
    return source


def function(source, name):
    start = source.index('static int ' + name + '(')
    opening = source.index('{', start)
    depth, end = 1, opening + 1
    while depth:
        depth += (source[end] == '{') - (source[end] == '}')
        end += 1
    return source[start:end] + '\n'


PREFIX = r'''
#include <assert.h>
#include <errno.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <stdio.h>
typedef uint8_t u8; typedef uint32_t u32; typedef uint64_t u64;
#define min_t(t,a,b) ((t)(a)<(t)(b)?(t)(a):(t)(b))
#define pr_info(...) ((void)0)
#include "serve/hw/copy-engine-transfer.h"
#include "os/mem/placement/placement.h"
enum { SOURCE_PLACEMENT_SUBMIT, SOURCE_PLACEMENT_COPY, SOURCE_PLACEMENT_MAP,
       SOURCE_PLACEMENT_FENCE, SOURCE_PLACEMENT_READY };
enum { MOS_PROFILE_MOVE_NS, MOS_PROFILE_MOVE_BYTES, MOS_PROFILE_WAKE_BYTES,
       MOS_PROFILE_PARK_BYTES };
struct source_object { u64 id, physical, bytes, va, map; u32 tier;
    bool allocated, mapped; struct mos_group group; struct mos_residency resident; };
struct source_instance {
    struct mos_ce_transfer ce_move;
    struct source_object weights, kv;
    bool pending, placement_queued, profiling;
    u32 placement_target, wanted_tier, move_stage, move_index, move_tier;
    u64 move_va, move_alias, move_ticket, move_bytes, move_started, times[4];
    struct mos_move_item move_item; struct mos_move_op move_op;
};
static u32 signal_words[1024];
static bool map_ready, mmu_ready, ce_ready, compute_ready, ce_held;
static int acquire_error, init_error, release_error, ce_error, map_error;
static u32 copy_index=2, ce_posts, compute_posts, commits;
static u64 compute_bytes, ce_bytes, chunk_bytes;
static struct source_object *object;
static u64 fifo[16]; static u32 userd[64], doorbell[64];
static u64 role_now_ns(void) { static u64 tick; return ++tick; }
static void *role_va(u64 address) { return (void *)(uintptr_t)address; }
static void source_placement_phase(struct source_instance *m, u32 p) { (void)m;(void)p; }
static unsigned source_weight_count(const struct source_instance *m) {(void)m;return 1;}
static struct source_object *source_moving_object(struct source_instance *m,unsigned i)
{ return i==0?&m->kv:i==1?&m->weights:NULL; }
static const char *source_moving_name(unsigned i) { (void)i; return "weights"; }
static u64 source_copy_alias_span(const struct source_instance *m) { (void)m;return 8ULL<<30; }
static u64 source_signal_va(struct source_instance *m) { (void)m;return 0x1000000; }
static u32 *source_signal(struct source_instance *m) { (void)m;return signal_words; }
u32 m3_native_copy_channel(void) { return copy_index; }
int m3_native_channel_acquire_on(u32 index, struct mos_native_aliases *a,u64 *lease) {
    assert(index==2 && !ce_held);
    if(acquire_error)return acquire_error;
    *a=(struct mos_native_aliases){fifo,16,userd,sizeof(userd),doorbell,sizeof(doorbell),0x400d0003};
    ce_held=true;*lease=9;return 0;
}
int mos_native_channel_init(struct mos_native_channel *c,const struct mos_native_channel_aliases *a)
{ c->aliases=*a;return init_error; }
u32 mos_native_put(const struct mos_native_channel *c) { (void)c;return 7; }
int m3_native_channel_release(u64 lease,u32 put) {
    assert(ce_held && lease==9 && put==7);
    if(release_error)return release_error;
    ce_held=false;return 0;
}
int mos_native_dma_pushbuffer(const struct mos_native_dma *copy,u32 *out) {
    assert(out==signal_words+16 && copy->release==0x1000100);
    assert(copy->bytes && copy->bytes<=1U<<30);
    chunk_bytes=copy->bytes;return 0;
}
int mos_native_post(struct mos_native_channel *c,u64 push,u32 words,u32 *release,u32 value,u64 *ticket) {
    assert(ce_held && c->aliases.token==0x400d0003 && push==0x1000040 && words==17);
    assert(release==signal_words+64 && value==1);
    *ticket=++ce_posts;return 0;
}
int mos_native_poll(struct mos_native_channel *c,u64 ticket) {
    assert(ce_held && c->aliases.token==0x400d0003 && ticket==ce_posts);
    if(ce_error)return ce_error;
    if(!ce_ready)return 0;
    ce_bytes+=chunk_bytes;return 1;
}
static int mos_role_gpu_mapping_granule(u64 map) { (void)map;return 4096; }
static int mos_role_gpu_move_post(u64 map,u32 tier,u64 alias,u64 *ticket) {
    assert(map==object->map && tier==1 && alias);*ticket=100;return map_error;
}
static int mos_role_gpu_poll(u64 ticket) { assert(ticket==100);return commits?mmu_ready:map_ready; }
static int mos_role_gpu_move_copy(u64 ticket,u64 *from,u64 *to,u64 *bytes) {
    assert(ticket==100 && map_ready && !commits);
    *from=object->va;*to=0x2200000000;*bytes=object->bytes;return 0;
}
static int mos_role_gpu_move_commit(u64 ticket) {
    assert(ticket==100 && (ce_bytes==object->bytes || compute_bytes==object->bytes));
    commits++;return 0;
}
static int mos_role_object_location(u64 id,u64 *physical,u64 *bytes,u32 *tier) {
    assert(id==1 && commits==1 && mmu_ready);*physical=0x200000;*bytes=object->bytes;*tier=1;return 0;
}
struct mos_native_model_op {u32 kind;u64 source,destination;u32 copy_bytes;};
static int source_reset_stream(struct source_instance *m) { assert(!m->pending);return 0; }
static int source_emit(struct source_instance *m,const struct mos_native_model_op *op)
{ (void)m;assert(op->kind==1);compute_bytes+=op->copy_bytes;return 0; }
static int source_post(struct source_instance *m) { assert(!m->pending);m->pending=true;compute_posts++;return 0; }
static int source_poll_stream(struct source_instance *m) {
    assert(m->pending);if(!compute_ready)return 0;m->pending=false;return 1;
}
'''
MAIN = r'''
static void setup(struct source_instance *m,u64 bytes) {
    memset(m,0,sizeof(*m));map_ready=mmu_ready=ce_ready=compute_ready=ce_held=false;
    acquire_error=init_error=release_error=ce_error=map_error=0;
    ce_posts=compute_posts=commits=0;compute_bytes=ce_bytes=chunk_bytes=0;copy_index=2;
    m->move_va=0x2000000000;m->placement_queued=true;m->placement_target=1;
    object=&m->weights;
    *object=(struct source_object){.id=1,.bytes=bytes,.va=0x1000000000,.map=1,.mapped=true,.allocated=true};
    object->group.count=1;object->group.table=&object->resident;
}
static void finish(struct source_instance *m) {
    assert(m->move_stage==3 && commits==1 && object->resident.moving);
    assert(!source_move_poll(m) && object->resident.moving);
    mmu_ready=true;
    assert(source_move_poll(m)==1 && !m->move_stage && !object->resident.moving);
    assert(object->resident.flags==MOS_MEMORY_GPU && !m->ce_move.lease && !ce_held);
}
int main(void) {
    struct source_instance m;
    if(HAVE_CE) {
        setup(&m,(4ULL<<30)+777);
        assert(source_move_next(&m)==1 && ce_held && object->resident.moving);
        assert(!source_move_poll(&m) && !ce_posts);
        map_ready=true;
        assert(!source_move_poll(&m) && m.move_stage==2 && ce_posts==1 && !compute_posts);
        assert(!source_move_poll(&m) && !commits);
        ce_ready=true;
        for(unsigned i=0;i<4;i++)assert(!source_move_poll(&m) && !commits);
        assert(!source_move_poll(&m) && commits==1 && ce_posts==5);
        assert(!source_move_poll(&m));mmu_ready=true;release_error=-EBUSY;
        assert(source_move_poll(&m)==-EBUSY && ce_held && object->resident.moving);
        release_error=0;
        assert(source_move_poll(&m)==1 && !ce_held && !object->resident.moving);
        /* A CE error never authorizes MMU commit or residency publication. */
        setup(&m,777);assert(source_move_next(&m)==1);map_ready=true;
        assert(!source_move_poll(&m));ce_error=-EIO;
        assert(source_move_poll(&m)==-EIO && m.ce_move.move.ticket && ce_held && !commits);
        mos_ce_transfer_cancel(&m.ce_move);ce_error=0;ce_ready=true;
        assert(source_move_poll(&m)==-EIO && !m.ce_move.move.ticket && ce_held && !commits);
        assert(object->resident.moving);
        setup(&m,777);map_error=-EIO;
        assert(source_move_next(&m)==-EIO && ce_held && object->resident.moving);
        /* Before a stage number exists, retry must keep the uncertain Move
         * and CE lease instead of reaching begin() and dropping the lease. */
        assert(!m.move_stage && m.move_op.active);
        struct mos_move_item saved=m.move_item;
        assert(source_move_next(&m)==-EBUSY && ce_held && m.move_op.active);
        assert(!memcmp(&saved,&m.move_item,sizeof(saved)));
        setup(&m,777);init_error=-EINVAL;
        assert(source_move_next(&m)==-EINVAL && ce_held && !object->resident.moving && !commits);
        assert(source_move_next(&m)==-EBUSY && ce_held && !commits);
    }
    /* No independent CE, or another owner holding it, keeps compute fallback. */
    for(unsigned arm=0;arm<2;arm++) {
        setup(&m,(4ULL<<30)+777);
        if(arm)acquire_error=-EBUSY;else copy_index=~0U;
        assert(source_move_next(&m)==1 && !ce_held);
        map_ready=true;
        assert(!source_move_poll(&m) && m.pending && compute_posts==1 && !ce_posts);
        assert(!source_move_poll(&m) && !commits);
        compute_ready=true;
        assert(!source_move_poll(&m) && commits==1);
        finish(&m);
    }
    puts(HAVE_CE?"PASS actual CE relocation: full-copy -> MMU -> residency, contention and error lifetimes":"PASS existing compute fallback only; CE integration absent");
    return 0;
}
'''


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument('--patch', type=Path)
    opts = args.parse_args()
    path = 'serve/engine/native-relocation.c'
    source = (ROOT / path).read_text()
    if opts.patch:
        source = proposed(source, opts.patch.read_text(), path)
    ce = 'mos_ce_transfer_start' in source
    code = PREFIX + ('\n#define HAVE_CE %d\n' % ce)
    code += ''.join(function(source, f) for f in ('source_move_next', 'source_move_emit', 'source_move_poll'))
    code += MAIN
    with tempfile.TemporaryDirectory(prefix='modelos-ce-relocation-') as tmp:
        binary = str(Path(tmp) / 'check')
        subprocess.run(['cc', '-std=gnu11', '-O1', '-Wall', '-Wextra',
                        '-Werror', '-Wno-unused-function', '-Wno-unused-parameter',
                        '-Wno-misleading-indentation', '-I', str(ROOT), '-x', 'c', '-',
                        '-x', 'none', placement_object(tmp), library(tmp), '-ldl', '-lpthread', '-lm', '-o', binary],
                       input=code, text=True, check=True)
        subprocess.run([binary], check=True)


if __name__ == '__main__':
    main()
