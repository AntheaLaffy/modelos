#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Actual reset post/poll and engine idle/activation paths with asynchronous CPU/CE fences."""
from pathlib import Path
import subprocess
import tempfile

root = Path(__file__).resolve().parents[2]
model = (root / 'serve/offload/model.c').read_text()
engine = (root / 'serve/core/engine.c').read_text()


def function(source, prefix):
    start = source.index(prefix)
    opening = source.index('{', start)
    depth, end = 1, opening + 1
    while depth:
        depth += (source[end] == '{') - (source[end] == '}')
        end += 1
    return source[start:end] + '\n'


prefix = r'''
#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <errno.h>
typedef uint8_t u8;typedef uint32_t u32;typedef uint64_t u64;typedef u32 mos_u32;
#define FLASH_API
#define FLASH_REQS 4
#define MOS_NATIVE_CATALOG_KEY 1
#define MOS_STRATA_INSTANCE_READY 7
#define MOS_PROFILE_COMPOSE_NS 0
#define MOS_PROFILE_METADATA_NS 1
#define pr_info(...) ((void)0)
struct joint_owner {
 u32 id,load_phase,reset_phase,step_phase,close_phase,draft_phase,reset_length;
 int reset_error;u64 reset_ticket,reset_background_at;
 bool reset_clean,reset_background;struct joint_owner *idle_next;
 struct {bool slot_windows;} policy;
 struct {u32 state;struct {u64 source_bytes;} experts;} instance;
 struct {void *cpu;u64 va;} frame;
 u64 release_offset,copy_release_offset,reset_command_offset;size_t reset_words;
 u64 phase_at,step_begin,step_source_bytes,times[2];u32 step_kind,phase_kind;int channel;
};
static struct joint_owner *joint_owners;
struct mos_speculation;
static u32 prepared,cpu_posts,gpu_posts,free_calls,leases;
static int cpu_done,gpu_done,channel_busy,post_busy,free_error,prepare_error;
static u64 now;
static u64 role_now_ns(void){return ++now;}
static bool joint_drafting(const struct joint_owner *o){return o->draft_phase;}
static int joint_reset_prepare(struct joint_owner *o){(void)o;prepared++;return prepare_error;}
static int joint_reset_cpu(void *p,mos_u32 n){(void)p;(void)n;return 0;}
static int mos_offload_coordinator_post(int (*fn)(void *,mos_u32),void *p,u64 *t){
 assert(fn==joint_reset_cpu&&p);cpu_posts++;*t=11;return 0;
}
static int mos_offload_coordinator_poll(u64 t){assert(t==11);return cpu_done;}
static int joint_channel_get(struct joint_owner *o){(void)o;if(channel_busy)return -EBUSY;leases++;return 0;}
static int joint_channel_put(struct joint_owner *o){(void)o;assert(leases);leases--;return 0;}
static int mos_native_post(int *channel,u64 commands,size_t words,u32 *done,u32 value,u64 *t){
 (void)channel;assert(commands&&words&&done&&value==1);
 if(post_busy)return -EAGAIN;gpu_posts++;*t=22;return 0;
}
static int mos_native_poll(int *channel,u64 t){(void)channel;assert(t==22);return gpu_done;}
static int mos_role_object_free(u32 id){assert(id);free_calls++;return free_error;}
static int joint_step_start(struct joint_owner *o,const int *tokens,u32 rows,u32 pos,struct mos_speculation *v){
 (void)tokens;(void)rows;(void)pos;(void)v;if(o->reset_phase)return -EBUSY;o->step_phase=1;return 0;
}
int mos_strata_model_reset_poll(void *p);
int mos_strata_model_reset_idle_post(void *) __attribute__((weak));
'''
code = prefix
for name in ['static int joint_owner_free(', 'FLASH_API int mos_strata_model_reset_post(',
             'static int joint_reset_complete(', 'FLASH_API int mos_strata_model_reset_idle_post(',
             'FLASH_API int mos_strata_models_idle_poll(', 'FLASH_API int mos_strata_model_reset_poll(',
             'FLASH_API int mos_strata_model_post(']:
    code += function(model, name)
code += r'''
struct mos_data_image {u32 unused;};
struct engine_instance {
 u64 image_key;u32 load_phase,flash_phase,fb_kind;int load_error,model;
 void *flash,*flash_image;struct {bool used;} reqs[FLASH_REQS];
};
static bool role_has_gpu=true;
static int source_load_poll(int *p){(void)p;return 1;}
static int mos_strata_model_prepare_poll(void *p){(void)p;return 1;}
static int mos_strata_image_post(void **p){*p=(void *)1;return 0;}
static int mos_strata_image_poll(void *p){(void)p;return 1;}
static int mos_strata_image_view(void *p,struct mos_data_image **d,const void **r,u64 *b){
 (void)p;*d=NULL;*r=NULL;*b=0;return 0;
}
static int mos_strata_model_bind(void *p,struct mos_data_image *d,const void *r,u64 b){
 (void)p;(void)d;(void)r;(void)b;return 0;
}
static int mos_strata_model_bind_poll(void *p){(void)p;return 1;}
'''
for name in ['int mos_engine_image_poll(', 'static bool flash_any(', 'static void flash_idle_prepare(']:
    code += function(engine, name)
code += r'''
static void ready_model(struct joint_owner *o,u32 id,u32 *frame){
 memset(o,0,sizeof(*o));o->id=id;o->load_phase=10;o->instance.state=MOS_STRATA_INSTANCE_READY;
 o->frame.cpu=frame;o->frame.va=0x500000;o->reset_words=17;
}
int main(void){
 u32 frame[64]={0};struct joint_owner a,b,d;ready_model(&a,1,frame);ready_model(&b,2,frame);ready_model(&d,3,frame);
 struct engine_instance c={.image_key=2,.load_phase=3,.flash=&a};
 /* Initial activation cannot publish Ready until the actual reset fence. */
 assert(!mos_engine_image_poll(&c)&&c.load_phase==6&&!a.reset_clean);
 assert(!mos_engine_image_poll(&c)&&cpu_posts==1&&prepared==1);
 assert(!mos_engine_image_poll(&c)&&c.load_phase==6);
 cpu_done=1;assert(!mos_engine_image_poll(&c)&&a.reset_phase==3);
 channel_busy=1;assert(!mos_engine_image_poll(&c)&&!leases);
 channel_busy=0;assert(!mos_engine_image_poll(&c)&&leases==1);
 post_busy=1;assert(!mos_engine_image_poll(&c)&&!gpu_posts);
 post_busy=0;assert(!mos_engine_image_poll(&c)&&gpu_posts==1);
 assert(!mos_engine_image_poll(&c)&&c.load_phase==6&&!a.reset_clean);
 gpu_done=1;assert(mos_engine_image_poll(&c)==1&&c.load_phase==4&&a.reset_clean&&!leases);
 /* A clean context reuses the completed reset, never another transfer. */
 assert(!mos_strata_model_reset_post(&a)&&mos_strata_model_reset_poll(&a)==1);
 assert(cpu_posts==1&&gpu_posts==1);
 assert(!mos_strata_model_post(&a,0,NULL,1,0,NULL)&&!a.reset_clean);
 a.step_phase=0;cpu_done=gpu_done=0;joint_owners=&a;a.idle_next=&b;b.idle_next=&d;
 /* No cleanup under any live/queued Request or engine work. */
 c.reqs[0].used=1;flash_idle_prepare(&c);assert(!a.reset_phase);
 c.reqs[0].used=0;c.flash_phase=1;flash_idle_prepare(&c);assert(!a.reset_phase);
 c.flash_phase=0;c.fb_kind=1;flash_idle_prepare(&c);assert(!a.reset_phase);
 c.fb_kind=0;flash_idle_prepare(&c);assert(a.reset_background&&a.reset_phase==1);
 assert(mos_strata_models_idle_poll()==1&&a.reset_phase==2);
 /* A new arrival joins the same work. No duplicate post, no false clean. */
 assert(!mos_strata_model_reset_post(&a)&&cpu_posts==2);
 assert(mos_strata_models_idle_poll()==1&&!a.reset_clean);
 cpu_done=1;assert(!mos_strata_model_reset_poll(&a)&&a.reset_phase==3);
 assert(mos_strata_models_idle_poll()==1&&a.reset_phase==4);
 assert(mos_strata_models_idle_poll()==1&&a.reset_phase==5&&gpu_posts==2);
 assert(!mos_strata_model_reset_post(&a)&&!mos_strata_model_reset_poll(&a));
 gpu_done=1;assert(mos_strata_models_idle_poll()==0&&a.reset_clean&&!a.reset_background&&!leases);
 /* A real CE failure leaves the uncertain operation and error retained. */
 a.reset_clean=false;assert(!mos_strata_model_reset_idle_post(&a));
 gpu_done=-EIO;
 for(u32 i=0;i<5&&a.reset_phase!=5;i++)assert(mos_strata_models_idle_poll()==1);
 assert(mos_strata_models_idle_poll()==-EIO&&!a.reset_clean&&a.reset_phase==5);
 assert(mos_strata_model_reset_post(&a)==-EIO&&a.reset_ticket==22&&leases==1);
 /* Failed object retirement keeps the maintenance registration intact. */
 free_error=-EBUSY;assert(joint_owner_free(&b)==-EBUSY&&a.idle_next==&b);
 free_error=0;assert(!joint_owner_free(&b)&&a.idle_next==&d);
 assert(!joint_owner_free(&d)&&!a.idle_next&&free_calls==3);
 assert(joint_owners==&a&&a.reset_background&&a.reset_ticket==22);
 return 0;
}
'''
# The fixture combines provider definitions with engine weak-call sites in one
# TU; its null-weak check is necessarily known true here, unlike separate objects.
with tempfile.TemporaryDirectory(prefix='modelos-reset-idle-') as directory:
    binary = Path(directory) / 'check'
    subprocess.run(['cc', '-std=gnu11', '-Wall', '-Wextra', '-Werror', '-Wno-misleading-indentation', '-Wno-address',
                    '-I', str(root), '-x', 'c', '-', '-o', str(binary)], input=code, text=True, check=True)
    subprocess.run([str(binary)], check=True)
print('PASS actual idle reset: activation fences, clean reuse, Request join, liveness/error retention and owner unlink')
