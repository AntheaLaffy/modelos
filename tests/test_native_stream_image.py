"""Actual owner discovery/materialization: disk metadata has a private lifetime."""
from pathlib import Path
import copy
import subprocess
import tempfile
import unittest

from serve.image.native_descriptor import publication
from serve.image.native_image import HEADER, align, emit_header
from serve.image.native_headers import binding
from serve.image.native_model import groups
from serve.image.native_numerics import from_command


def inputs():
    config = dict(num_hidden_layers=2, hidden_size=4, intermediate_size=8,
        num_attention_heads=2, num_key_value_heads=1, head_dim=2, vocab_size=16,
        max_position_embeddings=32, rms_norm_eps=1e-6, tie_word_embeddings=False,
        model_type='qwen3')
    tensors=[];at=4096
    for name, sources in groups(config).items():
        shape=[sum(s[0] for _,s in sources),*sources[0][1][1:]]
        size=2
        for n in shape:size*=n
        tensors.append(dict(name=name,shape=shape,dtype='BF16',offset=at,bytes=size));at=align(at+size)
    rope=at;rope_bytes=32*2*4
    tensors.append(dict(name='rotary.cos_sin',shape=[32,2],dtype='F32',offset=rope,bytes=rope_bytes))
    programs_offset=5<<30
    programs=[dict(role='embedding',entry='original_embedding',origin='original/module.cubin',
                   offset=programs_offset,bytes=2048),
              dict(role='assertfail',entry='__assertfail',offset=programs_offset,bytes=2048)]
    layout=dict(bytes=programs_offset+4096,weights_offset=4096,weights_bytes=rope-4096,
        rope_offset=rope,rope_bytes=rope_bytes,programs_offset=programs_offset,programs_bytes=2048,
        tensors=tensors,programs=programs)
    m=dict(layout=layout,configuration=config,catalog=dict(key=1,name='CPU-Qwen'),
        serving=dict(context=16,batch=2,prefill_rows=16,kv_tokens=32),
        numerical=from_command('["worker","--attention-backend","triton","--triton-attention-num-kv-splits","32"]'))
    header=HEADER.pack(b'MOSNAT01',2,4096,*(layout[k] for k in ('bytes','weights_offset',
        'weights_bytes','rope_offset','rope_bytes','programs_offset','programs_bytes')),
        bytes(32),bytes(32),bytes(32),len(tensors),len(programs),1,32,bytes(32))
    return m,header


CHECK=r'''
#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
typedef uint8_t u8;typedef uint32_t u32;typedef uint64_t u64;
#define ALIGN(n,a) (((n)+(a)-1)&~((a)-1))
#define ARRAY_SIZE(a) (sizeof(a)/sizeof((a)[0]))
#define pr_info(...) ((void)0)
#include "serve/engine/native-image.h"
static int role_native_image_stream_read(void *,u64,void *,u32);
static void role_pause(void){}
#include "serve/engine/native-image-read.h"
#include "serve/engine/native-descriptor-read.h"
#include "serve/engine/native-descriptor-qwen.h"
#include "native-image-data.h"
#define MOS_REQUEST_CAPACITY 128U
struct mos_object_id {u64 namespace;u32 slot,generation;};
#include "source-capacities.h"
struct mos_native_layer_tape {u64 unused;};
#include "source-record.h"
#include "serve/engine/native-layout.h"
struct object {u64 physical,bytes;bool allocated,mapped;};
struct transfer {u64 lease;};
struct source_instance {
 const struct source_image *input,*binding_input;struct source_image runtime_image;struct source_layout layout;
 struct object image,image_header,descriptor;struct mos_native_descriptor_read descriptor_read;
 struct mos_native_image_read image_read;
 bool image_held,image_streamed,image_header_read,descriptor_bound,pending,load_copy_active,image_release_pending;
 bool training_programs,training_loss_programs;
 bool live,training_head_program,training_norm_program,training_down_program,training_silu_program,training_gate_up_program;
 u32 load_phase;u64 storage_owner,load_phase_at;u32 training_derivatives[1];
 void *image_reader;u64 image_disk_bytes,weight_file_offset;struct transfer ce_load;
};
static struct source_instance *source_captured_owner;
static int source_lora_programs(const struct source_image *s){(void)s;return 0;}
static int source_loss_programs(const struct source_image *s){(void)s;return 0;}
#ifdef MOS_NATIVE_RUNTIME_ONLY
static u64 role_now_ns(void){return 17;}
static int source_activation_error(const char *phase,unsigned line,int rc){(void)phase;(void)line;return rc;}
static u64 source_storage_serial;
#include "source-bootstrap.h"
#endif
static struct mos_native_model_header expected_header;
#define native_expected_header ((const u8 *)&expected_header)
static const struct source_image source_default_image={
#ifndef MOS_NATIVE_RUNTIME_ONLY
 .bytes=MOS_NATIVE_IMAGE_BYTES
#else
 .directory_required=true
#endif
};
static int mos_role_object_location(struct mos_object_id id,u64 *physical,u64 *bytes,u32 *tier){
 (void)id;(void)physical;(void)bytes;(void)tier;abort();
}
static u8 legacy[4096],page[4096],*directory;static u64 directory_bytes;
static unsigned opens,reads,allocations,selected,closed,retired;
static int open_error,read_error,close_error,retire_error;static bool corrupt,runtime;
static u64 capacity;static void *backings[64];
static void *role_va(u64 physical){return (void *)(uintptr_t)physical;}
static int role_native_image_stream_open(void **reader,u64 *bytes){
 opens++;if(open_error)return open_error;*reader=(void *)7;*bytes=capacity;return 0;
}
static int role_native_image_stream_open_for(u32 slot,void **reader,u64 *bytes){
 selected=slot;return role_native_image_stream_open(reader,bytes);
}
static int role_native_image_stream_close(void *reader){assert(reader==(void *)7);closed++;return close_error;}
static int source_backing(struct source_instance *m,struct object *o,u32 tier,u32 kind,u64 bytes){
 (void)m;assert(!tier&&kind==4&&!o->allocated);assert(++allocations<64);
 bytes=ALIGN(bytes,4096);backings[allocations]=aligned_alloc(4096,bytes);assert(backings[allocations]);
 memset(backings[allocations],0,bytes);
 *o=(struct object){.allocated=true,.physical=(u64)(uintptr_t)backings[allocations],.bytes=bytes};return 0;
}
static int source_retire_object(struct object *o){
 if(retire_error&&o->allocated)return retire_error;
 if(o->allocated){for(unsigned i=1;i<=allocations;i++)if(backings[i]==role_va(o->physical)){
  free(backings[i]);backings[i]=NULL;break;}
  o->allocated=false;retired++;}
 return 0;
}
static int role_native_image_stream_read(void *reader,u64 offset,void *out,u32 bytes){
 assert(reader==(void *)7);assert(bytes<=1U<<20&&!(bytes&511)&&!(offset&511)&&!((uintptr_t)out&511));reads++;
 if(read_error)return read_error;
 if(!offset){assert(bytes==4096);memcpy(out,runtime?page:legacy,bytes);if(corrupt)((u8 *)out)[0]^=1;}
 else if(runtime&&offset>=expected_header.bytes){
  u64 at=offset-expected_header.bytes;assert(at<=directory_bytes&&bytes<=directory_bytes-at);
  memcpy(out,directory+at,bytes);
 }else {assert(offset==expected_header.programs_offset&&bytes==2048);memset(out,0x5a,bytes);}
 return 0;
}
#include "serve/engine/native-image-binding.c"
#include "stream.h"
#include "drop.h"
#include "present.h"
static struct source_image base(void){
#ifdef MOS_NATIVE_RUNTIME_ONLY
 return (struct source_image){.directory_required=true};
#else
 return (struct source_image){.bytes=expected_header.bytes,.program_family=MOS_NATIVE_PROGRAM_FAMILY,
  .tensors=native_tensor_sources,.programs=native_program_sources,
  .tensor_count=sizeof(native_tensor_sources)/sizeof(native_tensor_sources[0]),
  .program_count=sizeof(native_program_sources)/sizeof(native_program_sources[0])};
#endif
}
#ifdef MOS_NATIVE_RUNTIME_ONLY
static int acquire_unused(void *p,struct mos_object_id *id,u64 *bytes){(void)p;(void)id;(void)bytes;abort();}
static int release_unused(void *p){(void)p;abort();}
static void bootstrap_test(void){
 struct source_image source=base();source.acquire=acquire_unused;source.put=source.release=release_unused;
 struct source_instance m={0};
 assert(source_load_post(&m,&source)==0&&m.load_phase==1&&!m.layout.valid&&!m.descriptor_bound);
 assert(m.input==&source&&m.binding_input==&source&&m.storage_owner==1&&m.load_phase_at==17);
 assert(!m.image.allocated&&!m.image_header.allocated&&!m.descriptor.allocated);
 struct source_image other=source;assert(source_bind_image(&m,&other)==-EBUSY&&m.input==&source);
 m=(struct source_instance){0};source.training_parameter_count=1;
 assert(source_load_post(&m,&source)==-EOPNOTSUPP&&!m.input&&!m.load_phase);
}
#endif
static void load_file(const char *path,u8 *out,size_t n){FILE*f=fopen(path,"rb");assert(f);assert(fread(out,1,n,f)==n);fclose(f);}
int main(int argc,char **argv){
#ifdef MOS_NATIVE_RUNTIME_ONLY
 bootstrap_test();
#endif
 assert(argc==4);load_file(argv[1],legacy,4096);memcpy(&expected_header,legacy,sizeof(expected_header));
 load_file(argv[2],page,4096);struct mos_native_descriptor_locator loc;
 struct mos_native_model_header version3;memcpy(&version3,page,sizeof(version3));
 assert(!mos_native_descriptor_locate(page,version3.bytes,&loc));directory_bytes=ALIGN(loc.bytes,512);
 directory=malloc(directory_bytes);assert(directory);load_file(argv[3],directory,directory_bytes);
 capacity=expected_header.bytes;
 unsigned presence_reads=reads,presence_closed=closed;
 assert(source_image_present()==1&&reads==presence_reads&&closed==presence_closed+1);
 capacity=version3.bytes;assert(source_image_present()==1&&reads==presence_reads);
 open_error=-EBUSY;assert(source_image_present()==-EBUSY);open_error=0;capacity=expected_header.bytes;
 unsigned before;
#ifndef MOS_NATIVE_RUNTIME_ONLY
 /* Old v2 sources retain exact descriptor matching and full-u64 offsets. */
 for(u32 family=0;family<2;family++){
  struct source_image input=base();input.program_family=family;
  struct source_instance m={.input=&input,.binding_input=&input};unsigned before=reads;
  assert(!source_stream_image_acquire(&m)&&m.image_held&&m.image_streamed&&m.image_reader);
  assert(m.weight_file_offset==4096&&m.image.bytes==8192&&reads-before==2);
  assert(((u8 *)role_va(m.image.physical))[4096]==0x5a);
  assert(!source_stream_image_acquire(&m)&&reads-before==2);
  assert(!source_image_drop(&m)&&!m.image_header.allocated&&!m.image_reader);
 }
 struct source_image input=base();input.disk_slot_valid=true;input.disk_slot=7;
 struct source_instance m={.input=&input,.binding_input=&input};
 assert(!source_stream_image_acquire_poll(&m)&&reads&&selected==7&&!m.image_held&&m.image_header_read);
 assert(source_stream_image_acquire_poll(&m)==1&&m.image_held);assert(!source_image_drop(&m));
 open_error=-EOPNOTSUPP;m=(struct source_instance){.input=&input,.binding_input=&input};
#else
 struct source_image input=base();input.disk_slot_valid=true;input.disk_slot=7;
 struct source_instance m={.input=&input,.binding_input=&input};
 assert(source_stream_image_acquire(&m)==-EOPNOTSUPP&&m.image_reader&&!m.descriptor_bound);
 assert(!source_image_drop(&m));
 open_error=-EOPNOTSUPP;m=(struct source_instance){.input=&input,.binding_input=&input};
#endif
 before=allocations;assert(source_stream_image_acquire(&m)==-EOPNOTSUPP);
 assert(!m.image_reader&&!m.image_streamed&&!m.image_held&&allocations==before);
 open_error=-EBUSY;assert(source_stream_image_acquire(&m)==-EBUSY&&!m.image_reader);open_error=0;
 corrupt=true;m=(struct source_instance){.input=&input,.binding_input=&input};
 assert(source_stream_image_acquire(&m)==-EINVAL&&m.image_reader&&m.image_header.allocated&&!m.image_held);
 corrupt=false;assert(!source_image_drop(&m));
 read_error=-EIO;m=(struct source_instance){.input=&input,.binding_input=&input};
 assert(source_stream_image_acquire(&m)==-EIO&&m.image_reader&&m.image_header.allocated&&!m.image_held);
 read_error=0;assert(!source_image_drop(&m));
 capacity-=4096;m=(struct source_instance){.input=&input,.binding_input=&input};
 assert(source_stream_image_acquire(&m)==-EINVAL&&m.image_reader&&!m.image.allocated);
 assert(!source_image_drop(&m));
 /* Actual v3 activation reads the directory before programs; pointers and
  * names belong to its own retained RAM object, not the bootstrap arrays. */
 runtime=true;capacity=version3.bytes;m=(struct source_instance){.input=&input,.binding_input=&input};
 before=reads;assert(!source_stream_image_acquire_poll(&m)&&reads-before==1&&!m.descriptor_bound);
 assert(!source_stream_image_acquire_poll(&m)&&reads-before==2&&m.descriptor_bound&&!m.image_held);
 assert(m.input==&m.runtime_image&&m.input->bytes==capacity&&m.input->key==1);
#ifndef MOS_NATIVE_RUNTIME_ONLY
 assert(m.input->tensors!=native_tensor_sources&&m.input->programs!=native_program_sources);
#else
 assert(!input.tensors&&!input.programs&&!input.bytes&&!input.key&&!input.hidden_size);
 assert(!m.input->directory_required&&m.input->tensors&&m.input->programs);
#endif
 assert(m.input->hidden_size==4&&m.input->layer_count==2&&m.input->batch==2&&m.input->rows==16);
 assert(!strcmp(m.input->name,"CPU-Qwen")&&!strcmp(m.input->programs[0].origin,"original/module.cubin"));
 u64 tables=m.descriptor.physical;assert(source_stream_image_acquire_poll(&m)==1&&reads-before==3&&m.image_held);
 m.pending=true;assert(source_image_drop(&m)==-EBUSY&&m.image_reader&&m.descriptor.allocated);m.pending=false;
 close_error=-EIO;assert(source_image_drop(&m)==-EIO&&m.image_reader&&m.image_header.allocated&&m.descriptor.allocated);
 close_error=0;retire_error=-EIO;assert(source_image_drop(&m)==-EIO&&!m.image_reader&&m.image_header.allocated&&m.descriptor.allocated);
 retire_error=0;assert(!source_image_drop(&m)&&!m.image.allocated&&!m.image_header.allocated&&m.descriptor.allocated);
 assert(m.input->tensors&&m.descriptor.physical==tables&&!strcmp(m.input->name,"CPU-Qwen"));
 assert(!strcmp(m.input->programs[0].origin,"original/module.cubin"));
 /* A structurally sound foreign model cannot reach program materialization
  * until the later owner-layout/both-family migration supports its ABI. */
 struct mos_native_descriptor_header *d=(void *)directory;u32 rows_capacity=d->rows;d->rows=8193;
 struct source_instance foreign={.input=&input,.binding_input=&input};
 assert(source_stream_image_acquire(&foreign)==-EOPNOTSUPP&&!foreign.descriptor_bound&&!foreign.image.allocated&&foreign.image_reader);
 d->rows=rows_capacity;
 /* Catalogue identity belongs to this actual input, not the bootstrap key. */
 d->key=3;foreign=(struct source_instance){.input=&input,.binding_input=&input};
 assert(!source_stream_image_acquire(&foreign)&&foreign.descriptor_bound&&foreign.input->key==3);
 assert(!strcmp(foreign.input->name,"CPU-Qwen")&&foreign.input->program_family==0);
 assert(!source_image_drop(&foreign));assert(!source_retire_object(&foreign.descriptor));
 d->key=2;foreign=(struct source_instance){.input=&input,.binding_input=&input};
 assert(source_stream_image_acquire(&foreign)==-EOPNOTSUPP&&!foreign.descriptor_bound&&!foreign.image.allocated);
 d->key=1;
 /* Correct geometry with a wrong semantic weight shape is rejected too. */
 struct mos_native_descriptor_tensor *t=(void *)(directory+d->tensors);u32 rows=t->rows,cols=t->columns;
 t->rows=cols;t->columns=rows;foreign=(struct source_instance){.input=&input,.binding_input=&input};
 assert(source_stream_image_acquire(&foreign)==-EINVAL&&!foreign.descriptor_bound&&!foreign.image.allocated);
 t->rows=rows;t->columns=cols;
 for(unsigned i=1;i<=allocations;i++)free(backings[i]);free(directory);return 0;
}
'''


class NativeStreamImage(unittest.TestCase):
    def test_actual_stream_acquire_works_for_both_families_without_boot_rebinding(self):
        self._stream_contract(False)

    def test_actual_stream_acquire_without_any_compiled_model_metadata(self):
        self._stream_contract(True)

    def _stream_contract(self, neutral):
        source=Path('serve/engine/native-owner.c').read_text()
        begin=source.index('static int source_stream_image_acquire_poll(')
        end=source.index('static int source_vllm_post',begin)
        drop=source.index('static int source_image_drop(')
        drop_end=source.index('/* The component input',drop)
        present=source.index('static int source_image_present(')
        present_end=source.index('static int source_program_load(',present)
        record=source[source.index('struct source_image {'):source.index('static int source_default_acquire(')]
        manifest,header=inputs()
        page,data,info=publication(manifest,header)
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            emit_header(manifest,root/'native-image-data.h')
            if neutral:
                binding(manifest,page[:HEADER.size],root/'native-image-data.h')
            (root/'source-record.h').write_text(record)
            bind=source[source.index('static int source_bind_image('):source.index('static int source_retire_object(',source.index('static int source_bind_image('))]
            post=source[source.index('static int source_load_post('):source.index('static int source_load_prepare(')]
            (root/'source-bootstrap.h').write_text(bind+post)
            capacities=source[source.index('#ifndef MOS_NATIVE_PROGRAM_FAMILY'):source.index('struct source_object {')]
            (root/'source-capacities.h').write_text(capacities)
            (root/'stream.h').write_text(source[begin:end])
            (root/'drop.h').write_text(source[drop:drop_end])
            (root/'present.h').write_text(source[present:present_end])
            (root/'legacy.bin').write_bytes(header.ljust(4096,b'\0'))
            (root/'page.bin').write_bytes(page)
            (root/'directory.bin').write_bytes(data.ljust((len(data)+511)&~511,b'\0'))
            (root/'check.c').write_text(CHECK)
            subprocess.run(['cc','-std=c11','-Wall','-Wextra','-Werror',
                '-Wno-misleading-indentation','-I.','-fsanitize=address,undefined',
                str(root/'check.c'),'-o',str(root/'check')],check=True)
            subprocess.run([str(root/'check'),str(root/'legacy.bin'),str(root/'page.bin'),
                            str(root/'directory.bin')],check=True)


if __name__=='__main__':unittest.main()
