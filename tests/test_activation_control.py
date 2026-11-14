"""Actual owner operation state survives disconnects, failures and subsequent loads."""
from pathlib import Path
import subprocess
import tempfile
import unittest


class ActivationControl(unittest.TestCase):
    def test_actual_operation_receipts_adopt_only_ready_contexts(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            (root/'check.c').write_text(r'''
#include <assert.h>
#include <errno.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "serve/core/core.h"
#include "serve/platform/objects.h"
static int post_status,poll_status,adopt_status,quiesce_status,park_status,placement_status;
static bool placement_ready;static u64 states[64];static unsigned parks,placement_polls;
static unsigned polls,adopts,posted,freed;
static u32 selected_slot;
static u64 clock_ns,instance_next=10;
static struct engine_instance *last_context;
static void *allocations[32];static size_t sizes[32];static unsigned allocation_count;
static u64 ktime_get_ns(void){return ++clock_ns;}
static void *role_va(u64 physical){return (void *)(uintptr_t)physical;}
int mos_role_ram_alloc(u32 kind,u64 bytes,u64 alignment,struct mos_object_id *out){
 (void)kind;(void)alignment;unsigned i=++allocation_count;assert(i<32);
 allocations[i]=calloc(1,bytes);assert(allocations[i]);sizes[i]=bytes;
 *out=(struct mos_object_id){.slot=i,.generation=1};return 0;
}
int mos_role_object_location(struct mos_object_id id,u64 *physical,u64 *bytes,u32 *tier){
 *physical=(u64)(uintptr_t)allocations[id.slot];*bytes=sizes[id.slot];*tier=0;return 0;
}
int mos_role_object_free(struct mos_object_id id){free(allocations[id.slot]);allocations[id.slot]=NULL;freed++;return 0;}
int mos_engine_native_copy_post(struct engine_instance **out){
 *out=(struct engine_instance *)(uintptr_t)(0x10000+ ++posted*4096);last_context=*out;return post_status;
}
int mos_engine_native_copy_from_post(u32 slot,struct engine_instance **out){selected_slot=slot;return mos_engine_native_copy_post(out);}
int mos_engine_image_poll(struct engine_instance *context){assert(context==last_context);polls++;return poll_status;}
static u64 prepared_image=3;
u64 mos_engine_native_model_key(void){return 1;}
u64 mos_engine_instance_image(struct engine_instance *context){assert(context==last_context);return prepared_image;}
int mos_instance_adopt(u64 image,struct engine_instance *context,u32 policy,u64 *out){
 assert(image==prepared_image&&context==last_context&&policy==0&&poll_status==1);adopts++;
 if(adopt_status)return adopt_status;*out=++instance_next;states[*out]=1;return 0;
}
int mos_instance_next(u64 after,struct mos_instance_info *out){
 for(u64 id=after+1;id<=instance_next;id++)if(states[id]){*out=(struct mos_instance_info){.id=id,.image=3,.state=states[id]};return 1;}return 0;
}
int mos_stats_for(u64 id,struct mos_accounting *out){assert(id<=instance_next);memset(out,0,sizeof(*out));return 0;}
int mos_quiesce_for(u64 id){if(quiesce_status)return quiesce_status;assert(states[id]==1);states[id]=3;return 0;}
int mos_park_for(u64 id){parks++;if(park_status)return park_status;assert(states[id]==3);states[id]=7;return 0;}
int mos_placement_poll_for(u64 id){placement_polls++;assert(states[id]==7);
 if(placement_status){states[id]=4;return placement_status;}
 if(!placement_ready)return 0;states[id]=5;return 1;
}
#include "serve/core/activation-control.h"
int main(void){
 struct mos_copy_activation *a=NULL,*b=NULL;
 assert(!mos_copy_activation_pending()&&!mos_copy_activation_find(1));
 assert(!mos_copy_activation_post(&a)&&a->id==1&&!a->done&&a->instance==0);
 assert(a->context&&mos_copy_activation_pending()&&polls==0&&adopts==0);
 assert(mos_copy_activation_post(&b)==-EBUSY&&!b);
 /* No connection participates: receipt and pending state outlive submission. */
 mos_copy_activation_progress();assert(polls==1&&!a->done&&adopts==0);
 poll_status=1;mos_copy_activation_progress();
 assert(a->done&&!a->status&&a->instance==11&&!a->context&&a->finished>a->started);
 assert(!mos_copy_activation_pending()&&mos_copy_activation_find(1)==a);
 assert(!mos_copy_activation_post(&b)&&b->id==2&&mos_copy_activation_find(1)==a);
 /* Device failure retains the exact context, and cannot publish an Instance. */
 poll_status=-EIO;mos_copy_activation_progress();
 assert(b->done&&b->status==-EIO&&b->context==last_context&&!b->instance&&adopts==1);
 assert(!mos_copy_activation_pending()&&!freed);
 struct mos_copy_activation *failed=b;
 post_status=-ENOMEM;assert(mos_copy_activation_post(&b)==-ENOMEM);
 assert(b->id==3&&b->done&&b->status==-ENOMEM&&mos_copy_activation_find(2)==failed);
 post_status=0;poll_status=1;adopt_status=-ENOSPC;assert(!mos_copy_activation_post(&b));
 mos_copy_activation_progress();assert(b->id==4&&b->done&&b->status==-ENOSPC&&b->context&&!b->instance);
 assert(!mos_copy_activation_find(99)&&mos_copy_activation_post(NULL)==-EINVAL);
 /* Explicit source is retained in the operation and forwarded unchanged. */
 adopt_status=0;assert(!mos_copy_activation_post_source(6,&b)&&b->source==6&&selected_slot==5);
 mos_copy_activation_progress();assert(b->done&&!b->status&&b->instance==12);
 assert(mos_copy_activation_post_source((1ULL<<32)+1,&b)==-EINVAL&&!b);
 /* Retained creation stays pending through registered quiesce/copy/MMU
  * retirement; it never re-polls an adopted NULL engine pointer. */
 struct mos_copy_activation *retained=NULL;adopt_status=0;
 assert(!mos_copy_activation_post_retained(0,&retained)&&retained->target_retained);
 assert(!retained->instance&&!mos_copy_activation_owns(0));
 mos_copy_activation_progress();u64 id=retained->instance;
 assert(id==13&&!retained->context&&!retained->done&&states[id]==3&&mos_copy_activation_owns(id));
 unsigned image_polls=polls;
 assert(mos_copy_activation_post(&b)==-EBUSY&&!b);
 mos_copy_activation_progress();assert(states[id]==7&&!retained->done&&parks==1);
 mos_copy_activation_progress();assert(states[id]==7&&!retained->done&&placement_polls==1);
 placement_ready=true;mos_copy_activation_progress();assert(states[id]==5&&!retained->done);
 mos_copy_activation_progress();assert(retained->done&&!retained->status&&!mos_copy_activation_pending());
 assert(!mos_copy_activation_owns(id)&&polls==image_polls&&parks==1);
 /* Failed initial quiesce retains the adopted Instance identity, rather
  * than freeing registry-owned or uncertain hardware resources. */
 quiesce_status=-EIO;
 assert(!mos_copy_activation_post_retained(6,&b)&&b->source==6&&selected_slot==5);
 mos_copy_activation_progress();assert(b->done&&b->status==-EIO&&b->instance==14&&!b->context&&states[14]==1);
 assert(mos_copy_activation_find(retained->id)==retained&&!freed);
 quiesce_status=0;placement_status=-EIO;
 prepared_image=9;
 assert(!mos_copy_activation_post_retained(0,&b));mos_copy_activation_progress();
 assert(b->image==9&&retained->image==3&&a->image==3);
 id=b->instance;mos_copy_activation_progress();assert(states[id]==7);
 mos_copy_activation_progress();assert(b->done&&b->status==-EIO&&b->instance==id&&states[id]==4&&!b->context&&!freed);
 /* Exhaustion never wraps/reuses an operation identity. */
 copy_activation_next=~0ULL;b=(void *)1;
 assert(mos_copy_activation_post(&b)==-EOVERFLOW&&!b);
 for(unsigned i=1;i<=allocation_count;i++)free(allocations[i]);
 return 0;
}
''')
            subprocess.run(['cc','-std=c11','-Wall','-Wextra','-Werror',
                '-Wno-misleading-indentation','-fsanitize=address,undefined',
                '-I.',str(root/'check.c'),'-o',str(root/'check')],check=True)
            subprocess.run([str(root/'check')],check=True)


if __name__=='__main__':unittest.main()
