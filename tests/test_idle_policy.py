"""Execute actual idle observation, HTTP dependencies, controls and owner posts."""
from pathlib import Path
import subprocess
import tempfile
import unittest


class IdlePolicy(unittest.TestCase):
    def test_actual_owner_parks_only_idle_instances_and_wakes_at_the_deadline(self):
        source=Path('os/server/http-owner.c').read_text()
        waiting=source[source.index('static void http_waiting_for('):source.index('/* These bytes are budget accounting,')]
        poll=source[source.index('static void poll_idle_models('):source.index('static void control(unsigned index)')]
        start=source.index('    static const char idle_path[]=')
        control=source[start:source.index('    /* POST /modelos/control/policy/INSTANCE/',start)]
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            (root/'actual.h').write_text(waiting+poll+'static void idle_control(unsigned index){char *head=clients[index].header;\n'+control+'}\n')
            (root/'check.c').write_text(r'''
#include <assert.h>
#include <errno.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include "serve/core/core.h"
#include "os/platform/objects.h"
#include "serve/core/instance-path.h"
static void *allocations[16];static u64 sizes[16],clock_ns;
static unsigned allocated,quiesces;static int alloc_error,quiesce_error;
static void *role_va(u64 physical){return (void *)(uintptr_t)physical;}
int mos_role_ram_alloc(u32 kind,u64 bytes,u64 alignment,struct mos_object_id *out){
 assert(kind==4&&alignment==64);if(alloc_error)return alloc_error;
 unsigned n=++allocated;assert(n<16);allocations[n]=calloc(1,bytes);assert(allocations[n]);sizes[n]=bytes;
 *out=(struct mos_object_id){.slot=n,.generation=1};return 0;
}
int mos_role_object_location(struct mos_object_id id,u64 *physical,u64 *bytes,u32 *tier){
 *physical=(u64)(uintptr_t)allocations[id.slot];*bytes=sizes[id.slot];*tier=0;return 0;
}
int mos_role_object_free(struct mos_object_id id){free(allocations[id.slot]);allocations[id.slot]=NULL;return 0;}
#include "os/engine/policy/idle-policy.h"
enum connection_phase {HEAD,BODY,PARSE,TOKENIZE,ADOPT,ADMIT,STREAM,RESPONSE,LOST};
struct owner_connection {bool used;enum connection_phase phase;unsigned have;u64 instance;char header[256];};
static struct owner_connection clients[12];static unsigned connections=12;
static bool control_failed,drain_requested,unload_requested,model_loading,park_requested,model_placing,copy_control_failed;
static bool placement,activation;
static struct mos_instance_info models[]={{11,1,1,0},{22,2,1,0}};
static u64 ktime_get_ns(void){return clock_ns;}
bool mos_instance_is_native(u64 id){return id==models[0].id||id==models[1].id;}
u64 mos_instance_default(void){return 11;}
u64 mos_engine_native_model_key(void){return 1;}
int mos_instance_next(u64 after,struct mos_instance_info *out){
 for(unsigned i=0;i<2;i++)if(models[i].id>after){*out=models[i];return 1;}return 0;
}
int mos_quiesce_for(u64 id){quiesces++;if(quiesce_error)return quiesce_error;
 for(unsigned i=0;i<2;i++)if(models[i].id==id){assert(models[i].state==1&&!models[i].live);models[i].state=3;return 0;}return -116;
}
static bool any_placement(void){return placement;}
static bool mos_copy_activation_pending(void){return activation;}
static unsigned response;
static void control_response(unsigned index,unsigned status,const char *body){(void)index;assert(body);response=status;}
static void control_stats(unsigned index,unsigned status){(void)index;response=status;}
#include "actual.h"
static void command(const char *path,unsigned status){snprintf(clients[11].header,sizeof(clients[11].header),"POST /modelos/control/idle/%s HTTP/1.1",path);idle_control(11);assert(response==status);}
int main(void){
 assert(!idle_policies&&mos_idle_wait_deadline(9000)==9000);
 clock_ns=1000;command("11/100",200);command("22/200",200);
 struct mos_idle_policy *a=mos_idle_find(11),*b=mos_idle_find(22);assert(a&&b&&a!=b);
 poll_idle_models(1050);assert(!quiesces&&a->deadline==1100&&b->deadline==1200&&mos_idle_wait_deadline(9000)==1100);
 clients[0]=(struct owner_connection){.used=true,.phase=HEAD}; /* empty keepalive */
 clients[1]=(struct owner_connection){.used=true,.phase=RESPONSE,.instance=11}; /* stats/control reply */
 clients[2]=(struct owner_connection){.used=true,.phase=BODY,.instance=22};
 poll_idle_models(1060);assert(a->idle_since==1000&&!b->deadline&&!b->observing);
 clients[3]=(struct owner_connection){.used=true,.phase=HEAD,.have=3};
 poll_idle_models(1110);assert(!quiesces&&!a->deadline&&a->idle_since==1000);
 clients[3].used=false;poll_idle_models(1130);
 assert(quiesces==1&&a->parks==1&&drain_requested&&park_requested&&models[0].state==3);
 assert(!a->deadline);poll_idle_models(1140);assert(quiesces==1); /* no second post */
 /* Existing lifecycle owner handles storage/fences. This policy cannot set Ready/Retained. */
 models[0].state=5;drain_requested=park_requested=false;poll_idle_models(1150);assert(!a->observing&&!a->deadline);
 models[0].state=1;clients[4]=(struct owner_connection){.used=true,.phase=PARSE,.instance=11};
 poll_idle_models(1200);assert(!a->deadline&&quiesces==1);
 clients[4].phase=STREAM;poll_idle_models(1300);assert(!a->deadline&&quiesces==1);
 clients[4].used=false;poll_idle_models(1400);assert(a->deadline==1500);
 /* Partially received unscoped body blocks all retirement without inventing per-model attribution. */
 clients[5]=(struct owner_connection){.used=true,.phase=BODY};u64 http[3];http_waiting_for(11,http);
 assert(http[0]==0&&http[1]==0&&http[2]==1);
 poll_idle_models(1510);assert(quiesces==1&&a->idle_since==1400);
 clients[5].used=false;placement=true;poll_idle_models(1511);assert(quiesces==1);
 placement=false;activation=true;poll_idle_models(1512);assert(quiesces==1);
 activation=false;quiesce_error=-EIO;poll_idle_models(1513);assert(quiesces==2&&a->status==-EIO&&!a->deadline);
 poll_idle_models(2000);assert(quiesces==2); /* failure visible, no busy error retry loop */
 command("11/0",200);assert(!a->after_ns&&!a->status&&mos_idle_wait_deadline(5000)==5000);
 command("999/100",404);command("11/18446744073709551616",400);command("11/-1",400);command("11/0x1",400);
 /* Busy admitted work is protected even without a corresponding connection. */
 clients[2].used=false;models[1].live=1;poll_idle_models(2100);assert(!b->deadline);
 models[1].live=0;poll_idle_models(2200);assert(b->deadline==2400);
 clock_ns=2300;command("22/18446744073709551615",200);poll_idle_models(2400);assert(b->deadline==~0ULL);
 command("22/0",200);assert(mos_idle_wait_deadline(9000)==9000);
 alloc_error=-ENOMEM;assert(mos_idle_configure(99,1,1)==-ENOMEM&&!mos_idle_find(99));
 /* Wake receipts cannot manufacture readiness while placement is pending. */
 mos_idle_wake_started(11,3000);assert(a->wake_posts==1&&a->wake_pending&&!a->wake_ready);
 models[0].state=6;poll_idle_models(3100);assert(a->wake_pending&&!a->wake_ready);
 models[0].state=1;poll_idle_models(3200);assert(!a->wake_pending&&a->wake_ready==3200);
 poll_idle_models(3300);assert(a->wake_ready==3200); /* first observation retained */
 mos_idle_wake_started(11,3400);assert(a->wake_posts==2&&!a->wake_ready);
 models[0].state=4;poll_idle_models(3500);assert(a->wake_pending&&!a->wake_ready);
 mos_idle_wake_started(999,1);mos_idle_wake_ready(999,1);assert(!mos_idle_find(999));
 models[0].state=1;mos_idle_wake_ready(11,3600);assert(!a->wake_pending&&a->wake_ready==3600);
 for(unsigned i=1;i<=allocated;i++)free(allocations[i]);return 0;
}
''')
            subprocess.run(['cc','-std=c11','-O1','-Wall','-Wextra','-Werror',
                '-Wno-misleading-indentation','-fsanitize=address,undefined','-I.',
                str(root/'check.c'),'-o',str(root/'check')],check=True)
            subprocess.run([str(root/'check')],check=True)


if __name__=='__main__':unittest.main()
