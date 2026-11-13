"""Actual HTTP scheduler cursors are retired with their registry Instance."""
from pathlib import Path
import subprocess
import tempfile
import unittest


class OwnerRetirement(unittest.TestCase):
    def test_actual_destroy_and_post_keep_rotation_on_live_instances(self):
        source=Path('serve/core/http-owner.c').read_text()
        destroy=source[source.index('static int owner_instance_destroy('):source.index('static bool native_copy_info(')]
        post=source[source.index('static int post_step('):source.index('static void restart_client(')]
        start=source.index('    static const char copy_path[]=')
        control=source[start:source.index('    static const char idle_path[]=',start)]
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            (root/'actual.h').write_text(destroy+post+'static void copy_control(unsigned index){char *head=clients[index].header;\n'+control+'}\n')
            (root/'check.c').write_text(r'''
#include <assert.h>
#include <errno.h>
#include <stdbool.h>
#include <stdio.h>
#include "serve/core/core.h"
#include "serve/core/instance-path.h"
#include <string.h>
#define pr_err(...) ((void)0)
static u64 step_cursor;
static struct mos_instance_info models[4];static unsigned count,posts;
static int destroy_error,next_error,post_error;
/* Same cursor contract as registry.rs: find(after)?.next, includingESTALE. */
int mos_instance_next(u64 after,struct mos_instance_info *out){
 if(next_error)return next_error;
 unsigned at=0;
 if(after){for(;at<count;at++)if(models[at].id==after)break;if(at==count)return -ESTALE;at++;}
 if(at==count)return 0;*out=models[at];return 1;
}
int mos_instance_destroy(u64 id){
 if(destroy_error)return destroy_error;
 unsigned at=0;for(;at<count;at++)if(models[at].id==id)break;
 if(at==count)return -ESTALE;
 for(unsigned i=at;i+1<count;i++)models[i]=models[i+1];count--;return 0;
}
static bool channel_free(u64 id){(void)id;return true;}
static int post_instance(u64 id){assert(id);posts++;return post_error?post_error:1;}
static struct {char header[256];}clients[1];static unsigned response;
static bool native_copy_info(u64 id,struct mos_instance_info *out){for(unsigned i=0;i<count;i++)if(models[i].id==id){*out=models[i];return true;}return false;}
int mos_quiesce_for(u64 id){(void)id;return 0;}
int mos_activate_for(u64 id){(void)id;return 0;}
int mos_stop_for(u64 id){for(unsigned i=0;i<count;i++)if(models[i].id==id){models[i].state=0;return 0;}return -ESTALE;}
static void control_response(unsigned i,unsigned status,const char *body){(void)i;(void)body;response=status;}
static void control_stats(unsigned i,unsigned status){(void)i;response=status;}
static bool initial_owned;
static bool mos_copy_activation_owns(u64 id){return initial_owned&&id==3;}
static void poll_native_copies(void){}
#include "actual.h"
static void reset(void){
 count=3;for(unsigned i=0;i<3;i++)models[i]=(struct mos_instance_info){.id=3-i,.image=1,.state=1};
 step_cursor=3;posts=0;destroy_error=next_error=post_error=0;
}
int main(void){
 /* Reproduce r4 without cleanup: exact strict iterator rejects dead cursor. */
 reset();assert(!mos_instance_destroy(3));assert(post_step()==-ESTALE&&!posts);
 reset();models[0].state=5;
 strcpy(clients[0].header,"POST /modelos/control/copies/3/unload HTTP/1.1");
 initial_owned=true;copy_control(0);assert(response==409&&step_cursor==3&&count==3);
 initial_owned=false;copy_control(0);assert(response==202&&!step_cursor&&count==2);
 assert(post_step()==2&&posts==2&&step_cursor&&step_cursor!=3);
 /* Failed teardown retains the entry, cursor and subsequent scheduler use. */
 reset();destroy_error=-EIO;assert(owner_instance_destroy(3)==-EIO&&step_cursor==3&&count==3);
 destroy_error=0;assert(post_step()==3&&posts==3);
 /* Retiring another model does not reset a valid rotation cursor. */
 reset();assert(!owner_instance_destroy(2)&&step_cursor==3);assert(post_step()==2&&posts==2);
 /* Last entry removal and newly admitted non-reused identities stay usable. */
 count=1;models[0]=(struct mos_instance_info){.id=8,.state=1};step_cursor=8;posts=0;
 assert(!owner_instance_destroy(8)&&!step_cursor&&!count);assert(!post_step()&&!posts);
 models[0]=(struct mos_instance_info){.id=9,.state=1};count=1;
 assert(post_step()==1&&posts==1&&step_cursor==9);
 /* The fix never hides unrelated registry/submit failures. */
 next_error=-EIO;assert(post_step()==-EIO);next_error=0;post_error=-ESTALE;
 assert(post_step()==-ESTALE);
 return 0;
}
''')
            subprocess.run(['cc','-std=c11','-O1','-Wall','-Wextra','-Werror',
                '-Wno-misleading-indentation','-fsanitize=address,undefined','-I.',
                str(root/'check.c'),'-o',str(root/'check')],check=True)
            subprocess.run([str(root/'check')],check=True)


if __name__=='__main__':unittest.main()
