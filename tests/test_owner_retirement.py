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
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            (root/'actual.h').write_text(destroy+post)
            (root/'check.c').write_text(r'''
#include <assert.h>
#include <errno.h>
#include <stdbool.h>
#include <stdio.h>
#include "serve/core/core.h"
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
#include "actual.h"
static void reset(void){
 count=3;for(unsigned i=0;i<3;i++)models[i]=(struct mos_instance_info){.id=3-i,.image=1,.state=1};
 step_cursor=3;posts=0;destroy_error=next_error=post_error=0;
}
int main(void){
 /* Reproduce r4 without cleanup: exact strict iterator rejects dead cursor. */
 reset();assert(!mos_instance_destroy(3));assert(post_step()==-ESTALE&&!posts);
 reset();assert(!owner_instance_destroy(3)&&!step_cursor);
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
