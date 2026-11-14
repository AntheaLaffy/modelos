"""The actual provider load generation never aliases a reused VA lease."""
from pathlib import Path
import subprocess
import tempfile
import unittest


class NativeLoadIdentity(unittest.TestCase):
    def test_actual_load_post_rotates_identity_only_for_a_new_accepted_load(self):
        source=Path('serve/engine/native-owner.c').read_text()
        begin=source.index('static u64 source_storage_serial;')
        end=source.index('static int source_load_prepare(',begin)
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);(root/'actual.h').write_text(source[begin:end])
            (root/'check.c').write_text(r'''
#include <assert.h>
#include <errno.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>
#include "serve/core/core.h"
#define MOS_NATIVE_PROGRAM_FAMILY 0U
struct program {const char *role;};
struct source_image {u32 program_family,program_count;struct program *programs;bool directory_required;};
struct source_layout {bool valid;};
static int source_layout_derive(const struct source_image *p,struct source_layout *out){(void)p;(void)out;return 0;}
struct source_instance {bool live;u32 load_phase;u64 storage_owner,load_phase_at,va_lease;
 int training_programs,training_loss_programs;bool training_head_program,training_norm_program,training_down_program,training_silu_program,training_gate_up_program;};
static int bind_error;
static int source_lora_programs(const struct source_image *p){(void)p;return 0;}
static int source_loss_programs(const struct source_image *p){(void)p;return 0;}
static int source_bind_image(struct source_instance *m,const struct source_image *p){(void)m;(void)p;return bind_error;}
static int source_activation_error(const char *phase,unsigned line,int rc){(void)phase;(void)line;return rc;}
static u64 role_now_ns(void){return 1;}
#include "actual.h"
int main(void){
 struct source_image input={0};struct source_instance a={.va_lease=77},b={.va_lease=77};
 assert(!source_load_post(&a,&input)&&a.storage_owner==1&&a.load_phase==1);
 assert(source_load_post(&a,&input)==-EBUSY&&a.storage_owner==1&&source_storage_serial==1);
 a.live=true;assert(!source_load_post(&a,&input)&&a.storage_owner==1&&source_storage_serial==1);
 /* Successful unload zeroes the Model while deliberately retaining its VA
  * lease in the reuse pool. A later load gets a new logical generation. */
 memset(&a,0,sizeof(a));a.va_lease=77;
 assert(!source_load_post(&a,&input)&&a.storage_owner==2);
 assert(!source_load_post(&b,&input)&&b.storage_owner==3&&a.va_lease==b.va_lease);
 struct source_instance c={0};bind_error=-EIO;
 assert(source_load_post(&c,&input)==-EIO&&!c.storage_owner&&source_storage_serial==3);
 bind_error=0;source_storage_serial=~0ULL;
 assert(source_load_post(&c,&input)==-EOVERFLOW&&!c.storage_owner&&!c.load_phase);
 return 0;
}
''')
            subprocess.run(['cc','-std=c11','-O1','-Wall','-Wextra','-Werror',
                            '-fsanitize=address,undefined','-I.',str(root/'check.c'),'-o',str(root/'check')],check=True)
            subprocess.run([str(root/'check')],check=True)


if __name__=='__main__':unittest.main()
