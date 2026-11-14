"""Actual posted text Op owns the admitted name through its CPU fence."""
from pathlib import Path
import subprocess
import tempfile
import unittest


class NativeTextBinding(unittest.TestCase):
    def test_actual_text_call_copies_the_instance_name_before_cpu_dispatch(self):
        source=Path('serve/platform/text.c').read_text()
        actual=source[source.index('struct text_call {'):]
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);(root/'actual.h').write_text(actual)
            (root/'check.c').write_text(r'''
#include <assert.h>
#include <errno.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "serve/cpu-text/bridge.h"
typedef unsigned long long u64;typedef uint32_t mos_u32;
static int (*work)(void *,mos_u32);static void *argument;static bool ready;
static const char *expected;static int rejected_post;
static u64 role_now_ns(void){return 1;}
#define role_panic(...) abort()
#define ARRAY_SIZE(a) (sizeof(a)/sizeof((a)[0]))
const char *mos_engine_native_model_name(void){return "Qwen3-0.6B";}
static int mos_offload_coordinator_post(int (*fn)(void *,mos_u32),void *p,u64 *ticket){
 if(rejected_post)return rejected_post;work=fn;argument=p;*ticket=77;return 0;
}
static int mos_offload_coordinator_poll(u64 ticket){assert(ticket==77);if(!ready)return 0;assert(!work(argument,0));return 1;}
int mos_text_http_image(const void *body,size_t n,const char *name){
 (void)body;assert(n==6&&!strcmp(name,expected));return 1;
}
int mos_text_http_prepare(const void *body,size_t n,void *out,size_t cap){
 (void)out;assert(n==6&&cap==16&&!memcmp(body,"prompt",6));return 16;
}
int mos_text_model_http_prepare(struct mos_text_model *m,const void *body,size_t n,void *out,size_t cap){
 (void)m;(void)body;(void)n;(void)out;(void)cap;abort();
}
#include "actual.h"
int main(void){
 char name[256]="Qwen3-8B",output[16];expected="Qwen3-8B";
 assert(!mos_owner_text_post_open_named(name,NULL,"prompt",6,output,sizeof(output)));
 memset(name,'X',sizeof(name));name[255]=0; /* input may be retired now */
 assert(mos_owner_text_post_open_named("other",NULL,"prompt",6,output,16)==-EBUSY);
 int bytes=-1;assert(!mos_owner_text_poll_open(&bytes)&&bytes==-1);
 ready=true;assert(mos_owner_text_poll_open(&bytes)&&bytes==16);
 assert(!mos_owner_text_poll_open(&bytes));
 ready=false;expected="Qwen3-0.6B";
 assert(!mos_owner_text_post_open_routed(NULL,"prompt",6,output,16));
 ready=true;assert(mos_owner_text_poll_open(&bytes)&&bytes==16);
 assert(mos_owner_text_post_open_named(NULL,NULL,"prompt",6,output,16)==-EINVAL);
 char too_long[257];memset(too_long,'x',256);too_long[256]=0;
 assert(mos_owner_text_post_open_named(too_long,NULL,"prompt",6,output,16)==-EINVAL&&!pending);
 rejected_post=-EIO;assert(mos_owner_text_post_open_named(expected,NULL,"prompt",6,output,16)==-EIO&&!pending);
 rejected_post=0;assert(!mos_owner_text_post_open_named(expected,NULL,"prompt",6,output,16));
 assert(mos_owner_text_poll_open(&bytes)&&bytes==16);
 return 0;
}
''')
            subprocess.run(['cc','-std=c11','-O1','-Wall','-Wextra','-Werror',
                '-ffunction-sections','-fdata-sections','-Wl,--gc-sections',
                '-Wno-misleading-indentation','-fsanitize=address,undefined',
                '-I.',str(root/'check.c'),'-o',str(root/'check')],check=True)
            subprocess.run([str(root/'check')],check=True)


if __name__=='__main__':unittest.main()
