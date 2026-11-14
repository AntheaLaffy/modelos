"""Actual routed readiness and parser defer text/admission until retained wake fences."""
from pathlib import Path
import subprocess
import tempfile
import unittest


class RequestActivation(unittest.TestCase):
    def test_actual_parser_preserves_arrival_and_body_while_native_instance_wakes(self):
        source=Path('serve/core/http-owner.c').read_text()
        begin=source.index('static int routed_request_ready(')
        end=source.index('static int admit(',begin)
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            (root/'request.h').write_text(source[begin:end])
            (root/'check.c').write_text(r'''
#include <assert.h>
#include <errno.h>
#include <stdbool.h>
#include <stdint.h>
#include <stddef.h>
#include <stdio.h>
#include <string.h>
#include "serve/core/core.h"
#include "serve/core/instance-control.h"
#define scnprintf snprintf
enum {PARSE,TOKENIZE,RESPONSE};
struct owner_connection {u64 instance,arrival;bool wake_requested,read_eof;int phase;u32 length,wire[8];char body[64];};
static struct owner_connection clients[2];
static bool control_failed,copy_control_failed,unload_requested,model_loading,drain_requested,model_placing;
static int text_connection=-1;static bool component_timers,text_started_busy;
static u64 text_started,profile_request_ns,flash_instance;
static bool flash_unload,flash_park_requested;
static unsigned activations,text_calls,replies;static int activate_status,last_status;
static bool initial_owned;
static bool mos_copy_activation_owns(u64 id){return initial_owned&&id==22;}
static struct mos_instance_info info[]={{11,1,5,0},{22,3,5,0}};
u64 mos_instance_default(void){return 11;}
int mos_instance_next(u64 after,struct mos_instance_info *out){
 for(unsigned i=0;i<2;i++)if(!after||info[i].id==after){
  unsigned next=after?i+1:0;if(next==2)return 0;*out=info[next];return 1;
 }
 return 0;
}
int mos_activate_for(u64 id){activations++;if(activate_status)return activate_status;
 for(unsigned i=0;i<2;i++)if(info[i].id==id){assert(info[i].state==5);info[i].state=6;return 0;}
 return -116;
}
static unsigned wake_receipts;
static void mos_idle_wake_started(u64 instance,u64 now){assert((instance==11||instance==22)&&now==1);wake_receipts++;}
static void mos_idle_wake_ready(u64 instance,u64 now){assert((instance==11||instance==22)&&now==1);}
static u64 ktime_get_ns(void){return 1;}
static bool any_flight(void){return false;}
static u64 flash_state(void){return 0;}
struct mos_text_model *mos_instance_text(u64 id){(void)id;return NULL;}
static int mos_owner_text_post_open_routed(void *text,const char *body,u32 length,u32 *wire,size_t bytes){
 (void)text;(void)wire;(void)bytes;assert(length==6&&!strcmp(body,"prompt"));text_calls++;return 0;
}
const char *mos_instance_model_name(u64 id){return id==22?"Qwen3-8B":"Qwen3-0.6B";}
static int mos_owner_text_post_open_named(const char *name,void *text,const char *body,u32 length,u32 *wire,size_t bytes){
 assert(!strcmp(name,"Qwen3-8B")||!strcmp(name,"Qwen3-0.6B"));
 return mos_owner_text_post_open_routed(text,body,length,wire,bytes);
}
static void control_response(unsigned index,unsigned status,const char *error){
 assert(strstr(error,"activation failed"));replies++;last_status=status;clients[index].phase=RESPONSE;
}
#include "request.h"
static struct owner_connection request(u64 id,bool wake){
 struct owner_connection c={.instance=id,.arrival=1234,.wake_requested=wake,.phase=PARSE,.length=6};
 strcpy(c.body,"prompt");return c;
}
int main(void){
 clients[0]=request(11,true);drain_requested=true;
 assert(!parse_body(0)&&clients[0].phase==PARSE&&model_placing&&activations==1&&!text_calls);
 assert(!parse_body(0)&&activations==1&&!text_calls&&wake_receipts==1);
 assert(clients[0].arrival==1234&&!strcmp(clients[0].body,"prompt"));
 /* Existing background placement owner observes the exact fence, then
  * reopens default admission. No text/model borrower existed before it. */
 info[0].state=1;model_placing=false;drain_requested=false;
 assert(!parse_body(0)&&text_calls==1&&clients[0].phase==TOKENIZE);
 assert(clients[0].arrival==1234&&!strcmp(clients[0].body,"prompt"));
 text_connection=-1;clients[1]=request(22,true);activate_status=-16;
 /* A Request arriving between the factory's initial park fence and its
  * terminal receipt must not wake its owned Retained Instance prematurely. */
 initial_owned=true;unsigned initial_activations=activations;
 assert(!parse_body(1)&&info[1].state==5&&clients[1].phase==PARSE&&text_calls==1);
 assert(activations==initial_activations&&clients[1].arrival==1234&&!strcmp(clients[1].body,"prompt"));
 initial_owned=false;
 assert(!parse_body(1)&&info[1].state==5&&clients[1].phase==PARSE&&text_calls==1);
 activate_status=0;assert(!parse_body(1)&&info[1].state==6&&clients[1].wake_requested&&text_calls==1);
 unsigned before=activations;assert(!parse_body(1)&&activations==before&&wake_receipts==2);
 /* Default controls do not borrow the private copy's readiness. */
 info[1].state=1;control_failed=true;drain_requested=true;
 assert(!parse_body(1)&&clients[1].phase==TOKENIZE&&text_calls==2);
 text_connection=-1;clients[0]=request(11,false);control_failed=false;
 assert(!parse_body(0)&&last_status==503&&replies==1&&text_calls==2);
 /* Parking/Drained copies wait without repeated activate or tokenize. */
 clients[1]=request(22,true);info[1].state=7;
 assert(!parse_body(1)&&clients[1].phase==PARSE&&activations==before);
 info[1].state=3;assert(!parse_body(1)&&activations==before);
 info[1].state=4;assert(!parse_body(1)&&clients[1].phase==RESPONSE&&replies==2);
 clients[1]=request(99,true);assert(!parse_body(1)&&replies==3&&text_calls==2);
 bool started=true;assert(mos_copy_request_ready(NULL,&started)==-22);
 return 0;
}
''')
            subprocess.run(['cc','-std=c11','-O1','-Wall','-Wextra','-Werror','-I.',
                '-fsanitize=address,undefined',str(root/'check.c'),'-o',str(root/'check')],check=True)
            subprocess.run([str(root/'check')],check=True)


if __name__=='__main__':unittest.main()
