/* SPDX-License-Identifier: MIT */
#include <assert.h>
#include <string.h>
#include "serve/core/instance-path.h"
#include "serve/core/instance-control.h"
static u64 state=3,live;static unsigned parks,polls;static int completed;
int mos_stats_for(u64 id,struct mos_accounting *out)
{assert(id==2);*out=(struct mos_accounting){.live=live};return 0;}
int mos_park_for(u64 id)
{assert(id==2&&state==3&&!live);parks++;state=7;return 0;}
int mos_placement_poll_for(u64 id)
{assert(id==2&&state==7);polls++;if(completed)state=5;return completed;}
int main(void)
{
 const char *tail=0;u64 id=0;
 assert(!mos_http_instance_id("3/wake",&tail,&id)&&id==3&&!strcmp(tail,"/wake"));
 assert(!mos_http_instance_id("18446744073709551615 HTTP/1.1",&tail,&id)&&id==~(u64)0&&*tail==' ');
 const char *bad[]={"0/park","-1/park","/park","18446744073709551616/wake","999999999999999999999999/park"};
 for(unsigned i=0;i<sizeof(bad)/sizeof(*bad);i++) {
  id=17;tail="sentinel";
  assert(mos_http_instance_id(bad[i],&tail,&id)==-22);
  assert(id==17&&!strcmp(tail,"sentinel"));
 }
 /* Idle quiesce skips state2: the first progress pass must post the Move
  * from Drained, retain it through a pending fence, then publish Retained. */
 struct mos_instance_info info={.id=2,.image=1,.state=3};
 assert(!mos_copy_park_progress(&info,false)&&!parks);
 live=1;assert(!mos_copy_park_progress(&info,true)&&!parks);
 live=0;assert(!mos_copy_park_progress(&info,true)&&parks==1&&state==7);
 info.state=state;
 assert(!mos_copy_park_progress(&info,true)&&polls==1&&state==7);
 completed=1;assert(!mos_copy_park_progress(&info,true)&&polls==2&&state==5);
 info.state=state;
 assert(!mos_copy_park_progress(&info,true)&&parks==1&&polls==2);
 return 0;
}
