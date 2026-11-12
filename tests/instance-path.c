/* SPDX-License-Identifier: MIT */
#include <assert.h>
#include <string.h>
#include "serve/core/instance-path.h"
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
 return 0;
}
