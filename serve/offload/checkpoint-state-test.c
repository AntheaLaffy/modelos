/* SPDX-License-Identifier: MIT */
#include <assert.h>
#include "../../os/mem/state/checkpoint.h"
#include <stdint.h>
#include <stdio.h>
#include <string.h>
struct bank {
 uint32_t gdn[16],ple[9],tail[6],dead[2],position,pooled[18];
 unsigned char key[512],value[512],ks[16],vs[16];
 unsigned char draft_key[512],draft_value[512],draft_ks[16],draft_vs[16];
};
static void describe(struct bank *b,int *map,struct mos_checkpoint_layout *l,
 struct mos_checkpoint_qsa *q,struct mos_checkpoint_q8 *pos)
{
 *q=(struct mos_checkpoint_qsa){(uintptr_t)b->tail,(uintptr_t)b->dead,
  (uintptr_t)&b->position,(uintptr_t)b->pooled,8,9};
 *l=(struct mos_checkpoint_layout){.running={(uintptr_t)b->gdn,32,
  (uintptr_t)b->ple,sizeof(b->ple),2,1,2,4,q},.positional=pos,.positional_count=2};
 pos[0]=(struct mos_checkpoint_q8){(uintptr_t)b->key,(uintptr_t)b->value,
  (uintptr_t)b->ks,(uintptr_t)b->vs,(uintptr_t)b->pooled,map,4,4,2,1,64,2,4,9,0,0};
 pos[1]=(struct mos_checkpoint_q8){(uintptr_t)b->draft_key,(uintptr_t)b->draft_value,
  (uintptr_t)b->draft_ks,(uintptr_t)b->draft_vs,0,map,4,4,2,1,64,0,0,0,1,0};
}
static void save(const struct mos_checkpoint_region *p,unsigned n,unsigned char *image)
{for(unsigned i=0;i<n;i++)memcpy(image+p[i].offset,(void *)(uintptr_t)p[i].address,p[i].bytes);}
static void restore(const struct mos_checkpoint_region *p,unsigned n,const unsigned char *image)
{
 for(unsigned i=0;i<n;i++) {
  memcpy((void *)(uintptr_t)p[i].address,image+p[i].offset,p[i].bytes);
  if(p[i].mirror)memcpy((void *)(uintptr_t)p[i].mirror,image+p[i].offset,p[i].bytes);
 }
}
int main(void)
{
 struct bank a,b;
 unsigned char *raw=(void *)&a;
 for(unsigned i=0;i<sizeof(a);i++)raw[i]=(unsigned char)(i*17+3);
 memset(&b,0xa5,sizeof(b));
 int map[]={2,0,3,1},other[]={1,2,0,3};
 struct mos_checkpoint_layout source,target;
 struct mos_checkpoint_qsa qs,qt;
 struct mos_checkpoint_q8 ps[2],pt[2];
 describe(&a,map,&source,&qs,ps);describe(&b,other,&target,&qt,pt);
 struct mos_checkpoint_region saved[40],loaded[40];
 mos_mem_u32 ns=0,nt=0;mos_mem_u64 bytes=0,target_bytes=0;
 assert(!mos_checkpoint_state_plan(&source,5,saved,40,&ns,&bytes));
 assert(ns==30&&bytes==1728);
 assert(!mos_checkpoint_state_plan(&target,5,loaded,40,&nt,&target_bytes));
 assert(nt==22&&target_bytes==bytes);
 unsigned char image[1728],again[1728];
 save(saved,ns,image);restore(loaded,nt,image);save(loaded,nt,again);
 assert(!memcmp(image,again,sizeof(image)));
 assert(!memcmp(a.gdn,b.gdn,sizeof(a.gdn))&&!memcmp(a.ple,b.ple,sizeof(a.ple)));
 assert(b.pooled[2]==a.dead[0]&&b.pooled[3]==a.dead[1]);
 assert(b.pooled[4]==0xa5a5a5a5&&b.pooled[1]==a.pooled[1]);
 /* Different source/target physical pages, including draft K/V/scales. */
 for(unsigned logical=0;logical<3;logical++) {
  assert(!memcmp(a.key+map[logical]*128,b.key+other[logical]*128,128));
  assert(!memcmp(a.draft_value+map[logical]*128,b.draft_value+other[logical]*128,128));
  assert(!memcmp(a.draft_ks+map[logical]*4,b.draft_ks+other[logical]*4,4));
 }
 assert(b.key[3*128]==0xa5&&b.draft_vs[3*4]==0xa5);
 /* Query and every error leave the output arena and receipt unchanged. */
 memset(saved,0x5a,sizeof(saved));struct mos_checkpoint_region before[40];
 memcpy(before,saved,sizeof(saved));ns=77;bytes=88;
 source.positional_count=1;
 assert(mos_checkpoint_state_plan(&source,5,saved,40,&ns,&bytes)==-22);
 source.positional_count=2;
 assert(mos_checkpoint_state_plan(&source,5,saved,29,&ns,&bytes)==-28);
 mos_mem_u64 original=ps[1].key;ps[1].key=ps[0].key;
 assert(mos_checkpoint_state_plan(&source,5,saved,40,&ns,&bytes)==-22);ps[1].key=original;
 ps[0].pooled+=4;
 assert(mos_checkpoint_state_plan(&source,5,saved,40,&ns,&bytes)==-22);ps[0].pooled-=4;
 map[1]=map[0];
 assert(mos_checkpoint_state_plan(&source,5,saved,40,&ns,&bytes)==-22);map[1]=0;
 assert(mos_checkpoint_state_plan(&source,5,saved,40,(void *)&ps[1].key,&bytes)==-22);
 assert(ps[1].key==original&&ns==77&&bytes==88&&!memcmp(saved,before,sizeof(saved)));
 assert(mos_checkpoint_state_plan(&source,5,(void *)&source,40,&ns,&bytes)==-22);
 assert(!mos_checkpoint_state_plan(&source,5,NULL,0,&ns,&bytes)&&ns==30&&bytes==1728);
 source.positional_count=0;
 assert(!mos_checkpoint_state_plan(&source,0,saved,40,&ns,&bytes)&&ns==5&&bytes==136);
 assert(saved[3].mirror==(uintptr_t)a.pooled);
 assert(mos_checkpoint_state_plan(&source,5,saved,40,&ns,&bytes)==-22);
 puts("PASS complete checkpoint: main/draft paged Q8 + running state, cross-map roundtrip, mirror, atomic validation; CPU only");
 return 0;
}
