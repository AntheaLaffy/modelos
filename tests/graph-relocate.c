/* SPDX-License-Identifier: MIT */
/* Real control relocator: graph topology and all non-reference words survive. */
#include <assert.h>
#include <string.h>
#include "serve/offload/graph.h"
static struct mos_strata_qmd_source source[3];
static unsigned char output[1536],push_out[512];
static void clean(void)
{
 for(unsigned n=0;n<3;n++){
  source[n].address=0x10000+n*512;
  for(unsigned k=0;k<96;k++)source[n].words[k]=0x41700000+n*256+k;
  source[n].words[14]=(source[n].words[14]&~(15U<<20))|(5U<<20);
  source[n].words[10]&=~((1U<<16)|(1U<<24));
 }
 source[0].words[10]|=(1U<<16)|(1U<<24);
 source[0].words[12]=source[1].address>>8;source[0].words[13]=source[2].address>>8;
 source[1].words[10]|=1U<<16;source[1].words[12]=source[2].address>>8;
 /* Disabled pointer fields and unrelated data can look like old addresses. */
 source[2].words[12]=source[0].address>>8;source[2].words[32]=source[0].address;
 memset(output,0xa5,sizeof(output));memset(push_out,0xa5,sizeof(push_out));
}
static mos_u32 word(const unsigned char *p){mos_u32 v;memcpy(&v,p,4);return v;}
static void unchanged(const unsigned char *p,unsigned count)
{for(unsigned i=0;i<count;i++)assert(p[i]==0xa5);}
int main(void)
{
 clean();mos_u64 va=0x4200000000ULL;
 assert(!mos_strata_graph_qmds(source,3,va,output,sizeof(output)));
 for(unsigned n=0;n<3;n++){
  for(unsigned k=0;k<96;k++){
   mos_u32 expected=source[n].words[k];
   if((k==12||k==13)&&(source[n].words[10]&(1U<<(16+(k-12)*8)))){
    unsigned to=(source[n].words[k]*256-source[0].address)/512;
    expected=(va+to*512)>>8;
   }
   assert(word(output+n*512+k*4)==expected);
  }
  for(unsigned k=384;k<512;k++)assert(output[n*512+k]==0);
 }
 mos_u32 push[]={0,0x200120ad,0x100,0x200140ad,0x104,0x60032600,0x206220c6,0x100,0x104};
 assert(!mos_strata_graph_push(source,3,va,push,sizeof(push),push_out,sizeof(push_out)));
 assert(word(push_out+8)==va>>8);
 for(unsigned n=0;n<sizeof(push)/4;n++)if(n!=2)assert(word(push_out+n*4)==push[n]);
 mos_u32 inline_push[99]={0x206220c6,0,0x102};
 memcpy(inline_push+3,source[1].words,384);
 assert(!mos_strata_graph_push(source,3,va,inline_push,sizeof(inline_push),push_out,sizeof(push_out)));
 assert(word(push_out+8)==(va+512)>>8&&word(push_out+12+48)==(va+1024)>>8);
 for(unsigned k=0;k<96;k++)if(k!=12)assert(word(push_out+12+k*4)==source[1].words[k]);
 mos_u32 nonincrement[]={0x600220ad,0x100,0x104};
 assert(!mos_strata_graph_push(source,3,va,nonincrement,sizeof(nonincrement),push_out,sizeof(push_out)));
 assert(word(push_out+4)==va>>8&&word(push_out+8)==(va+1024)>>8);
 for(unsigned scenario=0;scenario<6;scenario++){
  clean();int rc;
  if(scenario==0)source[0].words[12]=0x777;
  if(scenario==1)source[1].address=source[0].address;
  if(scenario==2)source[0].words[14]&=~(15U<<20);
  rc=mos_strata_graph_qmds(source,3,scenario==3?(1ULL<<40)-512:va,
       scenario==5?(void *)source:output,scenario==4?sizeof(output)-1:sizeof(output));
  assert(rc==(scenario==4?-28:-22));unchanged(output,sizeof(output));
 }
 for(unsigned scenario=0;scenario<5;scenario++){
  clean();mos_u32 bad[4]={0x200120ad,0x777,0,0};unsigned bytes=8;
  if(scenario==1){bad[0]=0x200220ad;bytes=4;}
  if(scenario==2)bad[0]=0x40000000;
  if(scenario==3){bad[0]=0x810020ad;bytes=4;} /* immediate PCAS cannot hold this high VA */
  if(scenario==4){bad[0]=0x200120c6;bytes=8;} /* untyped split inline address */
  assert(mos_strata_graph_push(source,3,va,bad,bytes,push_out,sizeof(push_out))==-22);
  unchanged(push_out,sizeof(push_out));
 }
 clean();inline_push[3]^=1;
 assert(mos_strata_graph_push(source,3,va,inline_push,sizeof(inline_push),push_out,sizeof(push_out))==-22);
 unchanged(push_out,sizeof(push_out));
 assert(mos_strata_graph_push(source,3,va,push,sizeof(push),push,sizeof(push))==-22);
 return 0;
}
