/* SPDX-License-Identifier: MIT */
/* Real control relocator: graph topology and all non-reference words survive. */
#include <assert.h>
#include <string.h>
#include "serve/offload/graph.h"
static struct mos_strata_qmd_source source[3];
static _Alignas(16) unsigned char output[1536],push_out[512];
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
 /* A four-word native tail is rebound independently of all model releases. */
 mos_u32 publication[104];memcpy(publication,inline_push,sizeof(inline_push));
 publication[99]=0x200426c0;publication[100]=2;publication[101]=0x0600fff0;
 publication[102]=233;publication[103]=0;
 assert(!mos_strata_graph_tail(publication,sizeof(publication),0x20600fff0ULL,233,0x4200800000ULL,push_out,sizeof(push_out)));
 assert(!memcmp(publication,push_out,400));assert(word(push_out+400)==0x42&&word(push_out+404)==0x800000);
 assert(!memcmp((unsigned char *)publication+408,push_out+408,8));
 publication[103]=4;
 assert(!mos_strata_graph_tail(publication,sizeof(publication),0x20600fff0ULL,233,0x4200800000ULL,push_out,sizeof(push_out)));
 assert(word(push_out+412)==4);publication[103]=0;
 for(unsigned scenario=0;scenario<8;scenario++) {
  memset(push_out,0xa5,sizeof(push_out));mos_u32 saved=publication[103];
  mos_u64 target=0x4200800000ULL,old=0x20600fff0ULL;unsigned capacity=sizeof(push_out),value=233;
  if(scenario==0)publication[103]=1U<<20; /* unsupported awaken */
  if(scenario==1)publication[103]=1U<<28; /* one word, not four */
  if(scenario==2)publication[103]=8; /* reduction, not a plain release */
  if(scenario==3)old+=16;
  if(scenario==4)value++;
  if(scenario==5)target++;
  if(scenario==6)target=1ULL<<57;
  if(scenario==7)capacity=sizeof(publication)-1;
  assert(mos_strata_graph_tail(publication,sizeof(publication),old,value,target,push_out,capacity)==(scenario==7?-28:-22));
  unchanged(push_out,sizeof(push_out));publication[103]=saved;
 }
 assert(mos_strata_graph_tail(publication,sizeof(publication),0x20600fff0ULL,233,0x4200800000ULL,publication,sizeof(publication))==-22);
 clean();
 mos_u32 work[]={0x200120ad,0x100,0x200426c0,2,0x0600fff0,233,4};
 struct mos_strata_push_source pubs[2]={{work,0x20600fff0ULL,sizeof(work),233},{work,0x20600fff0ULL,sizeof(work),233}};
 struct mos_strata_frame_source frame={source,pubs,3,2};
 _Alignas(16) unsigned char releases[64];struct mos_strata_graph_submission submissions[2];
 struct mos_strata_frame_target target={.qmds=output,.commands=push_out,.releases=releases,
  .qmd_va=0x4200000000ULL,.command_va=0x4200020000ULL,.release_va=0x4200030000ULL,
  .qmd_bytes=sizeof(output),.command_bytes=sizeof(push_out),.release_bytes=sizeof(releases),
  .channel=(struct mos_native_channel *)1,.submissions=submissions,.capacity=2};
 assert(!mos_strata_frame_prepare(&frame,&target));
 assert(word(push_out+4)==target.qmd_va>>8&&word(push_out+12)==target.release_va>>32&&word(push_out+16)==(mos_u32)target.release_va);
 assert(word(push_out+sizeof(work)+16)==(mos_u32)target.release_va+16&&word(push_out+24)==4);
 for(unsigned n=0;n<2;n++)assert(submissions[n].channel==target.channel&&submissions[n].push==target.command_va+n*sizeof(work)&&submissions[n].release==(void *)(releases+n*16)&&submissions[n].words==7&&submissions[n].value==233&&submissions[n].work==1);
 for(unsigned n=0;n<32;n++)assert(!releases[n]);
 for(unsigned scenario=0;scenario<4;scenario++) {
  clean();memset(releases,0xa5,sizeof(releases));memset(submissions,0xa5,sizeof(submissions));
  struct mos_strata_frame_target bad=target;
  if(scenario==0)bad.command_va=bad.qmd_va;
  if(scenario==1)bad.releases=bad.commands;
  if(scenario==2)bad.command_bytes=1;
  if(scenario==3)pubs[1].value++;
  assert(mos_strata_frame_prepare(&frame,&bad)==(scenario==2?-28:-22));
  unchanged(output,sizeof(output));unchanged(push_out,sizeof(push_out));unchanged(releases,sizeof(releases));unchanged((void *)submissions,sizeof(submissions));
  pubs[1].value=233;
 }
 /* MODEL release addresses and explicit GPU clears share one binding.
  * All physical write extents (4/8/16B) and opaque high bits survive. */
 clean();
 for(unsigned n=0;n<3;n++){source[n].words[9]&=~0x00010001U;source[n].words[10]&=~1U;}
 source[0].words[9]=(source[0].words[9]&~0x1fff1fffU)|3U|(5U<<16);
 source[0].words[10]=(source[0].words[10]&~0x1fffU)|1U;
 source[0].words[15]=0x06010000;source[0].words[16]=0xa0000002U;
 source[0].words[24]=0x06010008;source[0].words[25]=0xc0000002U;
 source[0].words[28]=0x06010010;source[0].words[29]=0xe0000002U;
 struct mos_strata_counter_binding counters[]={
  {0x206010000ULL,0x4200060000ULL,4,0},
  {0x206010008ULL,0x4200060010ULL,8,0},
  {0x206010010ULL,0x4200060020ULL,16,0}};
 mos_u32 private_push[112]={0x20042060,4,1,2,0x06010000,0x2002206c,1,0,0x206220c6,0,0x100};
 memcpy(private_push+11,source[0].words,384);
 memcpy(private_push+107,publication+99,20);private_push[111]=4;
 struct mos_strata_push_source private_pub={private_push,0x20600fff0ULL,sizeof(private_push),233};
 struct mos_strata_frame_source private_source={source,&private_pub,3,1};
 assert(!mos_strata_frame_prepare_counters(&private_source,&target,counters,3));
 assert(word(push_out+12)==0x42&&word(push_out+16)==0x60000&&word(push_out+28)==0);
 unsigned positions[]={15,24,28};
 for(unsigned k=0;k<3;k++)for(unsigned copy=0;copy<2;copy++){
  const unsigned char *q=copy?push_out+44:output;
  assert(word(q+positions[k]*4)==(mos_u32)counters[k].target);
  assert(word(q+(positions[k]+1)*4)==((source[0].words[positions[k]+1]&~0x1ffffffU)|(counters[k].target>>32)));
 }
 for(unsigned k=0;k<96;k++)if(k!=12&&k!=13&&k!=15&&k!=16&&k!=24&&k!=25&&k!=28&&k!=29)
  assert(word(output+k*4)==source[0].words[k]&&word(push_out+44+k*4)==source[0].words[k]);
 assert(word(push_out+432)==target.release_va>>32&&word(push_out+436)==(mos_u32)target.release_va);
 for(unsigned scenario=0;scenario<8;scenario++){
  struct mos_strata_counter_binding bad[3];memcpy(bad,counters,sizeof(bad));
  unsigned count=3;mos_u32 saved=private_push[1];
  memset(output,0xa5,sizeof(output));memset(push_out,0xa5,sizeof(push_out));
  memset(releases,0xa5,sizeof(releases));memset(submissions,0xa5,sizeof(submissions));
  if(scenario==0)count=0;
  if(scenario==1)count=2;
  if(scenario==2)bad[1].target=bad[0].target;
  if(scenario==3)bad[2].target=target.qmd_va;
  if(scenario==4)bad[2].bytes=4;
  if(scenario==5)bad[1].source=bad[0].source;
  if(scenario==6)private_push[1]=8; /* clear escapes the four-byte release */
  if(scenario==7)bad[2].source=bad[1].source+4; /* overlapping source extents */
  assert(mos_strata_frame_prepare_counters(&private_source,&target,bad,count)==-22);
  unchanged(output,sizeof(output));unchanged(push_out,sizeof(push_out));unchanged(releases,sizeof(releases));unchanged((void *)submissions,sizeof(submissions));
  private_push[1]=saved;
 }
 /* A Program keeps its original GPU tail when binding is prepended.
  * Source and destination may overlap in the reserved prefix area. */
 unsigned char commands[160];for(unsigned n=0;n<sizeof(commands);n++)commands[n]=n;
 unsigned char original[32];memcpy(original,commands+96,sizeof(original));
 mos_u32 bind[4]={0x20012000,0xcec0,0x20012077,0x1011},tail=7;
 memcpy(commands,bind,sizeof(bind));
 struct mos_strata_graph_submission program={.push=va+96,.words=8,.release=&tail,.value=7,.work=1};
 assert(!mos_program_prepend(&program,va,commands,sizeof(commands),commands,4));
 assert(program.push==va+80&&program.words==12&&program.release==&tail&&program.value==7&&tail==7);
 assert(!memcmp(commands+80,bind,sizeof(bind))&&!memcmp(commands+96,original,sizeof(original)));
 unsigned char saved[160];memcpy(saved,commands,sizeof(saved));
 struct mos_strata_graph_submission saved_program=program;
 assert(mos_program_prepend(&program,va,commands,sizeof(commands),commands,24)==-22);
 assert(!memcmp(commands,saved,sizeof(saved))&&!memcmp(&program,&saved_program,sizeof(program)));
 /* Exercise memmove in the real backing rather than a disjoint scratch. */
 program.push=va+96;program.words=8;
 assert(!mos_program_prepend(&program,va,commands,sizeof(commands),commands+64,6));
 assert(program.push==va+72&&program.words==14&&!memcmp(commands+96,original,sizeof(original)));
 return 0;
}
