// SPDX-License-Identifier: MIT
// Identical request/page ownership and validation code on Linux and ModelOS.
#include "batch-protocol.h"
#ifndef DB_POOL
#define DB_POOL (DB_SLOTS*DB_CONTEXT)
#endif
#define DB_SCRATCH (0x10000000ULL+2ULL*28*DB_POOL*8*128*2)
static unsigned db_free[DB_POOL],db_owner[DB_POOL],db_available,db_pages[DB_SLOTS],db_expected[DB_SLOTS],db_req[DB_SLOTS];
static unsigned db_ids[DB_SLOTS][DB_OUTPUT],db_count[DB_SLOTS],db_states[DB_SLOTS],db_serial=1;
static char db_line[2304];
static unsigned db_read(volatile unsigned *p){unsigned v=*p;__sync_synchronize();return v;}
static void db_write(volatile unsigned *p,unsigned v){__sync_synchronize();*p=v;}
static void db_initialize(volatile unsigned *q){
 db_available=DB_POOL;for(unsigned i=0;i<DB_POOL;i++){db_free[i]=(i*173+11)%DB_POOL;db_owner[i]=0;}
 for(unsigned i=0;i<DB_WORDS;i++)q[i]=0;
 q[2]=DB_SLOTS;q[3]=DB_POOL;
}
// Generic request API: expected IDs are used only by the fixture wrapper below.
static int db_submit(volatile unsigned *q,unsigned slot,const unsigned *input,unsigned inputs,unsigned outputs){
 if(slot>=DB_SLOTS||!inputs||inputs>DB_CONTEXT||!outputs||outputs>DB_OUTPUT||inputs+outputs>DB_CONTEXT)return 1;
 volatile unsigned *d=q+DB_HEADER+slot*DB_DESC;unsigned pages=inputs+outputs;
 if(db_pages[slot]||db_available<pages||db_read(d+DB_STATE)!=DB_FREE)return 1;
 unsigned request=++db_serial;db_req[slot]=request;db_pages[slot]=pages;
 d[DB_INPUTS]=inputs;d[DB_BUDGET]=outputs;d[DB_CANCEL]=d[DB_PRODUCED]=d[DB_PROGRESS]=0;d[DB_ID]=request;
 for(unsigned i=0;i<inputs;i++)d[DB_TOKENS+i]=input[i];
 for(unsigned i=0;i<DB_OUTPUT;i++)d[DB_IDS+i]=0xffffffffU;
 for(unsigned i=0;i<pages;i++){unsigned page=db_free[--db_available];if(db_owner[page])return 2;db_owner[page]=request;d[DB_PAGES+i]=page;}
 db_write(d+DB_STATE,DB_NEW);return 0;
}
static int db_cancel(volatile unsigned *q,unsigned slot,unsigned request){
 if(slot>=DB_SLOTS||!db_pages[slot]||db_req[slot]!=request)return 1;
 volatile unsigned *d=q+DB_HEADER+slot*DB_DESC;unsigned s=db_read(d+DB_STATE);
 if(db_read(d+DB_ID)!=request)return 1;
 if(s!=DB_NEW&&s!=DB_RUNNING)return 1;
 db_write(d+DB_CANCEL,1);return 0;
}
static int db_reclaim(volatile unsigned *q,unsigned slot,unsigned request){
 if(slot>=DB_SLOTS||!db_pages[slot]||db_req[slot]!=request)return 1;
 volatile unsigned *d=q+DB_HEADER+slot*DB_DESC;unsigned s=db_read(d+DB_STATE);
 if(db_read(d+DB_ID)!=request)return 1;
 if(s!=DB_DONE&&s!=DB_CANCELLED)return 1;
 for(unsigned i=0;i<db_pages[slot];i++){unsigned p=d[DB_PAGES+i];if(p>=DB_POOL||db_owner[p]!=db_req[slot])return 5;db_owner[p]=0;db_free[db_available++]=p;}
 db_pages[slot]=0;db_write(d+DB_STATE,DB_FREE);return 0;
}
static int db_admit(volatile unsigned *q,unsigned slot,unsigned which){
 db_expected[slot]=which;const struct db_case *test=db_cases+which;
 return db_submit(q,slot,test->input,test->inputs,test->outputs);
}
static int db_collect(volatile unsigned *q,unsigned slot){
 volatile unsigned *d=q+DB_HEADER+slot*DB_DESC;unsigned state=db_read(d+DB_STATE),n=db_read(d+DB_PRODUCED);
 const struct db_case *test=db_cases+db_expected[slot];
 if((state!=DB_DONE&&state!=DB_CANCELLED)||n>test->outputs||(state==DB_DONE&&n!=test->outputs))return 3;
 db_count[slot]=n;db_states[slot]=state;
 for(unsigned i=0;i<n;i++){unsigned t=d[DB_IDS+i];db_ids[slot][i]=t;if(t!=test->output[i]){DB_PRINT("DPS_BATCH_BAD slot=%u case=%u index=%u got=%u expected=%u\n",slot,db_expected[slot],i,t,test->output[i]);return 4;}}
 return db_reclaim(q,slot,db_req[slot]);
}
static void db_output(unsigned run,unsigned repeat,unsigned batch,unsigned slot){
 unsigned at=DB_FORMAT(db_line,sizeof(db_line),"DPS_BATCH_OUTPUT run=%u repeat=%u batch=%u slot=%u id=%u case=%u state=%u count=%u ids=",run,repeat,batch,slot,db_req[slot],db_expected[slot],db_states[slot],db_count[slot]);
 for(unsigned i=0;i<db_count[slot];i++)at+=DB_FORMAT(db_line+at,sizeof(db_line)-at,"%s%u",i?",":"",db_ids[slot][i]);
 DB_PRINT("%s\n",db_line);
}
// Includes request admission, page allocation, submit, completion/copy and release.
// Printing is outside the measured interval. Model loading is outside the suite.
static int db_fixed(volatile unsigned *q,unsigned run,unsigned repeat,unsigned batch,unsigned which,int mixed){
 unsigned remaining=batch,collected=0;unsigned long long begin=DB_CLOCK();
 q[0]=q[1]=0;q[4]=1;
 for(unsigned i=0;i<batch;i++)if(db_admit(q,i,mixed?(which+i)%5:which))return 11;
 DB_START();
 while(remaining){
  for(unsigned i=0;i<batch;i++)if(!(collected&(1U<<i))){unsigned st=db_read(q+DB_HEADER+i*DB_DESC+DB_STATE);if(st==DB_DONE||st==DB_CANCELLED){if(db_collect(q,i))return 12;collected|=1U<<i;remaining--;}}
  if(DB_CLOCK()-begin>120000000000ULL)return 13;
  DB_PAUSE();
 }
 DB_WAIT();unsigned long long elapsed=DB_CLOCK()-begin;
 unsigned long long gpu=*(volatile unsigned long long *)(q+18)-*(volatile unsigned long long *)(q+16);
 for(unsigned i=0;i<batch;i++)db_output(run,repeat,batch,i);
 if(db_available!=DB_POOL)return 14;
 DB_PRINT("DPS_BATCH_TIME run=%u repeat=%u batch=%u case=%u request_ns=%llu gpu_ns=%llu outputs=%u pages_free=%u policy=%u\n",run,repeat,batch,which,elapsed,gpu,batch*db_cases[which].outputs,db_available,q[7]);
 if(*(volatile unsigned long long *)(q+20)||*(volatile unsigned long long *)(q+22))
  DB_PRINT("DPS_BATCH_PHASE run=%u repeat=%u batch=%u case=%u prefill_ns=%llu decode_ns=%llu\n",run,repeat,batch,which,*(volatile unsigned long long *)(q+20),*(volatile unsigned long long *)(q+22));
 return 0;
}
static unsigned db_retired[DB_CONTEXT];
static int db_continuous(volatile unsigned *q,unsigned batch){
 // Submit after decode has started, cancel one in-flight request, reclaim, reuse.
 unsigned long long begin=DB_CLOCK();q[0]=q[1]=q[4]=0;
 for(unsigned i=0;i<batch-1;i++)if(db_admit(q,i,i%5))return 21;
 DB_START();
 while(db_read(q+DB_HEADER+DB_PRODUCED)<8){if(DB_CLOCK()-begin>120000000000ULL)return 22;DB_PAUSE();}
 if(db_read(q+DB_HEADER+DB_STATE)!=DB_RUNNING||db_admit(q,batch-1,1))return 23;
 if(db_cancel(q,0,db_req[0]))return 32;
 while(db_read(q+DB_HEADER+DB_STATE)!=DB_CANCELLED){if(DB_CLOCK()-begin>120000000000ULL)return 24;DB_PAUSE();}
 unsigned retired=db_pages[0];for(unsigned i=0;i<retired;i++)db_retired[i]=q[DB_HEADER+DB_PAGES+i];
 if(db_collect(q,0)||!db_count[0])return 25;
 db_output(100,0,batch,0);
 unsigned reclaimed=db_available,cancelled=db_count[0];
 if(db_admit(q,0,2))return 26;
 unsigned reused=0;for(unsigned i=0;i<db_pages[0];i++)for(unsigned j=0;j<retired;j++)reused+=q[DB_HEADER+DB_PAGES+i]==db_retired[j];if(!reused)return 31;
 unsigned done=0;
 while(done!=(1U<<batch)-1){for(unsigned i=0;i<batch;i++)if(!(done&(1U<<i))&&db_read(q+DB_HEADER+i*DB_DESC+DB_STATE)==DB_DONE){if(db_collect(q,i))return 27;db_output(101,0,batch,i);done|=1U<<i;}if(DB_CLOCK()-begin>120000000000ULL)return 28;DB_PAUSE();}
 db_write(q,1);DB_WAIT();if(db_available!=DB_POOL)return 29;
 for(unsigned p=0;p<DB_POOL;p++)if(db_owner[p])return 30;
 DB_PRINT("DPS_BATCH_CONTINUOUS_PASS batch=%u joined_after_decode=1 cancelled_prefix=%u reclaimed_at_cancel=%u reused_pages=%u final_free=%u\n",batch,cancelled,reclaimed,reused,db_available);
 return 0;
}
static int db_suite(volatile unsigned *q,unsigned policy,unsigned max_batch,unsigned shapes){
 db_initialize(q);q[7]=policy;unsigned run=0;
 if(!db_submit(q,DB_SLOTS,db_cases[0].input,1,1)||!db_submit(q,0,db_cases[0].input,0,1)||!db_submit(q,0,db_cases[0].input,1,DB_OUTPUT+1)||db_available!=DB_POOL)return 40;
 for(unsigned batch=1;batch<=max_batch;batch*=4){
  for(unsigned test=0;test<5;test++){int e=db_fixed(q,run++,0,batch,test,1);if(e)return e;}
  for(unsigned test=5;test<5+shapes;test++)for(unsigned repeat=0;repeat<4;repeat++){int e=db_fixed(q,run++,repeat,batch,test,0);if(e)return e;}
 }
 if(policy==0)for(unsigned batch=4;batch<=max_batch;batch*=4){int e=db_continuous(q,batch);if(e)return e;}
 DB_PRINT("DPS_BATCH_PASS policy=%u max_batch=%u shapes=%u pages_free=%u\n",policy,max_batch,shapes,db_available);return 0;
}
