
#include <stdio.h>
#include <stdlib.h>
#include <assert.h>
#include "batch-run.h"
#include "batch-golden.h"
#define DB_PRINT printf
#define DB_FORMAT snprintf
#define DB_CLOCK() 0ULL
#define DB_PAUSE() ((void)0)
#define DB_START() ((void)0)
#define DB_WAIT() ((void)0)
#include "batch-host.h"
int main(void){
 volatile unsigned *q=calloc(DB_WORDS,4);unsigned ids[]={42,123,99};assert(q);
 db_initialize(q);
 assert(db_submit(q,DB_SLOTS,ids,3,2));assert(db_submit(q,0,ids,0,2));assert(db_submit(q,0,ids,3,0));
 assert(db_submit(q,0,ids,DB_CONTEXT,2));assert(db_available==DB_POOL);
 assert(!db_submit(q,0,ids,3,2));unsigned first=db_req[0],page=q[DB_HEADER+DB_PAGES];
 assert(db_available==DB_POOL-5);assert(db_submit(q,0,ids,3,2));assert(db_reclaim(q,0,db_req[0]));
 assert(!db_cancel(q,0,db_req[0]));q[DB_HEADER+DB_STATE]=DB_CANCELLED;assert(!db_reclaim(q,0,db_req[0]));assert(db_available==DB_POOL);
 assert(!db_submit(q,0,ids,3,2));assert(db_req[0]>first);assert(db_cancel(q,0,first));assert(db_reclaim(q,0,first));assert(!q[DB_HEADER+DB_CANCEL]);int reused=0;for(int i=0;i<5;i++)reused+=q[DB_HEADER+DB_PAGES+i]==page;assert(reused==1);
 q[DB_HEADER+DB_STATE]=DB_RUNNING;assert(db_reclaim(q,0,db_req[0]));q[DB_HEADER+DB_STATE]=DB_DONE;assert(!db_reclaim(q,0,db_req[0]));
 for(unsigned i=0;i<DB_POOL;i++)assert(!db_owner[i]);assert(db_available==DB_POOL);free((void *)q);puts("HOST_API_CHECK_PASS bounds=1 duplicate=1 ack_before_free=1 cancellation=1 reuse=1 owners_zero=1");
}
