/* SPDX-License-Identifier: MIT */
/* CPU-only CUPTI iterator contract spy. No CUDA context or device code.
 * Include the real observer callback; only its buffer-iteration APIs are
 * replaced, so an uninitialized/stale iterator fails before any record read. */
#define cuptiActivityGetNextRecord test_next_record
#define cuptiActivityGetNumDroppedRecords test_dropped_records
#include "../serve/kernels/capture.c"
#include <assert.h>

static unsigned calls;
static CUpti_ActivityAPI fixture = {
 .kind=CUPTI_ACTIVITY_KIND_DRIVER,.start=10,.end=20,.cbid=42,.correlationId=7
};
CUptiResult CUPTIAPI test_next_record(uint8_t *buffer,size_t valid,CUpti_Activity **record) {
 assert(buffer && record);
 if(calls++==0) {
  assert(*record==NULL);
  if(!valid)return CUPTI_ERROR_MAX_LIMIT_REACHED;
  *record=(CUpti_Activity *)&fixture;
  return CUPTI_SUCCESS;
 }
 assert(*record==(CUpti_Activity *)&fixture);
 return CUPTI_ERROR_MAX_LIMIT_REACHED;
}
CUptiResult CUPTIAPI test_dropped_records(CUcontext context,uint32_t stream,size_t *dropped) {
 assert(context==NULL && stream==8 && dropped);
 *dropped=2;
 return CUPTI_SUCCESS;
}
int main(void) {
 logfile=stdout;
 for(unsigned n=0;n<3;n++) {
  calls=0;
  activity_complete(NULL,8,malloc(16),16,n==2?0:1);
  assert(calls==(n==2?1:2));
 }
 return 0;
}
