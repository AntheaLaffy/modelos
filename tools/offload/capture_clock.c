// SPDX-License-Identifier: MIT
/* HOST observer only: link beside the existing CUPTI capture implementation.
 * Compile ONLY capture.c with cuptiGetTimestamp=modelos_capture_timestamp.
 * This private call target works even when the guest preloads CUPTI first;
 * ELF interposition of cuptiGetTimestamp would lose to that earlier library.
 * Bracket its actual cuptiGetTimestamp calls with the guest's MONOTONIC clock.
 * No CUDA API, context, GPU work, sampler thread or invented clock offset. */
#define _GNU_SOURCE
#include <cupti.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <unistd.h>

static pthread_mutex_t clock_lock=PTHREAD_MUTEX_INITIALIZER;
static FILE *clock_output;
static int opened,closed;
static uint64_t monotonic_ns(void) {
 struct timespec ts;
 if(clock_gettime(CLOCK_MONOTONIC,&ts))return 0;
 return (uint64_t)ts.tv_sec*1000000000ULL+ts.tv_nsec;
}
CUptiResult CUPTIAPI modelos_capture_timestamp(uint64_t *timestamp) {
 uint64_t before=monotonic_ns();
 CUptiResult status=cuptiGetTimestamp(timestamp);
 uint64_t after=monotonic_ns();
 pthread_mutex_lock(&clock_lock);
 if(!opened&&!closed){
  opened=1;const char *root=getenv("MODELOS_KERNEL_CAPTURE");
  if(root){char path[1024];int n=snprintf(path,sizeof(path),"%s/clock-%d.jsonl",root,getpid());
   if(n>0&&(size_t)n<sizeof(path))clock_output=fopen(path,"a");}
 }
 if(clock_output) {
  fprintf(clock_output,"{\"event\":\"clock_bridge\",\"pid\":%d,\"mono_before_ns\":%llu,\"cupti_ns\":%llu,\"mono_after_ns\":%llu,\"status\":%d}\n",
   getpid(),(unsigned long long)before,(unsigned long long)(status==CUPTI_SUCCESS&&timestamp?*timestamp:0),
   (unsigned long long)after,(int)status);
  fflush(clock_output);
 }
 pthread_mutex_unlock(&clock_lock);
 return status;
}
__attribute__((constructor)) static void clock_begin(void) {
 if(getenv("MODELOS_KERNEL_CAPTURE")){uint64_t timestamp;modelos_capture_timestamp(&timestamp);}
}
__attribute__((destructor)) static void clock_end(void) {
 if(getenv("MODELOS_KERNEL_CAPTURE")){uint64_t timestamp;modelos_capture_timestamp(&timestamp);}
 pthread_mutex_lock(&clock_lock);closed=1;
 if(clock_output){fclose(clock_output);clock_output=NULL;}
 pthread_mutex_unlock(&clock_lock);
}
