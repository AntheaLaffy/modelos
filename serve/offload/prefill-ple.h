/* SPDX-License-Identifier: MIT */
#ifndef MODELOS_PREFILL_PLE_H
#define MODELOS_PREFILL_PLE_H
#include "ple-input.h"
/* One owner, one existing row window/Move queue. No borrowed caller token or
 * history pointers survive posting. Output/source/window remain owner-owned
 * until this job AND any GPU consumers retire. Capacities are the admitted
 * prompt's existing limits, not additional padding or new workload shapes. */
struct prefill_ple_job {
 struct mos_ple_input input;
 int *tokens;mos_u32 capacity;
 int (*history)[2];mos_u32 *counts,sequence_capacity;
 mos_u32 sequences,sequence,at,within;
 const struct mos_source_object *source;
 const unsigned char *buffer;mos_u64 physical;
 float *output;
 bool active;int result;
};
static inline int prefill_ple_job_start(struct prefill_ple_job *p,
 const struct mos_source_object *source,const int *tokens,const mos_u32 *counts,
 const int (*history)[2],mos_u32 sequences,const unsigned char *buffer,
 mos_u64 physical,float *output,mos_u64 bytes)
{
 if(p->active)return -16;
 if(!p->tokens||!p->capacity||!source||!tokens||!counts||!history||!buffer||!physical||!output||
    !p->history||!p->counts||!sequences||sequences>p->sequence_capacity)return -22;
 mos_u32 rows=0;
 for(mos_u32 n=0;n<sequences;n++) {
  if(!counts[n]||counts[n]>p->capacity-rows)return -22;
  rows+=counts[n];
 }
 if(bytes<(mos_u64)rows*10240)return -22;
 *p=(struct prefill_ple_job){.tokens=p->tokens,.capacity=p->capacity,.history=p->history,.counts=p->counts,.sequence_capacity=p->sequence_capacity,.source=source,.buffer=buffer,.physical=physical,
  .output=output,.sequences=sequences,.active=true};
 memcpy(p->tokens,tokens,rows*sizeof(int));
 memcpy(p->counts,counts,sequences*sizeof(*counts));
 memcpy(p->history,history,sequences*sizeof(*history));return 0;
}
/* One state transition; never spins or calls a blocking coordinator job.
 * Fenced failures retire the batch. Unknown ownership remains active and
 * must prevent owner/window retirement; caller histories are still intact. */
static inline int prefill_ple_job_poll(struct prefill_ple_job *p)
{
 if(!p->active)return p->result?p->result:1;
 if(p->result)return p->result;
 int rc;
 if(p->input.state==MOS_PLE_EMPTY) {
  mos_u32 count=p->counts[p->sequence]-p->within;if(count>8)count=8;
  rc=mos_ple_input_start(&p->input,p->source,p->tokens+p->at,count,
   p->history[p->sequence],p->buffer,p->physical,p->output+(mos_u64)p->at*2560,
   (mos_u64)count*10240);
  if(rc){p->active=false;p->result=rc;return rc;}
 }
 rc=mos_ple_input_poll(&p->input);if(!rc)return 0;
 if(rc<0) {
  p->result=rc;
  if(!mos_ple_input_retire(&p->input))p->active=false;
  return rc;
 }
 mos_u32 count=p->input.count;
 rc=mos_ple_input_retire(&p->input);
 if(rc){p->result=-117;return p->result;}
 p->at+=count;p->within+=count;
 if(p->within==p->counts[p->sequence]){p->sequence++;p->within=0;}
 if(p->sequence==p->sequences){p->active=false;return 1;}
 return 0;
}
#endif
