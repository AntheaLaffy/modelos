/* SPDX-License-Identifier: MIT */
#ifndef MODELOS_OFFLOAD_SEQUENCE_H
#define MODELOS_OFFLOAD_SEQUENCE_H
#include "../core/strata-cpu.h"
/* Strata generate.cpp prompt/greedy-window algorithm, expressed as spans for
 * the one Step engine. No owner loop, device queue or model-sized allocation.
 * Image geometry supplies capacities; Requests pin all span storage. */
struct mos_prompt_span {const int *tokens;mos_u32 rows;mos_u64 position;};
static inline int mos_prompt_span(const int *tokens,mos_u32 count,mos_u32 consumed,
 mos_u32 capacity,mos_u64 position,struct mos_prompt_span *span)
{
 if(!tokens||!count||!capacity||!span||consumed>=count)return -22;
 /* Condition on [0,count-1); the final prompt token is row0 of the first
  * verifying window, whose first sample is the first generated token. */
 mos_u32 left=count-1-consumed;
 *span=(struct mos_prompt_span){tokens+consumed,left<capacity?left:capacity,position};
 return span->rows?1:0;
}
struct mos_speculation {mos_u32 remaining,accepted,emitted,verified_rows;};
static inline int mos_speculation_pack(int *window,mos_u32 capacity,int token,
 const int *drafts,mos_u32 count,mos_u64 position,mos_u64 context,mos_u32 remaining,
 mos_u32 *rows)
{
 if(!window||!rows||!capacity||(!drafts&&count)||token<0||position>=context||!remaining)return -22;
 mos_u64 room=context-position;
 mos_u32 n=capacity;
 if(room<n)n=room;
 if(remaining<n)n=remaining;
 window[0]=token;
 mos_u32 used=count<n-1?count:n-1;
 for(mos_u32 i=0;i<used;i++)window[i+1]=drafts[i];
 *rows=used+1;return 0;
}
/* The original greedy rule: compare draft[i+1] with target[i], then retain
 * a+1 input rows and emit target[0..a]. Even zero accepted drafts makes one
 * exact target-model token. Output budget truncates both commit and emit. */
static inline int mos_speculation_accept(struct mos_speculation *s,const int *window,
 const int *sampled,mos_u32 rows,mos_u32 *keep)
{
 if(!s||!window||!sampled||!rows||!keep||!s->remaining)return -22;
 mos_u32 accepted=0;
 while(accepted+1<rows&&window[accepted+1]==sampled[accepted])accepted++;
 mos_u32 n=accepted+1;if(n>s->remaining)n=s->remaining;
 s->accepted=n-1;s->emitted=n;s->verified_rows=rows;*keep=n;return 0;
}
#endif
