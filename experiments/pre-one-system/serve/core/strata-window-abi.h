/* SPDX-License-Identifier: MIT */
#ifndef STRATA_WINDOW_ABI_H
#define STRATA_WINDOW_ABI_H
struct strata_window_channel {unsigned handle,fifo_allocation;u64 fifo_offset;unsigned userd_allocation;u64 userd_offset;unsigned entries;};
struct strata_window_counter {unsigned allocation;u64 offset;unsigned width;u64 before,value;};
struct strata_window_mask {unsigned allocation;u64 offset,bytes;};
struct strata_window_submission {unsigned channel,allocation;u64 offset,bytes;const unsigned char *push,*entry;unsigned completion_allocation;u64 completion_offset;u32 expected;const unsigned char *before;unsigned first,chunks,setup,final,commit;};
struct strata_window_template {
 unsigned rows,channel_count,counter_count,mask_count,submission_count;
 const struct strata_window_channel *channels;
 const struct strata_window_counter *counters;
 const struct strata_window_mask *masks;
 const struct state_chunk *chunks;
 const struct strata_window_submission *submissions;
 void (*plan_bind)(struct mos_strata_dispatch_plan *,void *,unsigned);
};
#endif
