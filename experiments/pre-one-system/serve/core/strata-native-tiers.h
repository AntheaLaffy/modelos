/* SPDX-License-Identifier: MIT
 * Native RM lifetime adapter. The caller retains the allocations through every
 * Instance fence; only WB system-memory backing is exposed to CPU workers.
 */
#include "strata-tier.h"
#include "strata-tier-data.h"
static int strata_native_ram(void *unused,mos_u32 allocation,mos_u64 offset,
                            mos_u64 bytes,const void **result)
{
 if(allocation>=ARRAY_SIZE(state_memory) || state_allocations[allocation].cls!=0x3e ||
    offset>state_memory[allocation].bytes || bytes>state_memory[allocation].bytes-offset)
  return -EINVAL;
 *result=(const char *)state_memory[allocation].cpu+offset;return 0;
}
