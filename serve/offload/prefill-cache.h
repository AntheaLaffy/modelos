/* SPDX-License-Identifier: MIT */
#ifndef MODELOS_PREFILL_CACHE_H
#define MODELOS_PREFILL_CACHE_H
#include "../core/core.h"
/* One run uploads every descriptor and its immutable code/constant banks
 * before its first root. That root retains the normal full refresh. Later
 * roots follow real D/C fences and need only shader-data invalidation.
 * NVCDC0/NVCEC0: INVALIDATE_SHADER_CACHES_NO_WFI=0x1698, GLOBAL_DATA bit4;
 * QMDv5 instruction/constant invalidation flags are bits476/477. */
static inline void mos_prefill_cached_root(u32 push[8],u32 qmd[96],u32 index)
{
 if(!index)return;
 push[2]=0x20012000U|(0x1698/4);push[3]=1U<<4;
 qmd[14]&=~((1U<<28)|(1U<<29));
}
#endif
