/* SPDX-License-Identifier: MIT */
#ifndef MODELOS_PREFILL_CACHE_H
#define MODELOS_PREFILL_CACHE_H
/* All code and CB banks for one run are immutable after its LIST publication.
 * Its FIRST root retains the global NVCEC0_INVALIDATE_SHADER_CACHES method
 * (0x021c, instruction bit0 + data bit4 + constant bit12) and QMD refresh.
 * Following roots only refresh data: no code/CB writes can have intervened.
 * A new run resets D to0 and again uses the full global refresh. Object/VA
 * reuse remains fenced by BOTH real tickets, including on failure.
 * Data-cache invalidation and QMD release0/release1 stay unchanged. CWD
 * keeps L1 ordering: SYS for the first root, device scope after D/C/LIST. */
static inline void prefill_cache_qmd(u32 *q,bool first)
{
 if(!first){
  q[14]&=~((1U<<28)|(1U<<29)); /* QMDv5 instruction/constant, bits476/477 */
  /* This root follows the previous segment's D FE_SYSMEMBAR and the
   * current C/LIST SYS acquires. L1_MEMBAR orders device dependencies,
   * just as for the existing dependent QMDs. Keep the FIRST root's
   * L1_SYSMEMBAR and every tail/secondary FE_SYSMEMBAR unchanged. */
  q[19]=(q[19]&~(3U<<16))|(3U<<16); /* clcec0qmd.h CWD_MEMBAR_TYPE625:624 */
 }
}
/* The existing mos_native_pushbuffer eight-word root packet has method021c
 * at words2/3. Keep every unrelated bit; the QMD/root address is untouched. */
static inline void prefill_cache_root(u32 *w,bool first)
{
 if(!first)w[3]&=~((1U<<0)|(1U<<12));
}
#endif
