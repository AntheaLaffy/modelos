/* SPDX-License-Identifier: MIT */
#ifndef MODELOS_FLASH_LIVE_H
#define MODELOS_FLASH_LIVE_H
/* Stable role identifiers; all addresses and geometry borrow the Image. */
enum mos_flash_live_role {
 MOS_STRATA_ROLE_TOK, MOS_STRATA_ROLE_STEP, MOS_STRATA_ROLE_POS, MOS_STRATA_ROLE_COMMIT,
 MOS_STRATA_ROLE_PLE, MOS_STRATA_ROLE_OUT, MOS_STRATA_ROLE_NF, MOS_STRATA_ROLE_X,
 MOS_STRATA_ROLE_IDS, MOS_STRATA_ROLE_W, MOS_STRATA_ROLE_SEQ, MOS_STRATA_ROLE_FLAG,
 MOS_STRATA_ROLE_FLAGA, MOS_STRATA_ROLE_FLAGB, MOS_STRATA_ROLE_PLAN_ERR,
 MOS_STRATA_ROLE_YMISS, MOS_STRATA_ROLE_PLAN, MOS_STRATA_ROLE_COMMITB, MOS_STRATA_LIVE_ROLES
};
struct mos_flash_live_role_view {u64 va,bytes;};
struct mos_flash_live_plan {
 u64 arrays[8],sizes[8],staging,cache_base,cache_blob;
 u32 staging_cap,cap,pcie_mode,pcie_num;
};
struct mos_flash_residency {u64 va,bytes;u32 layers,experts;};
struct mos_flash_draft {
 struct mos_flash_live_role_view tokens,steps,positions,row,drafts,probabilities;
 u64 context,window;u32 heads,max_rows,max_drafts,min_p_bits,hc,embedding;
};
struct mos_flash_slots {u32 count,ranges;u64 port_offset,port_bytes;u32 rows,reserved;};
struct mos_flash_slots_abi {u32 version,commit,sequence,copy;};
struct mos_flash_slots_workspace {u64 bytes,banks,versions,commits,copies,counts,histories,sequences,ple_counts,ple_histories;};
struct mos_flash_live {
 u8 magic[8];u32 version,header;u64 bytes;u32 max_tokens,top_k;
 u64 shape[9];struct mos_flash_live_plan plan;
 struct mos_flash_live_role_view roles[MOS_STRATA_LIVE_ROLES];
 struct mos_flash_residency residency;
 struct mos_flash_draft draft;
 struct mos_flash_slots slots;
};
struct mos_flash_live_workspace {
 const struct mos_flash_live *source;
 u64 window,positions,bytes,draft_tokens,draft_out;
};
int mos_model_flash_live_layout(const void *,u64,u64,struct mos_flash_live_workspace *);
int mos_model_flash_slots_layout(const void *,u64,u64,const struct mos_flash_slots_abi *,struct mos_flash_slots_workspace *);
int mos_model_flash_slot_address(const struct mos_flash_live *,u32,u64,u64 *);
#endif
