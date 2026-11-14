/* SPDX-License-Identifier: MIT */
#ifndef MODELOS_PROGRAM_IMAGE_H
#define MODELOS_PROGRAM_IMAGE_H
#include "../core/strata-cpu.h"
#include "../../os/platform/objects.h"
struct mos_program_bank {mos_u64 source,bytes;mos_u32 first,count;};
struct mos_program_alias {mos_u32 bank,reserved;mos_u64 va;};
struct mos_program_source {
 mos_u64 bytes;const struct mos_program_bank *banks;const struct mos_program_alias *aliases;
 mos_u32 count,maps;
};
struct mos_program_resident {struct mos_object_id object;mos_u32 allocated,tier;};
struct mos_program_mapping {mos_u64 lease,ticket;};
enum mos_program_phase {MOS_PROGRAM_IDLE,MOS_PROGRAM_RESTORE,MOS_PROGRAM_RESTORING,
 MOS_PROGRAM_ACQUIRE,MOS_PROGRAM_ALLOCATE,MOS_PROGRAM_COPY,MOS_PROGRAM_LEASE,
 MOS_PROGRAM_MAP,MOS_PROGRAM_MAPPING,MOS_PROGRAM_READY,MOS_PROGRAM_RETIRE,
 MOS_PROGRAM_UNMAPPING,MOS_PROGRAM_FAILED,MOS_PROGRAM_UNCERTAIN};
/* Instance-owned storage. No global program resident table or device queue. */
struct mos_program_image {
 const struct mos_program_source *source;
 struct mos_program_resident *banks;struct mos_program_mapping *maps;
 struct mos_object_id input;const unsigned char *bytes;
 mos_u64 copied;mos_u32 slot,bank,map,borrowed;
 enum mos_program_phase phase;int error;
};
/* Caller owns the metadata arrays and source descriptor through retirement.
 * Activate between device Steps; this uses existing Image Move/CPU and PTE
 * fences. Source bytes remain borrowed until every program copy is complete. */
int mos_program_image_start(struct mos_program_image *,const struct mos_program_source *,
 mos_u32 slot,struct mos_program_resident *,mos_u32,struct mos_program_mapping *,mos_u32);
/* One bounded copy/owner action per poll;1 means all mappings MMU-fenced. */
int mos_program_image_poll(struct mos_program_image *);
/* Caller fences ALL GPU work using these programs before retirement. Unknown
 * hardware publication retains objects/leases until explicit device recovery. */
int mos_program_image_retire(struct mos_program_image *);
#endif
