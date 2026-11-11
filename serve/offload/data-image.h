/* SPDX-License-Identifier: MIT */
#ifndef MODELOS_DATA_IMAGE_H
#define MODELOS_DATA_IMAGE_H
#include "data-input.h"
#include "program-image.h"
/* no_reset: a ZERO bank of 128 MiB or more that holds none of the engine's sequence state; the session reset skips it. */
struct mos_data_bank {mos_u64 bytes;mos_u32 first,count,alias,aliases,tier,no_reset;};
struct mos_data_source {
 const struct mos_data_bank *banks;const struct mos_data_span *spans;
 const struct mos_program_alias *aliases;
 mos_u64 raw_bytes,pack_bytes,initialized_bytes;mos_u32 count,parts,maps;
};
enum mos_data_image_phase {MOS_DATA_IMAGE_EMPTY,MOS_DATA_IMAGE_ALLOCATE,
 MOS_DATA_IMAGE_INPUT,MOS_DATA_IMAGE_LEASE,MOS_DATA_IMAGE_MAP,
 MOS_DATA_IMAGE_MAPPING,MOS_DATA_IMAGE_READY,MOS_DATA_IMAGE_RETIRE,
 MOS_DATA_IMAGE_UNMAPPING,MOS_DATA_IMAGE_FAILED,MOS_DATA_IMAGE_UNCERTAIN};
/* Caller/Instance owns all metadata, source/raw borrows and source1 binding.
 * Each Tensor becomes GPU-visible only after its initialization CPU fences.
 * READY fences the complete image, not any later model computation. */
struct mos_data_image {
 const struct mos_data_source *source;const void *raw;
 struct mos_program_resident *banks;struct mos_program_mapping *maps;
 struct mos_data_input input;mos_u64 initialized_bytes,cpu_ops,move_ops;
 mos_u32 bank,map,slot;enum mos_data_image_phase phase;int error;
};
int mos_data_image_start(struct mos_data_image *,const struct mos_data_source *,
 const void *raw,mos_u64 raw_bytes,mos_u32 scratch_slot,
 struct mos_program_resident *,mos_u32,struct mos_program_mapping *,mos_u32);
int mos_data_image_poll(struct mos_data_image *);
/* Resolve an admitted original GPU view to this Instance's fresh Tensor.
 * Reuses its RAM backing for live token/route/CPU-window staging. No captured
 * activation is copied, and no extra object or mapping is created. Valid
 * only at READY, with every view map MMU-fenced. Caller retains the Image and
 * fences all readers/writers before retirement; this is not another borrow.
 * Invalid/missing/not-ready queries leave output unchanged. */
struct mos_data_view {
 struct mos_object_id object;void *cpu;mos_u64 offset,bytes,va;mos_u32 bank;
};
int mos_data_image_view(const struct mos_data_image *,mos_u64 va,mos_u64 bytes,
 struct mos_data_view *);

/* Fence every GPU/CPU reader before retiring. An unknown publication retains
 * the entire context/raw/source binding until explicit device recovery. */
int mos_data_image_retire(struct mos_data_image *);
#endif
