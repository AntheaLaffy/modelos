/* SPDX-License-Identifier: MIT */
#ifndef MODELOS_DATA_IMAGE_H
#define MODELOS_DATA_IMAGE_H
#include "data-input.h"
#include "program-image.h"
struct mos_data_bank {mos_u64 bytes;mos_u32 first,count,alias,aliases,tier;};
struct mos_data_source {
 const struct mos_data_bank *banks;const struct mos_data_span *spans;
 const struct mos_program_alias *aliases;
 mos_u64 raw_bytes,pack_bytes,initialized_bytes;mos_u32 count,parts,maps;
};
enum mos_data_image_phase {MOS_DATA_IMAGE_EMPTY,MOS_DATA_IMAGE_ALLOCATE,
 MOS_DATA_IMAGE_INPUT,MOS_DATA_IMAGE_LEASE,MOS_DATA_IMAGE_MAP,
 MOS_DATA_IMAGE_MAPPING,MOS_DATA_IMAGE_READY,MOS_DATA_IMAGE_RETIRE,
 MOS_DATA_IMAGE_UNMAPPING,MOS_DATA_IMAGE_FAILED,MOS_DATA_IMAGE_UNCERTAIN};
struct mos_data_image;
/* Stable caller-owned node; no copying/moving while linked. */
struct mos_data_pin {struct mos_data_image *image;struct mos_data_pin *next;};
/* Caller/Instance owns all metadata, source/raw borrows and source1 binding.
 * Each Tensor becomes GPU-visible only after its initialization CPU fences.
 * READY fences the complete image, not any later model computation. */
struct mos_data_image {
 const struct mos_data_source *source;const void *raw;
 struct mos_program_resident *banks;struct mos_program_mapping *maps;
 struct mos_data_input input;mos_u64 initialized_bytes,cpu_ops,move_ops;
 mos_u32 bank,map,slot;enum mos_data_image_phase phase;int error;
 struct mos_data_pin *pins;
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
/* Mapped Object identity/extent lookup, independent of CPU addressability.
 * Validates the live Object generation and RAM/VRAM extent. cpu is NULL;
 * only mos_data_image_view may promise a CPU-dereferenceable RAM address.
 * The existing Image pin and separate writer lease protect a CE reader. */
int mos_data_image_region(const struct mos_data_image *,mos_u64 va,mos_u64 bytes,
 struct mos_data_view *);
int mos_data_image_view(const struct mos_data_image *,mos_u64 va,mos_u64 bytes,
 struct mos_data_view *);
/* Explicit parent lifetime for asynchronous readers/copies. A pin keeps all
 * actual generation-bearing Objects/maps/source borrows alive; it does not
 * exclude a Step writing those bytes. The owner separately holds its bank
 * writer lease until the data fence. Nodes start zeroed and are disjoint
 * from the Image/metadata/each other; only the exact linked node can unpin.
 * All calls run on the single owner. Retirement with pins returns busy and
 * changes nothing. Do not unpin on timeout or unknown copy ownership. */
int mos_data_image_pin(struct mos_data_image *,struct mos_data_pin *);
int mos_data_image_unpin(struct mos_data_pin *);

/* Fence every GPU/CPU reader before retiring. An unknown publication retains
 * the entire context/raw/source binding until explicit device recovery. */
int mos_data_image_retire(struct mos_data_image *);
#endif
