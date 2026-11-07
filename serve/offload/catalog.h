/* SPDX-License-Identifier: MIT */
#ifndef MODELOS_OBJECT_SOURCE_CATALOG_H
#define MODELOS_OBJECT_SOURCE_CATALOG_H
#include "moves.h"
/* All offsets are source bytes, never process pointers or GPU addresses.
 * Packed on disk, but every array is8-byte aligned in the admitted payload. */
struct mos_source_catalog {
 unsigned char magic[8];mos_u32 version,header_bytes;
 mos_u64 bytes,capacity,logical_bytes;
 mos_u32 extents,objects;mos_u64 extents_offset,objects_offset;
 unsigned char disk_sha256[32],body_sha256[32];
};
struct mos_source_object {
 unsigned char key[16];mos_u64 logical,bytes,shape[4];
 mos_u32 dtype,kind,source,reserved;
};
/* The owning Image has verified the entire payload against its producer pin.
 * Validation checks all structure before returning either borrowed pointer;
 * caller keeps that Image object leased while the pointers are used. */
int mos_source_catalog_validate(const void *,mos_u64,const struct mos_source_catalog **);
const struct mos_source_object *mos_source_object_find(const struct mos_source_catalog *,const unsigned char key[16]);
#endif
