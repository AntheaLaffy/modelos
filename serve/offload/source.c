/* SPDX-License-Identifier: MIT */
/* The Image owns this immutable source catalog through all Model lifetimes.
 * Expert and sparse-row reads run as demand Ops after activation. */
#include "catalog.h"
static const struct mos_source_catalog *offload_source;
static int offload_source_metadata(const void *bundle,u64 bytes)
{
 if(!MOS_OFFLOAD_CATALOG_BYTES)return 0;
 if(MOS_OFFLOAD_CATALOG_OFFSET>bytes||MOS_OFFLOAD_CATALOG_BYTES>bytes-MOS_OFFLOAD_CATALOG_OFFSET)return -EINVAL;
 return mos_source_catalog_validate((const u8 *)bundle+MOS_OFFLOAD_CATALOG_OFFSET,
  MOS_OFFLOAD_CATALOG_BYTES,&offload_source);
}
