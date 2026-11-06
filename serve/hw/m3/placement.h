/* SPDX-License-Identifier: MIT */
#ifndef MODELOS_OWNER_PLACEMENT_H
#define MODELOS_OWNER_PLACEMENT_H
#include <linux/types.h>
/* Producer record41, copied to the typed boot plan. Addresses describe actual
 * allocations/reservations returned by RM during offline initialization only.
 * The live owner uses ObjectMemory and its own PTE writer, never RM. */
struct m3_owner_placement {
    u64 version;
    u64 vram, vram_bytes;
    u64 va, va_bytes;
    u64 physical_handle, virtual_handle;
    u64 channel; /* original compute-channel handle in the Image resource table */
};
#define M3_OWNER_PLACEMENT_VERSION 1
#endif
