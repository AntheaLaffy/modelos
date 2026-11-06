/* SPDX-License-Identifier: MIT */
/* Offline RM producer only. No service image includes this implementation. */
#include "class/cl50a0.h"
#include "placement.h"
/* The new producer supplies real RM identities directly. No captured model
 * graph, old L1 context or private generated resource table is required. */
struct m3_owner_allocator {
    NvHandle client, device, vas, channel;
    void *context;
    NV_STATUS (*allocate)(void *, NvHandle, NvHandle *, unsigned, void *, unsigned);
};
static NV_STATUS m3_reserve_owner_arena(const struct m3_owner_allocator *c) {
    /* A fresh native producer reserves capacity for weights/KV as well as
     * command storage. These are independent RM allocations: RAM-backed
     * objects also need VA, without consuming this physical VRAM pool.
     * Never enlarge a recorded placement without making these real calls. */
    /* Native BF16 weights plus active 128/128 B64 KV need more than 2 GiB.
     * Ask RM for the complete 4-GiB pool; allocation failure is not permission
     * to treat adjacent VRAM as free or to enlarge an old placement record. */
    const u64 physical_bytes = 4ULL << 30, virtual_bytes = 32ULL << 30;
    const u64 alignment = 2ULL << 20;
    /* SEND_PCAS_A and GPFIFO root addresses must fit the inherited40-bit
     * transport. Reserve this interval through RM, never truncate a high VA. */
    const u64 va = 0x4000000000ULL;
    NV_MEMORY_ALLOCATION_PARAMS physical = {0}, virtual = {0};
    NvHandle fb_handle = 0, va_handle = 0;
    if (!c || !c->client || !c->device || !c->vas || !c->channel || !c->allocate)
        return NV_ERR_INVALID_OBJECT_HANDLE;
    physical.owner = c->client;
    physical.type = NVOS32_TYPE_IMAGE;
    physical.flags = NVOS32_ALLOC_FLAGS_ALIGNMENT_FORCE | NVOS32_ALLOC_FLAGS_NO_SCANOUT;
    physical.attr = (NVOS32_ATTR_PHYSICALITY_CONTIGUOUS << 27) |
                    (NVOS32_ATTR_COHERENCY_WRITE_COMBINE << 29);
    physical.size = physical_bytes;
    physical.alignment = alignment;
    physical.numaNode = -1;
    NV_STATUS status = c->allocate(c->context, c->device, &fb_handle, 0x40, &physical, sizeof(physical));
    pr_info("M3_OWNER_FB status=%x physical=%llx bytes=%llu attr=%x handle=%x\n", status,
            physical.offset, physical.size, physical.attr, fb_handle);
    if (status != NV_OK)
        return status;
    if (!fb_handle || physical.size != physical_bytes || physical.offset & (alignment - 1) ||
        physical.offset >= (32ULL << 30) || physical_bytes > (32ULL << 30) - physical.offset ||
        ((physical.attr >> 27) & 3) != NVOS32_ATTR_PHYSICALITY_CONTIGUOUS)
        return NV_ERR_INVALID_ARGUMENT;
    /* NV50_MEMORY_VIRTUAL actually reserves this interval in the selected VA
     * space. EXTERNALLY_MANAGED leaves its tables to the ModelOS owner. A
     * disjoint-looking hole alone would not constitute this reservation. */
    virtual.owner = c->client;
    virtual.type = NVOS32_TYPE_IMAGE;
    virtual.flags = NVOS32_ALLOC_FLAGS_VIRTUAL | NVOS32_ALLOC_FLAGS_EXTERNALLY_MANAGED |
                    NVOS32_ALLOC_FLAGS_FIXED_ADDRESS_ALLOCATE |
                    NVOS32_ALLOC_FLAGS_ALIGNMENT_FORCE | NVOS32_ALLOC_FLAGS_FORCE_DEDICATED_PDE;
    virtual.size = virtual_bytes;
    virtual.alignment = alignment;
    virtual.offset = va;
    virtual.hVASpace = c->vas;
    virtual.numaNode = -1;
    status = c->allocate(c->context, c->device, &va_handle, NV50_MEMORY_VIRTUAL, &virtual, sizeof(virtual));
    pr_info("M3_OWNER_VA status=%x va=%llx bytes=%llu handle=%x vas=%x\n", status,
            virtual.offset, virtual.size, va_handle, c->vas);
    if (status != NV_OK)
        return status;
    if (!va_handle || virtual.offset != va || virtual.size != virtual_bytes ||
        virtual.offset >= (1ULL << 40) || virtual_bytes > (1ULL << 40) - virtual.offset)
        return NV_ERR_INVALID_ADDRESS;
    struct m3_owner_placement placement = {M3_OWNER_PLACEMENT_VERSION,
                                           physical.offset,
                                           physical.size,
                                           virtual.offset,
                                           virtual.size,
                                           fb_handle,
                                           va_handle,
                                           c->channel};
    l2_record(41, 0, &placement, sizeof(placement));
    /* Both RM resources remain client-owned until this producer guest exits. */
    return NV_OK;
}
