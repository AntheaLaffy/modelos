/* SPDX-License-Identifier: MIT */
/* Offline RM producer only. No service image includes this implementation. */
#include "class/cl50a0.h"
#include "placement.h"
static NV_STATUS m3_reserve_owner_arena(struct l1_context *c) {
    /* A fresh native producer reserves capacity for weights/KV as well as
     * command storage. These are independent RM allocations: RAM-backed
     * objects also need VA, without consuming this physical VRAM pool.
     * Never enlarge a recorded placement without making these real calls. */
    const u64 physical_bytes = 2ULL << 30, virtual_bytes = 32ULL << 30;
    const u64 alignment = 2ULL << 20;
    /* SEND_PCAS_A and GPFIFO root addresses must fit the inherited40-bit
     * transport. Reserve this interval through RM, never truncate a high VA. */
    const u64 va = 0x4000000000ULL;
    NV_MEMORY_ALLOCATION_PARAMS physical = {0}, virtual = {0};
    NvHandle fb_handle = 0, va_handle = 0;
    NvHandle vas = c->resources[L1_VA].value;
    u64 channel = 0;
    /* Find a compute channel from the very resources inherited by the Image. */
    for (unsigned i = 0; i < ARRAY_SIZE(state_resources); i++)
        if (state_resources[i].cls == 0xcec0) {
            channel = state_resources[i].parent;
            break;
        }
    if (!vas || !channel)
        return NV_ERR_INVALID_OBJECT_HANDLE;
    physical.owner = c->client;
    physical.type = NVOS32_TYPE_IMAGE;
    physical.flags = NVOS32_ALLOC_FLAGS_ALIGNMENT_FORCE | NVOS32_ALLOC_FLAGS_NO_SCANOUT;
    physical.attr = (NVOS32_ATTR_PHYSICALITY_CONTIGUOUS << 27) |
                    (NVOS32_ATTR_COHERENCY_WRITE_COMBINE << 29);
    physical.size = physical_bytes;
    physical.alignment = alignment;
    physical.numaNode = -1;
    NV_STATUS status = l1_alloc(c, c->device, &fb_handle, 0x40, &physical, sizeof(physical));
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
    virtual.hVASpace = vas;
    virtual.numaNode = -1;
    status = l1_alloc(c, c->device, &va_handle, NV50_MEMORY_VIRTUAL, &virtual, sizeof(virtual));
    pr_info("M3_OWNER_VA status=%x va=%llx bytes=%llu handle=%x vas=%x\n", status,
            virtual.offset, virtual.size, va_handle, vas);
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
                                           channel};
    l2_record(41, 0, &placement, sizeof(placement));
    /* Both RM resources remain client-owned until this producer guest exits. */
    return NV_OK;
}
