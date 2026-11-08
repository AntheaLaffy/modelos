/* SPDX-License-Identifier: MIT */
#ifndef MODELOS_PRODUCER_ARENA_H
#define MODELOS_PRODUCER_ARENA_H
/* Offline RM producer only. No service image includes this implementation. */
#include "class/cl50a0.h"
#include "placement.h"
/* The new producer supplies real RM identities directly. No captured model
 * graph, old L1 context or private generated resource table is required. */
struct m3_owner_allocator {
    NvHandle client, device, vas, channel;
    void *context;
    NV_STATUS (*allocate)(void *, NvHandle, NvHandle *, unsigned, void *, unsigned);
    NV_STATUS (*capacity)(void *, u64 *, u64 *, u64 *);
};
static NV_STATUS m3_reserve_owner_arena(const struct m3_owner_allocator *c) {
    /* Reserve VA metadata before consuming the reported free physical region.
     * The RM callback supplies actual device size and largest contiguous range;
     * no model-specific arena size or inferred adjacent ownership is used. */
    const u64 alignment = 2ULL << 20, va = 0x4000000000ULL;
    u64 region_base, region_bytes, device_bytes;
    NV_MEMORY_ALLOCATION_PARAMS physical = {0}, virtual = {0};
    NvHandle fb_handle = 0, va_handle = 0;
    if (!c || !c->client || !c->device || !c->vas || !c->channel ||
        !c->allocate || !c->capacity)
        return NV_ERR_INVALID_OBJECT_HANDLE;
    NV_STATUS status = c->capacity(c->context, &region_base, &region_bytes, &device_bytes);
    if (status != NV_OK) return status;
    const u64 virtual_bytes = device_bytes & ~(alignment - 1);
    if (!virtual_bytes || virtual_bytes > (1ULL << 40) - va)
        return NV_ERR_INVALID_ADDRESS;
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
    status = c->capacity(c->context, &region_base, &region_bytes, &device_bytes);
    if (status != NV_OK) return status;
    if (!region_bytes || region_base >= device_bytes || region_bytes > device_bytes-region_base)
        return NV_ERR_INVALID_ARGUMENT;
    u64 begin = (region_base + alignment - 1) & ~(alignment - 1);
    u64 end = (region_base + region_bytes) & ~(alignment - 1);
    if (begin >= end) return NV_ERR_INVALID_ARGUMENT;
    const u64 physical_bytes = end - begin;
    physical.owner = c->client;
    physical.type = NVOS32_TYPE_IMAGE;
    physical.flags = NVOS32_ALLOC_FLAGS_ALIGNMENT_FORCE | NVOS32_ALLOC_FLAGS_NO_SCANOUT |
                     NVOS32_ALLOC_FLAGS_FIXED_ADDRESS_ALLOCATE;
    physical.attr = (NVOS32_ATTR_PHYSICALITY_CONTIGUOUS << 27) |
                    (NVOS32_ATTR_COHERENCY_WRITE_COMBINE << 29);
    physical.size = physical_bytes;
    physical.offset = begin;
    physical.alignment = alignment;
    physical.numaNode = -1;
    status = c->allocate(c->context, c->device, &fb_handle, 0x40, &physical, sizeof(physical));
    pr_info("M3_OWNER_FB status=%x physical=%llx bytes=%llu attr=%x handle=%x device_bytes=%llu\n",
            status, physical.offset, physical.size, physical.attr, fb_handle, device_bytes);
    if (status != NV_OK) return status;
    if (!fb_handle || physical.size != physical_bytes || physical.offset != begin ||
        physical.offset >= device_bytes || physical_bytes > device_bytes-physical.offset ||
        ((physical.attr >> 27) & 3) != NVOS32_ATTR_PHYSICALITY_CONTIGUOUS)
        return NV_ERR_INVALID_ARGUMENT;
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

#endif
