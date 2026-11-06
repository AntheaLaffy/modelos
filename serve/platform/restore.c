/* SPDX-License-Identifier: MIT */
/* Canonical post-bootstrap native channel/placement adapter. Model programs
 * and launches come from the semantic ModelImage and live owner Steps. */
#include "platform.h"
#include "native.h"
#include "objects.h"
#include "../hw/m3/runtime.h"
static bool native_channel_held,native_context_ready;
static u64 native_channel_lease,next_native_lease;
static struct mos_native_aliases native_context_aliases;
static u32 native_context_fenced_put;
bool m3_native_channel_in_use(void) {return native_channel_held;}
static bool m3_bar_range(struct pci_dev *gpu, u64 pa, u64 bytes) {
    for (unsigned i = 0; i < PCI_STD_NUM_BARS; i++) {
        u64 base = pci_resource_start(gpu, i), size = pci_resource_len(gpu, i);
        if ((pci_resource_flags(gpu, i) & IORESOURCE_MEM) && pa >= base &&
            pa - base <= size && bytes <= size - (pa - base))
            return true;
    }
    return false;
}
int m3_native_channel_acquire(struct mos_native_aliases *aliases,u64 *lease) {
    if(!aliases || !lease)return -EINVAL;
    if(!native_context_ready)return -ENODEV;
    if(native_channel_held || next_native_lease==~0ULL ||
       READ_ONCE(native_context_aliases.userd[0x8c/4])!=native_context_fenced_put)return -EBUSY;
    *aliases=native_context_aliases;native_channel_lease=++next_native_lease;
    native_channel_held=true;*lease=native_channel_lease;return 0;
}
int m3_native_channel_release(u64 lease,u32 put) {
    if(!native_channel_held || lease!=native_channel_lease)return -ESTALE;
    if(put>=native_context_aliases.entries || READ_ONCE(native_context_aliases.userd[0x8c/4])!=put)return -EBUSY;
    native_context_fenced_put=put;wmb();native_channel_held=false;return 0;
}
static int start_object_owner(void) {
    struct m3_owner_placement placement;
    int rc = m3_gpu_placement(&placement);
    if(rc)return rc;
    /* These generic windows are part of the actual producer-owned VA range. */
    if(!native_context_ready || placement.va&((1ULL<<32)-1) || placement.va_bytes<=8ULL<<30)return -EINVAL;
    u64 root;u32 tier;
    rc=m3_gpu_root(&root,&tier);
    if(!rc)rc=mos_role_memory_add_vram(placement.vram,placement.vram_bytes);
    if(!rc)rc=mos_role_gpu_init(root,tier,placement.va+(8ULL<<30),placement.va_bytes-(8ULL<<30));
    if(!rc)pr_info("M3_OWNER_PLACEMENT active=1 vram=%llx bytes=%llu va=%llx va_bytes=%llu channel=%llx\n",
        placement.vram,placement.vram_bytes,placement.va,placement.va_bytes,placement.channel);
    return rc;
}
static int native_context_start(struct pci_dev *gpu, const struct m3_native_context *n) {
    if (native_context_ready || native_channel_held ||
        n->version != M3_NATIVE_CONTEXT_VERSION || n->compute_class != 0xcec0 ||
        n->copy_class != 0xcab5 || !n->copy_handle || n->copy_handle == n->channel ||
        !n->token || n->token > 0xffffffffULL || n->arena_bytes != 65536 ||
        n->fifo_offset || n->fifo_entries != 1024 || n->userd_offset != 8192 ||
        !n->arena_va || n->arena_va > (1ULL << 40) - 65536 || n->arena_va & 4095 ||
        n->error_va != n->arena_va + n->arena_bytes || n->error_bytes != 4096 ||
        n->error_physical & 4095 || n->doorbell_physical & 4095 ||
        n->doorbell_bytes != 65536)
        return -EINVAL;
    for (unsigned i = 0; i < ARRAY_SIZE(n->arena_pages); i++) {
        if ((n->arena_pages[i] & 4095) || !mos_role_memory_contains(n->arena_pages[i], 4096))
            return -EINVAL;
        for (unsigned j = 0; j < i; j++)
            if (n->arena_pages[i] == n->arena_pages[j])
                return -EINVAL;
        if (n->arena_pages[i] == n->error_physical)
            return -EINVAL;
    }
    /* The CPU FIFO alias spans the first two pages; other pages need not be
     * contiguous. The imported producer reservation remains live throughout. */
    if (n->arena_pages[1] != n->arena_pages[0] + 4096 ||
        !mos_role_memory_contains(n->error_physical, 4096) ||
        !m3_bar_range(gpu, n->doorbell_physical, n->doorbell_bytes))
        return -EINVAL;
    struct mos_native_aliases aliases = {
        .fifo = __va(n->arena_pages[0]), .entries = n->fifo_entries,
        .userd = __va(n->arena_pages[n->userd_offset / 4096]), .userd_bytes = 4096,
        .doorbell = ioremap(n->doorbell_physical, n->doorbell_bytes),
        .doorbell_bytes = n->doorbell_bytes, .token = n->token};
    if (!aliases.doorbell)
        return -ENOMEM;
    if (READ_ONCE(aliases.userd[0x8c / 4]) != 0)
        return -EBUSY;
    struct m3_owner_placement placement;
    int rc = m3_gpu_placement(&placement);
    if (rc || placement.channel != n->channel)
        return rc ? rc : -EINVAL;
    native_context_aliases = aliases;
    native_context_ready = true;
    rc = start_object_owner();
    if (rc) {
        native_context_ready = false;
        return rc;
    }
    pr_info("M3_NATIVE_CONTEXT_INHERIT channel=%llx compute=%llx copy=%llx put=0 "
            "captured_model_work=0\n", n->channel, n->compute_class, n->copy_class);
    return 0;
}
int m3_generic_start(struct pci_dev *gpu) {
    int rc=role_gpu_image_wait();if(rc)return rc;
    struct m3_native_context native;
    rc=m3_gpu_native_context(&native);if(rc)return rc;
    return native_context_start(gpu,&native);
}
