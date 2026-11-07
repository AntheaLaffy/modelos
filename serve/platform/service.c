/* SPDX-License-Identifier: MIT */
#include "platform.h"
#include "../hw/m3/runtime.h"
int modelos_serve_prepare(void);
int modelos_serve_worker(unsigned);
int mos_native_fixture_run(void);
bool role_has_gpu;
void __noreturn role_service(void) {
    u64 start = role_now_ns(), stage = start, end;
    for (u32 bdf = 0; bdf < 65536; bdf++)
        if (role_cfg_read(bdf, 0) == 0x2b8510deU) {
            role_has_gpu = true;
            break;
        }
    role_memory_init();
    int rc = role_gpu_image_load();
    if (rc)
        role_panic("ROLE_GPU_IMAGE_ERROR %d\n", rc);
    end = role_now_ns();
    pr_info("ROLE_STARTUP phase=image_metadata elapsed_ns=%llu total_ns=%llu\n", end-stage, end-start);
    stage = end;
    rc = role_has_gpu ? m3_role_boot() : 0;
    if (rc)
        role_panic("ROLE_GPU_BOOT_ERROR %d\n", rc);
    end = role_now_ns();
    pr_info("ROLE_STARTUP phase=gpu_boot_restore elapsed_ns=%llu total_ns=%llu\n", end-stage, end-start);
    stage = end;
    if (role_has_gpu && (rc = mos_native_fixture_run()))
        role_panic("ROLE_GPU_NATIVE_ERROR %d\n", rc);
    if ((rc = role_offload_source_prepare()))
        role_panic("ROLE_OFFLOAD_SOURCE_ERROR %d\n", rc);
    struct m3_native_context native;
    if (role_has_gpu && !m3_gpu_native_context(&native)) {
        /* Component-only inputs must never enter serving. The canonical Image
         * contains semantic inputs for the source-defined whole-model engine. */
        pr_info("ROLE_NATIVE_COMPONENTS_READY full_step=0\n");
        int present=mos_native_model_input_present();
        if(present<0)role_panic("ROLE_NATIVE_MODEL_INPUT_ERROR %d\n",present);
        if(!present)role_panic("ROLE_NATIVE_MODEL_ENGINE_REQUIRED\n");
    }
    end = role_now_ns();
    pr_info("ROLE_STARTUP phase=native_acceptance elapsed_ns=%llu total_ns=%llu\n", end-stage, end-start);
    stage = end;
    rc = modelos_serve_prepare();
    if (rc)
        role_panic("ROLE_GPU_OWNER_ERROR %d\n", rc);
    end = role_now_ns();
    pr_info("ROLE_STARTUP phase=text_owner elapsed_ns=%llu total_ns=%llu\n", end-stage, end-start);
    modelos_serve_worker(0);
    role_panic("ROLE_GPU_OWNER_RETURN\n");
}
/* MSI-X only wakes the owner. Protocol/completion handling remains polled. */
int role_gpu_msix(struct pci_dev *p) {
    unsigned cap = pci_find_capability(p, 17);
    if (!cap)
        return -ENOTSUPP;
    u32 control = role_cfg_read(p->bdf, cap), table = role_cfg_read(p->bdf, cap + 4),
        n = ((control >> 16) & 2047) + 1;
    if (n > 32)
        return -EINVAL;
    volatile u32 *entries = role_pci_iomap_range(p, table & 7, table & ~7U, n * 16);
    if (!entries)
        return -EINVAL;
    u32 address = 0xfee00000 | ((*(volatile u32 *)role_va(0xfee00020) >> 24) << 12);
    for (unsigned i = 0; i < n; i++) {
        volatile u32 *e = entries + 4 * i;
        e[3] = 1;
        e[0] = address;
        e[1] = 0;
        e[2] = 0xf1;
        e[3] = 0;
    }
    asm volatile("mfence" ::: "memory");
    role_cfg_write(p->bdf, cap, (control | 0x80000000U) & ~0x40000000U);
    pci_intx(p, 0);
    pr_info("ROLE_GPU_MSIX vectors=%u wake_only=1\n", n);
    return 0;
}
