/* SPDX-License-Identifier: MIT */
/* Role primitives for the unmodified replay protocol and production packets. */
#ifndef MODELOS_ROLE_GPU_PLATFORM_H
#define MODELOS_ROLE_GPU_PLATFORM_H
#include "core.h"
#include "nic-platform.h"
#include <linux/limits.h>
#include <linux/modelos_m3.h>
#include <linux/pci_regs.h>
#include <linux/sizes.h>
#include <linux/time64.h>
#include <linux/unaligned.h>
#undef pr_info
#undef pr_err
#undef pr_warn
#undef panic
void role_printf(const char *, ...) __printf(1, 2);
void role_panic(const char *, ...) __printf(1, 2) __noreturn;
#define pr_info(...) role_printf(__VA_ARGS__)
#define pr_err(...) role_printf(__VA_ARGS__)
#define pr_warn(...) role_printf(__VA_ARGS__)
#define panic(...) role_panic(__VA_ARGS__)
#define ktime_get_ns role_now_ns
#define ktime_get_real_ns role_now_ns
#define cpu_relax role_pause
#undef __va
#define __va(p) role_va(p)
#undef cond_resched
#define cond_resched() role_pause()
#define __setup(a, b)
static void usleep_range(unsigned lo, unsigned hi) { udelay(lo); }
static void msleep(unsigned ms) {
    while (ms--)
        udelay(1000);
}
/* CLFLUSHOPT flushes lines without serializing on each one; it stays ordered
 * with earlier stores to the same line, and the closing MFENCE completes all
 * of them, so a range is published the same way as with CLFLUSH. */
static bool role_flush_unordered(void) {
    static int known; /* 0 not read yet, 1 CLFLUSH only, 2 CLFLUSHOPT */
    if (!known) {
        u32 a = 7, b, c = 0, d;
        asm volatile("cpuid" : "+a"(a), "=b"(b), "+c"(c), "=d"(d));
        known = b & (1U << 23) ? 2 : 1;
    }
    return known == 2;
}
static void clflush_cache_range(void *p, unsigned n) {
    u64 a = (u64)p & ~63UL, end = (u64)p + n;
    if (role_flush_unordered())
        for (; a < end; a += 64)
            asm volatile("clflushopt (%0)" ::"r"(a) : "memory");
    else
        for (; a < end; a += 64)
            asm volatile("clflush (%0)" ::"r"(a) : "memory");
    asm volatile("mfence" ::: "memory");
}
static void *role_mapping(u64 a, u64 n) {
    return n && a < ROLE_DIRECT_LIMIT && n <= ROLE_DIRECT_LIMIT - a
               ? role_mmio_map(a, n, false)
               : NULL;
}
#define ioremap role_mapping
#define ioremap_wc(a, n) role_mmio_map(a, n, true)
static void *role_ram_map(u64 a, u64 n) {
    return role_ram_contains(a, n) ? role_va(a) : NULL;
}
#define memremap(a, n, f) role_ram_map(a, n)
#define iounmap(p) ((void)0)
#define memunmap(p) ((void)0)
#define MEMREMAP_WB 1
#define pci_iomap(p, b, n) role_pci_iomap_range(p, b, 0, n ? n : p->length[b])
static u64 pci_resource_start(struct pci_dev *p, unsigned b) { return p->bar[b]; }
static int pci_read_config_word(struct pci_dev *p, unsigned o, u16 *v) {
    *v = role_cfg_read(p->bdf, o) >> ((o & 3) * 8);
    return 0;
}
static int pci_write_config_dword(struct pci_dev *p, unsigned o, u32 v) {
    role_cfg_write(p->bdf, o, v);
    return 0;
}
static int pci_write_config_word(struct pci_dev *p, unsigned o, u16 v) {
    u32 shift = (o & 3) * 8, old = role_cfg_read(p->bdf, o);
    role_cfg_write(p->bdf, o, (old & ~(65535U << shift)) | ((u32)v << shift));
    return 0;
}
static int pci_write_config_byte(struct pci_dev *p, unsigned o, u8 v) {
    u32 shift = (o & 3) * 8, old = role_cfg_read(p->bdf, o);
    role_cfg_write(p->bdf, o, (old & ~(255U << shift)) | ((u32)v << shift));
    return 0;
}
#define pci_domain_nr(bus) 0
#define pci_name(p) "role-GPU"
#define for_each_pci_dev(p) for (p = pci_get_device(0x10de, 0x2b85, NULL); p; p = NULL)
#define dma_set_mask_and_coherent(d, m) 0
#define DMA_BIT_MASK(n) (~0ULL)
int role_gpu_msix(struct pci_dev *);
int m3_role_boot(void);
int role_gpu_image_load(void);
int role_gpu_image_progress(void);
int role_gpu_image_wait(void);
struct mos_object_id;
int role_gpu_image_acquire(struct mos_object_id *, u64 *bytes);
int role_gpu_image_put(void);
/* Model activation uses the same Move/CPU Step; retain until its terminal poll. */
int role_gpu_image_restore_post(void);
int role_gpu_image_restore_poll(void);
int role_gpu_image_release(void);
/* Each model input keeps its boot descriptor slot through the shared Move/CPU
 * port. Polling a foreign slot never consumes another Image's completion. */
/* Source descriptors are stable boot Image slots, not inferred model names.
 * Enumeration returns slot+1 or0; output is slot, device ordinal+1, bytes. */
int role_native_image_source_next(u32 after,u64 descriptor[3]);
int role_native_image_stream_open_for(u32 slot,void **reader,u64 *bytes);
int role_image_source_find(u32 kind,u32 *slot);
int role_image_source_restore_post(u32 slot);
int role_image_source_restore_poll(u32 slot);
int role_image_source_acquire(u32 slot,struct mos_object_id *,u64 *bytes);
int role_image_source_put(u32 slot);
int role_image_source_release(u32 slot);
int role_offload_source_prepare(void);
int mos_native_model_input_present(void);
int role_cpu_post(unsigned, void (*)(void *), void *, u64);
int role_cpu_done(unsigned);
u64 role_next_boundary(void);
extern bool role_has_gpu;
int mos_owner_text_profile(unsigned, u64 *);
extern const u32 *role_fixture_input, *role_fixture_output;
extern unsigned role_fixture_inputs, role_fixture_outputs;
extern u64 role_linear_phys, role_table_phys, role_tokenizer_phys, role_tokenizer_bytes;
#endif
