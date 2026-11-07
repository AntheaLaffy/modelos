/* SPDX-License-Identifier: MIT */
#include "kernel-memory.h"
#include "platform.h"
#include "strata-storage.h"
#include "../offload/moves.h"
u64 role_linear_phys, role_table_phys, role_tokenizer_phys, role_tokenizer_bytes;
const u32 *role_fixture_input, *role_fixture_output;
unsigned role_fixture_inputs, role_fixture_outputs;
const u8 *m3_boot_begin, *m3_boot_end;
struct segment {
    u32 kind, reserved;
    u64 physical, bytes, sector;
    u32 crc32, pad;
} __packed;
struct arena {
    u64 physical, bytes;
    u32 kind, reserved;
} __packed;
static struct {
    u8 magic[8];
    u32 version, crc32, segments, arenas;
    struct segment segment[8];
    struct arena arena[6];
    u8 pad[24];
} __packed __aligned(512) image;
static u32 crc_table[8][256];
static struct mos_strata_disk *prefetch_disk;
static int prefetch_slot = -1, native_slot = -1, prefetch_result;
static u64 prefetch_begin;
static bool image_timing_adapter, native_planned;
static struct mos_strata_disk *native_disk;
static struct {u64 physical,bytes;u32 crc;} native_activation;
static u32 crc32(const void *p, u64 bytes) {
    const u8 *s = p;
    u32 c;
    if (role_crc32_accelerated(p, bytes, &c))
        return c;
    c = ~0U;
    /* IEEE CRC32, slicing by eight. Preserve the disk format and check every
     * byte while breaking the former multi-GiB serial byte dependency. */
    while (bytes >= 8) {
        u32 a = get_unaligned_le32(s) ^ c, b = get_unaligned_le32(s + 4);
        c = crc_table[7][a & 255] ^ crc_table[6][(a >> 8) & 255] ^
            crc_table[5][(a >> 16) & 255] ^ crc_table[4][a >> 24] ^ crc_table[3][b & 255] ^
            crc_table[2][(b >> 8) & 255] ^ crc_table[1][(b >> 16) & 255] ^
            crc_table[0][b >> 24];
        s += 8;
        bytes -= 8;
    }
    while (bytes--)
        c = crc_table[0][(c ^ *s++) & 255] ^ (c >> 8);
    return ~c;
}
static struct {
    u64 start, end;
} claims[14];
static unsigned claim_count;
static int claim(u64 p, u64 bytes, bool resident) {
    extern char _end[];
    if (!bytes || p < role_pa(_end) || p >= ROLE_DIRECT_LIMIT ||
        bytes > ROLE_DIRECT_LIMIT - p || !role_ram_contains(p, bytes))
        return -EINVAL;
    for (unsigned i = 0; i < claim_count; i++)
        if (p < claims[i].end && claims[i].start < p + bytes)
            return -EINVAL;
    claims[claim_count++] = (typeof(claims[0])){p, p + bytes};
    int rc = resident ? mos_role_memory_import(p, bytes, 4) : 0;
    if (!rc)
        pr_info("ROLE_IMAGE_RAM physical=0x%llx bytes=%llu reserved=%u e820_ram=1\n",
                p, bytes, resident);
    return rc;
}
/* Only the boot owner drives this Step, between GPU protocol operations.
 * The payload is not visible to restore until its Move and CRC have fenced. */
int role_gpu_image_progress(void) {
    if (!prefetch_disk)
        return prefetch_result;
    int rc = mos_offload_image_poll();
    if (!rc)
        return 0;
    u64 read_end = role_now_ns();
    struct segment *s = &image.segment[prefetch_slot];
    if (rc > 0 && crc32(role_va(s->physical), s->bytes) != s->crc32)
        rc = -EIO;
    if (rc > 0) {
        u64 end = role_now_ns();
        pr_info("ROLE_GPU_DISK_MOVE slot=%d shared_object_memory=1 step=1\n", prefetch_slot);
        pr_info("ROLE_GPU_DISK kind=3 bytes=%llu elapsed_ns=%llu read_ns=%llu crc_ns=%llu "
                "crc32=pass continuation_ns=0 overlap_gpu_boot=1\n", s->bytes,
                end - prefetch_begin, read_end - prefetch_begin, end - read_end);
        rc = 0;
    }
    prefetch_result = rc;
    if (mos_offload_image_unbind())
        role_panic("ROLE_IMAGE_PREFETCH_UNCERTAIN\n");
    mos_strata_disk_close(prefetch_disk);
    prefetch_disk = NULL;
    return rc;
}
int role_gpu_image_wait(void) {
    while (prefetch_disk) {
        int rc = role_gpu_image_progress();
        if (rc)
            return rc;
        role_pause();
    }
    return prefetch_result;
}
static int native_image_crc(void *context,mos_u32 first) {
    typeof(native_activation) *activation=context;
    return first || crc32(role_va(activation->physical),activation->bytes)!=activation->crc ? -EIO : 0;
}
/* The serialized model owner retains the sole metadata port and context
 * through this Move->CPU Step. The existing bootstrap namespace pins its
 * immutable geometry; no timing-pack reader may run beside it. */
int role_gpu_image_restore_post(void) {
    if(native_slot<0 || native_disk)return -EBUSY;
    u64 address,bytes;
    if(!mos_offload_image_location(native_slot,&address,&bytes))return -EBUSY;
    int rc=role_gpu_image_wait();if(rc)return rc;
    rc=mos_strata_disk_open(image_timing_adapter?"boot":"vda",&native_disk);if(rc)return rc;
    rc=mos_offload_image_bind(native_disk);if(rc)goto close;
    const struct segment *s=&image.segment[native_slot];
    if(!native_planned) {
        rc=mos_offload_image_reserve(native_slot,s->sector*512,0,ALIGN(s->bytes,512));
        if(rc)goto unbind;
        native_planned=true;
    }
    rc=mos_offload_image_target(native_slot,&address,&bytes);if(rc)goto unbind;
    if(bytes!=ALIGN(s->bytes,512)){rc=-EINVAL;goto unbind;}
    native_activation=(typeof(native_activation)){address,s->bytes,s->crc32};
    rc=mos_offload_image_post_cpu(native_slot,native_image_crc,&native_activation);
    if(!rc)return 0;
unbind:
    /* A rejected post accepted no Op; its destination remains reserved for
     * the same Image. A fenced terminal result is handled only by poll. */
    if(mos_offload_image_unbind())return -EIO;
close:
    mos_strata_disk_close(native_disk);native_disk=NULL;return rc;
}
int role_gpu_image_restore_poll(void) {
    if(!native_disk)return -EINVAL;
    int rc=mos_offload_image_poll();if(!rc)return 0;
    native_planned=false;
    if(mos_offload_image_unbind())return -EIO;
    mos_strata_disk_close(native_disk);native_disk=NULL;
    if(rc>0)pr_info("ROLE_NATIVE_IMAGE_RESTORE_PASS slot=%d source_bytes=%llu move_ops=1 crc_cpu_ops=1 fenced=1\n",
                   native_slot,image.segment[native_slot].bytes);
    return rc;
}
int role_gpu_image_acquire(struct mos_object_id *object, u64 *bytes) {
    if (!object || !bytes || prefetch_slot < 0)
        return -EINVAL;
    int rc = role_gpu_image_wait();
    if (rc) return rc;
    int slot = native_slot >= 0 ? native_slot : prefetch_slot;
    rc = mos_offload_image_acquire(slot, object);
    if(rc && native_slot>=0) {
        /* Resident-but-borrowed is Busy, not permission to overwrite it. */
        u64 address,capacity;
        if(!mos_offload_image_location(slot,&address,&capacity))return rc;
        rc=role_gpu_image_restore_post();if(rc)return rc;
        do {rc=role_gpu_image_restore_poll();if(!rc)role_pause();} while(!rc);
        if(rc<0)return rc;
        rc=mos_offload_image_acquire(slot,object);
    }
    if (!rc) *bytes = image.segment[slot].bytes;
    return rc;
}
int role_gpu_image_put(void) {
    return prefetch_slot < 0 ? -EINVAL : mos_offload_image_put(native_slot >= 0 ? native_slot : prefetch_slot);
}
/* Only the dedicated native input is disposable. The captured bootstrap
 * payload stays resident because graph resume still reads its reset bytes. */
int role_gpu_image_release(void) {
    if(native_slot<0)return 0;
    if(native_disk || native_planned)return -EBUSY;
    u64 before=mos_role_memory_free_bytes();
    int rc=mos_offload_image_release(native_slot);if(rc)return rc;
    u64 freed=mos_role_memory_free_bytes()-before;
    if(freed!=ALIGN(image.segment[native_slot].bytes,512))return -EIO;
    pr_info("ROLE_NATIVE_IMAGE_RELEASE bytes=%llu free_delta=%llu all_users_fenced=1\n",
            image.segment[native_slot].bytes,freed);
    return 0;
}
/* An additional boot-device adapter may carry the canonical metadata while
 * vda remains the immutable model timing pack. Common single-disk boots do
 * no extra PCI scan. CRC/geometry failures on a recognized Image still reject
 * that Image; only an unrecognized first medium selects the boot adapter. */
static int image_open(struct mos_strata_disk **result) {
    struct mos_strata_disk *disk;
    int rc=mos_strata_disk_open("vda",&disk);if(rc)return rc;
    rc=mos_strata_disk_read(disk,0,&image,512);
    if(rc){mos_strata_disk_close(disk);return rc;}
    if(memcmp(image.magic,"MOSGPU01",8)) {
        mos_strata_disk_close(disk);
        rc=mos_strata_disk_open("boot",&disk);if(rc)return rc;
        rc=mos_strata_disk_read(disk,0,&image,512);
        if(rc){mos_strata_disk_close(disk);return rc;}
        pr_info("ROLE_IMAGE_BOOT_ADAPTER timing_preserved=1 metadata=nvme\n");
        image_timing_adapter=true;
    }
    *result=disk;return 0;
}
int role_gpu_image_load(void) {
    static_assert(sizeof(image) == 512);
    for (unsigned i = 0; i < 256; i++) {
        u32 c = i;
        for (unsigned b = 0; b < 8; b++)
            c = (c >> 1) ^ (0xedb88320U & -(c & 1));
        crc_table[0][i] = c;
    }
    for (unsigned i = 0; i < 256; i++) {
        u32 c = crc_table[0][i];
        for (unsigned lane = 1; lane < 8; lane++) {
            c = crc_table[0][c & 255] ^ (c >> 8);
            crc_table[lane][i] = c;
        }
    }
    struct mos_strata_disk *disk;
    int rc = image_open(&disk);
    if (rc)
        return rc;
    u32 crc = image.crc32;
    image.crc32 = 0;
    if (memcmp(image.magic, "MOSGPU01", 8) || image.version != 1 || (image.segments != 5 && image.segments != 6) ||
        image.arenas != 4 || crc32(&image, 512) != crc) {
        rc = -EINVAL;
        goto out;
    }
    for (unsigned i = 0; i < image.arenas; i++) {
        struct arena *a = &image.arena[i];
        if ((a->kind == 1 && (role_linear_phys || a->bytes < MOS_TEXT_LINEAR_BYTES)) ||
            (a->kind == 2 && (role_table_phys || a->bytes < MOS_TEXT_TABLE_BYTES))) {
            rc = -EINVAL;
            goto out;
        }
        if (a->reserved || claim(a->physical, a->bytes, true)) {
            rc = -EINVAL;
            goto out;
        }
        if (a->kind == 1)
            role_linear_phys = a->physical;
        else if (a->kind == 2)
            role_table_phys = a->physical;
        else if (a->kind != 4) {
            rc = -EINVAL;
            goto out;
        }
    }
    if (!role_linear_phys || !role_table_phys) {
        rc = -EINVAL;
        goto out;
    }
    rc = mos_offload_image_bind(disk);
    if (rc)
        goto out;
    for (unsigned i = 0; i < image.segments; i++) {
        struct segment *s = &image.segment[i];
        if (s->reserved || s->pad || s->physical & 511 || !s->sector ||
            !s->bytes || s->bytes > ~0ULL - 511 ||
            claim(s->physical, ALIGN(s->bytes, 512), false) ||
            s->sector > ~0ULL / 512 ||
            mos_offload_image_reserve(i, s->sector * 512, s->physical, ALIGN(s->bytes, 512))) {
            rc = -EINVAL;
            goto out;
        }
    }
    for (unsigned i = 0; i < image.segments; i++) {
        struct segment *s = &image.segment[i];
        if(s->kind==6) {
            if(native_slot>=0){rc=-EINVAL;goto out;}
            native_slot=i;native_planned=true;
            if(role_has_gpu)pr_info("ROLE_NATIVE_IMAGE_PARKED slot=%u bytes=%llu tier=disk\n",i,s->bytes);
            continue;
        }
        if (!role_has_gpu && (s->kind == 3 || s->kind == 4))
            continue;
        if (s->kind == 3) {
            if (s->physical != 0x100000000ULL) {
                rc = -EINVAL;
                goto out;
            }
            prefetch_slot = i;
            continue;
        }
        u64 begin = role_now_ns(), read_end;
        if (s->kind == 5) {
            struct offload_expert_activation activation = {role_va(s->physical), s->bytes, s->crc32};
            rc = mos_offload_image_load_cpu(i, offload_expert_activation_task, &activation, &read_end);
        } else {
            rc = mos_offload_image_load(i);
            read_end = role_now_ns();
        }
        if (rc)
            goto out;
        u64 load_end = role_now_ns();
        /* The CPU continuation verified its payload before any expert math. */
        if (s->kind != 5 && crc32(role_va(s->physical), s->bytes) != s->crc32) {
            rc = -EIO;
            goto out;
        }
        u64 crc_end = s->kind == 5 ? load_end : role_now_ns();
        if (s->kind == 2) {
            const u32 *v = role_va(s->physical);
            if (s->bytes < 8 || v[0] > 2048 || v[1] > 2048 ||
                s->bytes != 8 + 4UL * (v[0] + v[1])) {
                rc = -EINVAL;
                goto out;
            }
            role_fixture_inputs = v[0];
            role_fixture_outputs = v[1];
            role_fixture_input = v + 2;
            role_fixture_output = v + 2 + v[0];
        } else if (s->kind == 1) {
            role_tokenizer_phys = s->physical;
            role_tokenizer_bytes = s->bytes;
        } else if (s->kind == 4) {
            m3_boot_begin = role_va(s->physical);
            m3_boot_end = m3_boot_begin + s->bytes;
        } else if (s->kind == 5) {
            rc = offload_ple_probe(disk, s->sector * 512, role_va(s->physical), s->bytes);
            if (rc)
                goto out;
            rc = offload_source_metadata(role_va(s->physical), s->bytes);
            if (rc)
                goto out;
        } else {
            rc = -EINVAL;
            goto out;
        }
        pr_info("ROLE_GPU_DISK_MOVE slot=%u shared_object_memory=1 step=1\n", i);
        if (s->kind == 5)
            pr_info("ROLE_IMAGE_STEP_PASS move_ops=1 cpu_ops=1 shared_object_memory=1\n");
        pr_info("ROLE_GPU_DISK kind=%u bytes=%llu elapsed_ns=%llu read_ns=%llu crc_ns=%llu "
                "crc32=pass continuation_ns=%llu\n",
                s->kind, s->bytes, crc_end - begin, read_end - begin, crc_end - load_end,
                s->kind == 5 ? load_end - read_end : 0);
    }
    rc = role_tokenizer_bytes && role_fixture_inputs && (!role_has_gpu || m3_boot_begin)
             ? 0
             : -EINVAL;
    if (!rc && role_has_gpu) {
        if (prefetch_slot < 0) {
            rc = -EINVAL;
            goto out;
        }
        rc = mos_offload_image_post(prefetch_slot);
        if (rc)
            goto out;
        prefetch_begin = role_now_ns();
        prefetch_disk = disk;
        return role_gpu_image_progress();
    }
out:
    mos_offload_image_unbind();
    mos_strata_disk_close(disk);
    return rc;
}
int role_offload_source_prepare(void) {
    return role_offload_source_probe(image_timing_adapter);
}

/* Runtime model Image lifetime, independent of tokenizer/boot/fixture Images.
 * Every new load goes through the same disk Move and CRC publication fence. */
int role_model_image_release(void) {
    if (!role_has_gpu) return 0;
    if (prefetch_disk || prefetch_slot < 0) return -EBUSY;
    return mos_offload_image_release(prefetch_slot);
}
int role_model_image_post(void) {
    if (!role_has_gpu) return 0;
    if (prefetch_disk || prefetch_slot < 0) return -EBUSY;
    struct mos_strata_disk *disk;
    int rc = mos_strata_disk_open("vda", &disk);
    if (rc) return rc;
    rc = mos_offload_image_bind(disk);
    if (rc) { mos_strata_disk_close(disk); return rc; }
    struct segment *s = &image.segment[prefetch_slot];
    rc = mos_offload_image_reserve(prefetch_slot, s->sector * 512, s->physical,
                                    ALIGN(s->bytes, 512));
    if (!rc) rc = mos_offload_image_post(prefetch_slot);
    if (rc) {
        mos_offload_image_unbind(); mos_strata_disk_close(disk); return rc;
    }
    prefetch_begin = role_now_ns(); prefetch_disk = disk;
    return 0;
}
int role_model_image_poll(void) {
    if (!role_has_gpu) return 1;
    int rc = role_gpu_image_progress();
    return rc ? rc : prefetch_disk ? 0 : 1;
}
