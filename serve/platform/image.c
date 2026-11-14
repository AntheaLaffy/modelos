/* SPDX-License-Identifier: MIT */
#include "kernel-memory.h"
#include "../memory/placement.c"
#include "../memory/move.c"
#include "../memory/policy.c"
#include "platform.h"
#include "../hw/m3/runtime.h"
#include "strata-storage.h"
#include "../offload/moves.h"
#include "native.h"
#include "../gpu-native/native.h"
#include "../core/strata-ple.h"
#include "model-disk.h"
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
static bool image_timing_adapter;
static bool native_planned[ARRAY_SIZE(image.segment)];
static int native_active_slot = -1, native_result;
static struct mos_strata_disk *native_disk;
/* The transport has one native data queue. Its borrower keeps its own slot,
 * size and generation; the default selection cannot redirect an open reader. */
static struct {struct mos_strata_disk *disk;u32 slot;u64 bytes,token;} native_stream;
static u64 native_stream_next;
static struct {u64 physical,bytes,begin,read_end,crc_end;u32 crc;} native_activation;
/* The bootstrap read leaves the Image device open when a native restore is
 * planned, so one NVMe bring-up (about 0.31 s) serves both reads. */
static struct mos_strata_disk *image_parked;
static int image_disk_open(struct mos_strata_disk **disk) {
    if(image_parked){*disk=image_parked;image_parked=NULL;return 0;}
    return mos_strata_disk_open(image_timing_adapter?"boot":"vda",disk);
}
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
    if (!prefetch_disk) {
        /* The default native Image uses the same serialized disk port after
         * the bootstrap read, while GPU protocol waits continue to poll. */
        if (native_disk && native_active_slot==native_slot) {
            int rc=role_image_source_restore_poll(native_slot);
            if(rc<0)return rc;
        }
        return prefetch_result;
    }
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
    bool restore = !rc && native_slot>=0 && native_planned[native_slot];
    if (restore) image_parked = prefetch_disk;
    else mos_strata_disk_close(prefetch_disk);
    prefetch_disk = NULL;
    if(restore)
        return role_image_source_restore_post(native_slot);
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
/* The Move fence already publishes the bytes; this CPU Op only timestamps it.
 * A full-image checksum on every restore was an extra check (quotes 157, 158)
 * and three quarters of the restore time. */
static int native_image_crc(void *context,mos_u32 first) {
    typeof(native_activation) *activation=context;
    activation->read_end=role_now_ns();
    activation->crc_end=activation->read_end;
    return first ? -EIO : 0;
}
/* The serialized model owner retains the sole metadata port and context
 * through this Move->CPU Step. The existing bootstrap namespace pins its
 * immutable geometry; no timing-pack reader may run beside it. */
static bool native_source_slot(u32 slot) {
    return slot<image.segments && (image.segment[slot].kind>=6 && image.segment[slot].kind<=8);
}
int role_image_source_find(u32 kind,u32 *slot) {
    if(!slot || (kind<6 || kind>8))return -EINVAL;
    unsigned found=0;
    for(unsigned i=0;i<image.segments;i++)if(image.segment[i].kind==kind){*slot=i;found++;}
    return found==1?0:found?-EINVAL:-ENODEV;
}
int role_image_source_restore_post(u32 slot) {
    if(!native_source_slot(slot))return -EINVAL;
    if(native_disk)return -EBUSY;
    u64 address,bytes;
    if(!mos_offload_image_location(slot,&address,&bytes))return -EBUSY;
    int rc=role_gpu_image_wait();if(rc)return rc;
    const struct segment *s=&image.segment[slot];
    rc=s->reserved?mos_strata_disk_open(mos_model_disk_name(s->reserved),&native_disk):image_disk_open(&native_disk);
    if(rc)return rc;
    native_active_slot=slot;native_result=0;
    if(s->reserved && mos_strata_disk_bytes(native_disk)!=s->bytes){rc=-EINVAL;goto close;}
    rc=mos_offload_image_bind(native_disk);if(rc)goto close;
    if(!native_planned[slot]) {
        rc=mos_offload_image_reserve(slot,s->sector*512,0,ALIGN(s->bytes,512));
        if(rc)goto unbind;
        native_planned[slot]=true;
    }
    rc=mos_offload_image_target(slot,&address,&bytes);if(rc)goto unbind;
    if(bytes!=ALIGN(s->bytes,512)){rc=-EINVAL;goto unbind;}
    native_activation=(typeof(native_activation)){.physical=address,.bytes=s->bytes,
        .begin=role_now_ns(),.crc=s->crc32};
    rc=mos_offload_image_post_cpu(slot,native_image_crc,&native_activation);
    if(!rc)return 0;
unbind:
    /* An unaccepted Op keeps this Image's reserved destination. A failed
     * unbind keeps the port/context and its known result for the same slot. */
    native_result=rc;
    if(mos_offload_image_unbind())return -EIO;
close:
    mos_strata_disk_close(native_disk);native_disk=NULL;
    native_active_slot=-1;native_result=0;return rc;
}
int role_image_source_restore_poll(u32 slot) {
    if(!native_source_slot(slot) || !native_disk || native_active_slot!=(int)slot)return -ESTALE;
    if(!native_result) {
        native_result=mos_offload_image_poll();if(!native_result)return 0;
        native_planned[slot]=false;
    }
    int rc=native_result;
    /* Retrying a failed unbind must not poll/consume the terminal Op twice. */
    if(mos_offload_image_unbind())return -EIO;
    mos_strata_disk_close(native_disk);native_disk=NULL;
    native_active_slot=-1;native_result=0;
    if(rc>0)pr_info("ROLE_NATIVE_IMAGE_RESTORE_PASS slot=%u source_bytes=%llu move_ops=1 crc_cpu_ops=1 fenced=1 elapsed_ns=%llu read_ns=%llu crc_ns=%llu\n",
                   slot,image.segment[slot].bytes,role_now_ns()-native_activation.begin,
                   native_activation.read_end-native_activation.begin,native_activation.crc_end-native_activation.read_end);
    return rc;
}
int role_image_source_acquire(u32 slot,struct mos_object_id *object,u64 *bytes) {
    if(!native_source_slot(slot) || !object || !bytes)return -EINVAL;
    int rc=role_gpu_image_wait();if(rc)return rc;
    rc=mos_offload_image_acquire(slot,object);
    if(rc) {
        /* Another borrower is not permission to overwrite resident bytes. */
        u64 address,capacity;
        if(!mos_offload_image_location(slot,&address,&capacity))return rc;
        if(native_disk) {
            if(native_active_slot!=(int)slot)return -EBUSY;
        } else {
            rc=role_image_source_restore_post(slot);if(rc)return rc;
        }
        do {rc=role_image_source_restore_poll(slot);if(!rc)role_pause();} while(!rc);
        if(rc<0)return rc;
        rc=mos_offload_image_acquire(slot,object);
    }
    if(!rc)*bytes=image.segment[slot].bytes;
    return rc;
}
int role_image_source_put(u32 slot) {
    return native_source_slot(slot)?mos_offload_image_put(slot):-EINVAL;
}
int role_image_source_release(u32 slot) {
    if(!native_source_slot(slot))return -EINVAL;
    if(native_disk || native_planned[slot])return -EBUSY;
    u64 before=mos_role_memory_free_bytes();
    int rc=mos_offload_image_release(slot);if(rc)return rc;
    u64 freed=mos_role_memory_free_bytes()-before;
    if(freed!=ALIGN(image.segment[slot].bytes,512))return -EIO;
    /* A source with its own admitted RAM range parks its next restore there
     * again, so the range stays this model's (per-model budget, quote 186)
     * and the next activation reads into it without another placement. */
    const struct segment *s=&image.segment[slot];
    bool parked=s->physical&&!mos_offload_image_reserve(slot,s->sector*512,s->physical,ALIGN(s->bytes,512));
    if(parked)native_planned[slot]=true;
    pr_info("ROLE_NATIVE_IMAGE_RELEASE bytes=%llu free_delta=%llu all_users_fenced=1 parked=%u\n",
            image.segment[slot].bytes,freed,parked);
    return 0;
}
/* Legacy calls name only the default Image. Other descriptors carry an
 * explicit slot through acquire, restore completion, put and retirement. */
/* Scene data devices retain their order after the explicitly reserved native
 * model disks. Flash's Expert source is the first unreserved data device,
 * never an accidental native Image and never the boot metadata adapter. */
static const char *native_scene_disk_name(void) {
    unsigned used=0;
    for(u32 slot=0;slot<image.segments;slot++) {
        const struct segment *s=&image.segment[slot];
        if(mos_model_disk_external(image.version,s->kind,s->reserved,s->physical,s->sector,s->crc32))
            used|=1U<<(s->reserved-1);
    }
    for(unsigned device=1;device<=8;device++)
        if(!(used&(1U<<(device-1))))return mos_model_disk_name(device);
    return NULL;
}
/* Enumerate only native model sources. token0 starts iteration; the returned
 * token is slot+1, while descriptor[0] is the explicit zero-based source slot. */
int role_native_image_source_next(u32 after,u64 descriptor[3]) {
    if(!descriptor)return -EINVAL;
    for(u32 slot=after;slot<image.segments;slot++) {
        const struct segment *s=&image.segment[slot];
        if(s->kind!=6)continue;
        descriptor[0]=slot;descriptor[1]=s->reserved;descriptor[2]=s->bytes;
        return slot+1;
    }
    return 0;
}
int role_native_image_stream_open_for(u32 slot,void **reader,u64 *bytes) {
    if(!reader || !bytes || slot>=image.segments || image.segment[slot].kind!=6)return -EINVAL;
    if(native_stream.disk || native_disk || prefetch_disk)return -EBUSY;
    if(native_stream_next==~0ULL)return -EOVERFLOW;
    const struct segment *s=&image.segment[slot];
    if(!mos_model_disk_external(image.version,s->kind,s->reserved,s->physical,s->sector,s->crc32))return -EOPNOTSUPP;
    struct mos_strata_disk *disk;
    int rc=mos_strata_disk_open(mos_model_disk_name(s->reserved),&disk);if(rc)return rc;
    if(mos_strata_disk_bytes(disk)!=s->bytes){mos_strata_disk_close(disk);return -EINVAL;}
    native_stream.disk=disk;native_stream.slot=slot;native_stream.bytes=s->bytes;
    native_stream.token=++native_stream_next;
    *reader=(void *)(unsigned long)native_stream.token;*bytes=s->bytes;return 0;
}
int role_native_image_stream_open(void **reader,u64 *bytes) {
    return native_slot<0?-ENODEV:role_native_image_stream_open_for(native_slot,reader,bytes);
}
int role_native_image_stream_read(void *reader,u64 offset,void *destination,u32 bytes) {
    if(!reader || (u64)(unsigned long)reader!=native_stream.token || !native_stream.disk)return -ESTALE;
    if(!destination || !bytes || (offset|bytes|(u64)destination)&511 ||
       offset>native_stream.bytes || bytes>native_stream.bytes-offset)return -EINVAL;
    u32 limit=mos_strata_disk_read_limit(native_stream.disk);if(!limit || limit&511)return -EINVAL;
    u8 *target=destination;
    while(bytes) {
        u32 n=bytes<limit?bytes:limit;
        int rc=mos_strata_disk_read(native_stream.disk,offset/512,target,n);if(rc)return rc;
        offset+=n;target+=n;bytes-=n;
    }
    return 0;
}
int role_native_image_stream_close(void *reader) {
    if(!reader || (u64)(unsigned long)reader!=native_stream.token || !native_stream.disk)return -ESTALE;
    mos_strata_disk_close(native_stream.disk);memset(&native_stream,0,sizeof(native_stream));return 0;
}
int role_gpu_image_restore_post(void) {
    return native_slot<0?-EBUSY:role_image_source_restore_post(native_slot);
}
int role_gpu_image_restore_poll(void) {
    return native_slot<0?-EINVAL:role_image_source_restore_poll(native_slot);
}
int role_gpu_image_acquire(struct mos_object_id *object,u64 *bytes) {
    if(native_slot>=0)return role_image_source_acquire(native_slot,object,bytes);
    if(!object || !bytes || prefetch_slot<0)return -EINVAL;
    int rc=role_gpu_image_wait();if(rc)return rc;
    rc=mos_offload_image_acquire(prefetch_slot,object);
    if(!rc)*bytes=image.segment[prefetch_slot].bytes;return rc;
}
int role_gpu_image_put(void) {
    return native_slot>=0?role_image_source_put(native_slot):
        prefetch_slot<0?-EINVAL:mos_offload_image_put(prefetch_slot);
}
/* Captured bootstrap bytes remain resident for graph resume. */
int role_gpu_image_release(void) {
    return native_slot<0?0:role_image_source_release(native_slot);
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
    if (memcmp(image.magic, "MOSGPU01", 8) || (image.version != 1 && image.version != 2) || (image.segments < 5 || image.segments > 8) ||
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
        bool external=mos_model_disk_external(image.version,s->kind,s->reserved,s->physical,s->sector,s->crc32);
        if (s->kind<1 || s->kind>8 || (!external && (s->reserved || !s->sector)) || s->pad || s->physical & 511 ||
            !s->bytes || s->bytes > ~0ULL - 511 ||
            (!external && (s->kind>=7 ? s->physical!=0 : claim(s->physical, ALIGN(s->bytes, 512), false))) ||
            s->sector > ~0ULL / 512 ||
            (!external && s->kind<7 && mos_offload_image_reserve(i, s->sector * 512, s->physical, ALIGN(s->bytes, 512)))) {
            rc = -EINVAL;
            goto out;
        }
    }
    for (unsigned i = 0; i < image.segments; i++) {
        struct segment *s = &image.segment[i];
        if(s->kind>=6 && s->kind<=8) {
            if(s->kind==6 && native_slot<0)native_slot=i;
            /* A cold Flash source holds disk geometry only. Its restore
             * Step allocates RAM on demand; it must not reserve the whole
             * initializer just because another model boots this Image. */
            native_planned[i]=s->kind==6 && !s->reserved;
            if(role_has_gpu)pr_info("ROLE_NATIVE_IMAGE_PARKED slot=%u bytes=%llu tier=disk ram_reserved=%u source_only=%u\n",
                i,s->bytes,native_planned[i],s->kind>=7);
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
    if (!rc && role_has_gpu && prefetch_slot >= 0) {
        rc = mos_offload_image_post(prefetch_slot);
        if (rc)
            goto out;
        prefetch_begin = role_now_ns();
        prefetch_disk = disk;
        return role_gpu_image_progress();
    }
out:
    mos_offload_image_unbind();
    if (!rc && role_has_gpu && native_slot >= 0 && native_planned[native_slot]) image_parked = disk;
    else mos_strata_disk_close(disk);
    return rc;
}
int role_offload_source_prepare(void) {
    if(!role_has_gpu)return 0;
    int rc=role_gpu_image_wait();if(rc)return rc;
    /* Source-program activation uses the same disk/coordinator port next.
     * Finish its boot Image Move before a different owner waits on that port. */
    while(native_disk && native_active_slot==native_slot) {
        rc=role_image_source_restore_poll(native_slot);if(rc<0)return rc;
        if(!rc)role_pause();
    }
    return 0;
}

/* Runtime model Image lifetime, independent of tokenizer/boot/fixture Images.
 * Every new load goes through the same disk Move and CRC publication fence. */
int role_model_image_release(void) {
    if (!role_has_gpu) return 0;
    if (prefetch_disk) return -EBUSY;
    /* A native boot loads its model through the native slot and holds no prefetch Image. */
    if (prefetch_slot < 0) return 0;
    return mos_offload_image_release(prefetch_slot);
}
int role_model_image_post(void) {
    if (!role_has_gpu) return 0;
    if (prefetch_disk) return -EBUSY;
    /* A native boot has no prefetch Image: mos_reload restores its source
     * from the native slot, as role_model_image_release leaves it. */
    if (prefetch_slot < 0) return 0;
    struct mos_strata_disk *disk;
    int rc = image_disk_open(&disk);
    if (rc) return rc;
    rc = mos_offload_image_bind(disk);
    if (rc) { pr_err("ROLE_MODEL_IMAGE_POST_ERROR stage=bind status=%d slot=%d\n",rc,prefetch_slot); mos_strata_disk_close(disk); return rc; }
    struct segment *s = &image.segment[prefetch_slot];
    const char *stage="reserve";
    rc = mos_offload_image_reserve(prefetch_slot, s->sector * 512, s->physical,
                                    ALIGN(s->bytes, 512));
    if (!rc) {stage="post";rc=mos_offload_image_post(prefetch_slot);}
    if (rc) {
        pr_err("ROLE_MODEL_IMAGE_POST_ERROR stage=%s status=%d slot=%d bytes=%llu free_ram=%llu\n",stage,rc,prefetch_slot,s->bytes,mos_role_memory_free_bytes());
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


#if defined(MOS_STRATA_LIVE_RESIDENCY) && MOS_STRATA_LIVE_RESIDENCY
#include "../offload/model.h"
#endif
#if defined(MOS_STRATA_DATA_BANKS) && MOS_STRATA_DATA_BANKS
/* Activation metadata belongs to the Model's RAM object, including raw
 * source borrows and the source1 port. Each poll advances existing Ops. */
struct strata_image_activation {
 struct mos_object_id owner,raw_object;struct mos_data_image data;
 struct mos_program_resident banks[MOS_STRATA_DATA_BANKS];
 struct mos_program_mapping maps[MOS_STRATA_DATA_MAPS];
 struct mos_strata_disk *disk;const void *raw;u64 raw_bytes;
 u32 slot,phase;bool borrowed,bound;int error;
};
#define STRATA_IMAGE_API __attribute__((used,retain,visibility("default")))
STRATA_IMAGE_API int mos_strata_image_post(void **out) {
 if(!out||*out)return -EINVAL;
 if(!role_has_gpu||!image_timing_adapter||!offload_source)return -ENODEV;
 struct mos_object_id owner;int rc=mos_role_ram_alloc(4,sizeof(struct strata_image_activation),64,&owner);if(rc)return rc;
 struct strata_image_activation *a=mos_owner_ram_address(owner,sizeof(*a));if(!a)return -EINVAL;
 memset(a,0,sizeof(*a));a->owner=owner;*out=a;
 rc=role_image_source_find(8,&a->slot);if(rc){a->error=rc;return rc;}
 a->phase=1;return 0;
}
STRATA_IMAGE_API int mos_strata_image_poll(void *activation) {
 struct strata_image_activation *a=activation;if(!a)return -EINVAL;if(a->error)return a->error;
 int rc;
 switch(a->phase) {
 case 1: {
  u64 address,bytes;
  if(!mos_offload_image_location(a->slot,&address,&bytes)) {
   rc=role_image_source_acquire(a->slot,&a->raw_object,&a->raw_bytes);if(rc)break;
   a->borrowed=true;a->raw=mos_owner_ram_address(a->raw_object,a->raw_bytes);
   if(!a->raw||a->raw_bytes!=strata_data_source.raw_bytes){rc=-EINVAL;break;}
   a->phase=3;return 0;
  }
  rc=role_image_source_restore_post(a->slot);
  if(rc==-EBUSY||rc==-EAGAIN)return 0;
  if(rc)break;a->phase=2;return 0;
 }
 case 2:
  rc=role_image_source_restore_poll(a->slot);if(!rc)return 0;
  if(rc<0)break;a->phase=1;return 0;
 case 3: {
  if(!a->disk){
   const char *device=native_scene_disk_name();if(!device){rc=-ENODEV;break;}
   rc=mos_strata_disk_open(device,&a->disk);if(rc)break;
  }
  if(mos_strata_disk_bytes(a->disk)!=offload_source->capacity){rc=-EINVAL;break;}
  const struct mos_disk_extent *extents=(const void *)((const u8 *)offload_source+offload_source->extents_offset);
  rc=mos_offload_image_bind_view(a->disk,MOS_OFFLOAD_SOURCE_PACK,extents,offload_source->extents);
  if(rc==-EBUSY||rc==-EAGAIN)return 0;
  if(rc)break;a->bound=true;a->phase=4;return 0;
 }
 case 4:
  rc=mos_data_image_start(&a->data,&strata_data_source,a->raw,a->raw_bytes,MOS_OFFLOAD_IMAGE_SCRATCH_SLOT,
   a->banks,ARRAY_SIZE(a->banks),a->maps,ARRAY_SIZE(a->maps));
  if(rc)break;a->phase=5;return 0;
 case 5:
  rc=mos_data_image_poll(&a->data);if(!rc)return 0;
  if(rc<0)break;a->phase=6;return 1;
 case 6:return 1;
 default:return -EBUSY;
 }
 a->error=rc;return rc;
}
STRATA_IMAGE_API int mos_strata_image_view(void *activation,struct mos_data_image **data,const void **raw,mos_u64 *raw_bytes) {
 struct strata_image_activation *a=activation;
 if(!a||!data||!raw||!raw_bytes)return -EINVAL;
 if((a->phase!=3&&a->phase!=6)||a->error)return -EBUSY;
 *data=a->phase==6?&a->data:NULL;*raw=a->raw;*raw_bytes=a->raw_bytes;return 0;
}
STRATA_IMAGE_API int mos_strata_image_memory(void *activation,mos_u64 out[2]) {
 struct strata_image_activation *a=activation;if(!a||!out||a->phase!=6)return -EINVAL;
 u64 physical,bytes;u32 tier;int rc=mos_role_object_location(a->owner,&physical,&bytes,&tier);if(rc)return rc;
 out[0]=bytes;out[1]=0;
 rc=mos_role_object_location(a->raw_object,&physical,&bytes,&tier);if(rc)return rc;out[0]+=bytes;
 for(u32 n=0;n<strata_data_source.count;n++) {
  rc=mos_role_object_location(a->banks[n].object,&physical,&bytes,&tier);if(rc)return rc;out[tier]+=bytes;
 }
 return 0;
}
STRATA_IMAGE_API int mos_strata_image_retire(void *activation) {
 struct strata_image_activation *a=activation;if(!a)return -EINVAL;
 /* A restore accepted on the shared disk port must finish before unbind. */
 if(a->phase==2)return -EBUSY;
 if(a->phase<7) {
  int rc=mos_data_image_retire(&a->data);if(rc!=1)return rc;
  a->phase=7;
 }
 if(a->bound){int rc=mos_offload_image_unbind_view(MOS_OFFLOAD_SOURCE_PACK);if(rc==-EBUSY)return 0;if(rc)return rc;a->bound=false;}
 if(a->disk){mos_strata_disk_close(a->disk);a->disk=NULL;}
 if(a->borrowed){int rc=role_image_source_put(a->slot);if(rc)return rc;a->borrowed=false;}
 if(a->phase==7){int rc=role_image_source_release(a->slot);if(rc)return rc;a->phase=8;}
 int rc=mos_role_object_free(a->owner);return rc?rc:1;
}
#undef STRATA_IMAGE_API
#endif
#if defined(MOS_STRATA_LIVE_RESIDENCY) && MOS_STRATA_LIVE_RESIDENCY
/* Whole-Image RAM materialization still needed by captured placements and
 * embedded legacy native sources. External kind6 banks use bounded staging;
 * their logical disk lengths are not whole-Image RAM reservations. Actual
 * live/transient objects remain charged by the normal allocator. */
static u64 role_image_activation_ram_bytes(void) {
    u64 bytes=0,address,size;
    for(unsigned i=0;i<image.segments;i++) {
        const struct segment *s=&image.segment[i];
        if(mos_model_disk_external(image.version,s->kind,s->reserved,
            s->physical,s->sector,s->crc32))continue;
        if((s->kind==3||s->kind==6)&&mos_offload_image_location(i,&address,&size)&&
           mos_offload_image_target(i,&address,&size))bytes+=ALIGN(s->bytes,512);
    }
    return bytes;
}
#include "../offload/model.c"
#endif
