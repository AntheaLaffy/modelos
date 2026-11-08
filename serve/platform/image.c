/* SPDX-License-Identifier: MIT */
#include "kernel-memory.h"
#include "platform.h"
#include "../hw/m3/runtime.h"
#include "strata-storage.h"
#include "../offload/moves.h"
#include "native.h"
#include "../gpu-native/native.h"
#include "../core/strata-ple.h"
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
    rc=mos_strata_disk_open(image_timing_adapter?"boot":"vda",&native_disk);if(rc)return rc;
    native_active_slot=slot;native_result=0;
    rc=mos_offload_image_bind(native_disk);if(rc)goto close;
    const struct segment *s=&image.segment[slot];
    if(!native_planned[slot]) {
        rc=mos_offload_image_reserve(slot,s->sector*512,0,ALIGN(s->bytes,512));
        if(rc)goto unbind;
        native_planned[slot]=true;
    }
    rc=mos_offload_image_target(slot,&address,&bytes);if(rc)goto unbind;
    if(bytes!=ALIGN(s->bytes,512)){rc=-EINVAL;goto unbind;}
    native_activation=(typeof(native_activation)){address,s->bytes,s->crc32};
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
    if(rc>0)pr_info("ROLE_NATIVE_IMAGE_RESTORE_PASS slot=%u source_bytes=%llu move_ops=1 crc_cpu_ops=1 fenced=1\n",
                   slot,image.segment[slot].bytes);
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
        rc=role_image_source_restore_post(slot);if(rc)return rc;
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
    pr_info("ROLE_NATIVE_IMAGE_RELEASE bytes=%llu free_delta=%llu all_users_fenced=1\n",
            image.segment[slot].bytes,freed);
    return 0;
}
/* Legacy calls name only the default Image. Other descriptors carry an
 * explicit slot through acquire, restore completion, put and retirement. */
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
    if (memcmp(image.magic, "MOSGPU01", 8) || image.version != 1 || (image.segments < 5 || image.segments > 8) ||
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
        if (s->kind<1 || s->kind>8 || s->reserved || s->pad || s->physical & 511 || !s->sector ||
            !s->bytes || s->bytes > ~0ULL - 511 ||
            (s->kind>=7 ? s->physical!=0 : claim(s->physical, ALIGN(s->bytes, 512), false)) ||
            s->sector > ~0ULL / 512 ||
            (s->kind<7 && mos_offload_image_reserve(i, s->sector * 512, s->physical, ALIGN(s->bytes, 512)))) {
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
            native_planned[i]=s->kind==6;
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


/* The same per-Instance activation implementation is qualified with actual
 * source program objects. No shader launch or second-model success is claimed. */
int role_strata_program_image_probe(void) {
#if defined(MOS_STRATA_PROGRAM_BANKS) && MOS_STRATA_PROGRAM_BANKS
    if(!role_has_gpu)return 0;
    u32 slot;int rc=role_image_source_find(7,&slot);if(rc)return rc;
    struct mos_program_image instance={0};
    struct mos_program_resident banks[MOS_STRATA_PROGRAM_BANKS]={0};
    struct mos_program_mapping maps[MOS_STRATA_PROGRAM_MAPS]={0};
    rc=mos_program_image_start(&instance,&strata_program_source,slot,banks,ARRAY_SIZE(banks),maps,ARRAY_SIZE(maps));
    if(rc)return rc;
    do{rc=mos_program_image_poll(&instance);if(!rc)role_pause();}while(!rc);
    if(rc!=1)return rc;
    u64 root;u32 root_tier;rc=m3_gpu_root(&root,&root_tier);if(rc)return rc;
    u64 total=0;unsigned checked=0;
    for(unsigned i=0;i<ARRAY_SIZE(banks);i++)total+=strata_program_banks[i].bytes;
    for(unsigned i=0;i<ARRAY_SIZE(maps);i++) {
        const struct mos_program_alias *a=&strata_program_maps[i];
        u64 physical,bytes;u32 tier;
        rc=mos_role_object_location(banks[a->bank].object,&physical,&bytes,&tier);if(rc)return rc;
        if(tier || bytes!=strata_program_banks[a->bank].bytes)return -EINVAL;
        for(unsigned tail=0;tail<2;tail++) {
            u64 offset=tail?bytes-4096:0,actual;u32 aperture;
            rc=m3_gpu_translate(root,root_tier,a->va+offset,&actual,&aperture);if(rc)return rc;
            if(aperture || actual!=physical+offset)return -EILSEQ;
            checked++;
        }
    }
    u64 before=mos_role_memory_free_bytes();
    do{rc=mos_program_image_retire(&instance);if(!rc)role_pause();}while(!rc);
    if(rc!=1 || mos_role_memory_free_bytes()-before!=total)return rc<0?rc:-EIO;
    for(unsigned i=0;i<ARRAY_SIZE(maps);i++)if(maps[i].ticket||maps[i].lease)return -EIO;
    for(unsigned i=0;i<ARRAY_SIZE(banks);i++)if(banks[i].allocated)return -EIO;
    pr_info("ROLE_STRATA_PROGRAM_IMAGE_PASS objects=%u aliases=%u bytes=%llu translations=%u ram_placement=1 source_move_crc=1 all_maps_fenced=1 retired_bytes=%llu model_forward=0\n",
        MOS_STRATA_PROGRAM_BANKS,MOS_STRATA_PROGRAM_MAPS,total,checked,total);
#endif
    return 0;
}

#if defined(MOS_STRATA_LIVE_MAX_T)
/* Same existing production token/position and commit stagers, run as actual
 * CPU Ops against the newly created Instance's mapped role views. The test
 * inputs below are deliberately fresh, never captured request activations. */
static struct {
    struct mos_data_view views[MOS_STRATA_LIVE_ROLES];
    int tokens[MOS_STRATA_LIVE_MAX_T];u32 commit;
} live_stage_probe;
static int live_stage_probe_cpu(void *opaque,mos_u32 child) {
    if(opaque!=&live_stage_probe || child)return -EINVAL;
    if(live_stage_probe.commit)
        return mos_strata_commit_stage(live_stage_probe.views[MOS_STRATA_ROLE_COMMIT].cpu,MOS_STRATA_LIVE_MAX_T,MOS_STRATA_LIVE_MAX_T,29);
    return mos_strata_tokens_stage(live_stage_probe.views[MOS_STRATA_ROLE_TOK].cpu,
        live_stage_probe.views[MOS_STRATA_ROLE_STEP].cpu,live_stage_probe.views[MOS_STRATA_ROLE_POS].cpu,
        MOS_STRATA_LIVE_MAX_T,live_stage_probe.tokens,MOS_STRATA_LIVE_MAX_T,29,strata_live_shape);
}
static int live_stage_image_probe(struct mos_data_image *instance,u64 root,u32 root_tier) {
    for(unsigned n=0;n<MOS_STRATA_LIVE_ROLES;n++) {
        const struct strata_live_binding *b=&strata_live_roles[n];
        struct mos_data_view *v=&live_stage_probe.views[n];
        int rc=mos_data_image_view(instance,b->va,b->bytes,v);if(rc)return rc;
        if(v->bank!=b->bank || v->offset!=b->offset || v->bytes!=b->bytes || v->va!=b->va)return -EILSEQ;
        u64 physical,bytes;u32 tier;rc=mos_role_object_location(v->object,&physical,&bytes,&tier);if(rc)return rc;
        if(tier || bytes!=strata_data_banks[b->bank].bytes)return -EILSEQ;
        for(unsigned end=0;end<2;end++) {
            u64 offset=end?b->bytes-1:0,actual;u32 aperture;
            rc=m3_gpu_translate(root,root_tier,b->va+offset,&actual,&aperture);if(rc)return rc;
            if(aperture || actual!=physical+b->offset+offset)return -EILSEQ;
        }
    }
    for(unsigned n=0;n<MOS_STRATA_LIVE_MAX_T;n++)live_stage_probe.tokens[n]=n+1;
    for(unsigned commit=0;commit<2;commit++) {
        live_stage_probe.commit=commit;u64 ticket;
        int rc=mos_offload_coordinator_post(live_stage_probe_cpu,&live_stage_probe,&ticket);if(rc)return rc;
        do{rc=mos_offload_coordinator_poll(ticket);if(!rc)role_pause();}while(!rc);if(rc!=1)return rc;
    }
    const int *tokens=live_stage_probe.views[MOS_STRATA_ROLE_TOK].cpu;
    const int *positions=live_stage_probe.views[MOS_STRATA_ROLE_POS].cpu;
    const int *commit=live_stage_probe.views[MOS_STRATA_ROLE_COMMIT].cpu;
    if(commit[0]!=MOS_STRATA_LIVE_MAX_T || commit[1]!=MOS_STRATA_LIVE_MAX_T-1)return -EILSEQ;
    u64 groups[]={strata_live_shape[0],strata_live_shape[1],strata_live_shape[4]},base=0;
    for(unsigned g=0;g<3;g++) {
        for(unsigned t=0;t<MOS_STRATA_LIVE_MAX_T;t++)for(unsigned h=0;h<groups[g];h++)
            if(positions[base+t*groups[g]+h]!=29+t)return -EILSEQ;
        base+=MOS_STRATA_LIVE_MAX_T*groups[g];
    }
    for(unsigned n=0;n<MOS_STRATA_LIVE_MAX_T;n++)if(tokens[n]!=n+1 || commit[n+2]!=29+n)return -EILSEQ;
    pr_info("ROLE_STRATA_LIVE_INPUT_PASS roles=%u translations=%u cpu_ops=2 tokens=%u position_first=29 fresh_tensor_backing=1 captured_values=0 model_forward=0\n",
        MOS_STRATA_LIVE_ROLES,2*MOS_STRATA_LIVE_ROLES,MOS_STRATA_LIVE_MAX_T);
    return 0;
}
#endif

#if defined(MOS_STRATA_LIVE_RESIDENCY) && MOS_STRATA_LIVE_RESIDENCY
#include "../offload/model.h"
static int strata_joint_forward(void *,struct mos_data_image *,const void *,u64);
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
  if(!a->disk){rc=mos_strata_disk_open("vda",&a->disk);if(rc)break;}
  if(mos_strata_disk_bytes(a->disk)!=offload_source->capacity){rc=-EINVAL;break;}
  const struct mos_disk_extent *extents=(const void *)((const u8 *)offload_source+offload_source->extents_offset);
  rc=mos_offload_image_bind_view(a->disk,1,extents,offload_source->extents);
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
 if(a->phase!=6||a->error)return -EBUSY;
 *data=&a->data;*raw=a->raw;*raw_bytes=a->raw_bytes;return 0;
}
STRATA_IMAGE_API int mos_strata_image_retire(void *activation) {
 struct strata_image_activation *a=activation;if(!a)return -EINVAL;
 /* A restore accepted on the shared disk port must finish before unbind. */
 if(a->phase==2)return -EBUSY;
 if(a->phase<7) {
  int rc=mos_data_image_retire(&a->data);if(rc!=1)return rc;
  a->phase=7;
 }
 if(a->bound){int rc=mos_offload_image_unbind();if(rc==-EBUSY)return 0;if(rc)return rc;a->bound=false;}
 if(a->disk){mos_strata_disk_close(a->disk);a->disk=NULL;}
 if(a->borrowed){int rc=role_image_source_put(a->slot);if(rc)return rc;a->borrowed=false;}
 if(a->phase==7){int rc=role_image_source_release(a->slot);if(rc)return rc;a->phase=8;}
 int rc=mos_role_object_free(a->owner);return rc?rc:1;
}
#undef STRATA_IMAGE_API
#endif
/* The boot driver uses the same owned Image activation and provider ports
 * as a model Instance; it keeps no global bank or mapping arrays. */
int role_strata_data_image_probe(void) {
#if defined(MOS_STRATA_DATA_BANKS) && MOS_STRATA_DATA_BANKS
    if(!role_has_gpu || !image_timing_adapter)return 0;
    if(!offload_source || offload_source->logical_bytes!=strata_data_source.pack_bytes)return -EINVAL;
#if defined(MOS_STRATA_LIVE_RESIDENCY) && MOS_STRATA_LIVE_RESIDENCY
    void *model=NULL;int model_rc=mos_strata_model_create(&model);if(model_rc)return model_rc;
    do{model_rc=mos_strata_model_prepare_poll(model);if(!model_rc)role_pause();}while(!model_rc);if(model_rc!=1)return model_rc;
#endif
    void *activation=NULL;int rc=mos_strata_image_post(&activation);if(rc)return rc;
    do{rc=mos_strata_image_poll(activation);if(!rc)role_pause();}while(!rc);if(rc!=1)return rc;
    struct strata_image_activation *a=activation;
    struct mos_data_image *instance;const void *raw;u64 raw_bytes;
    rc=mos_strata_image_view(activation,&instance,&raw,&raw_bytes);if(rc)return rc;
    u64 root;u32 root_tier;rc=m3_gpu_root(&root,&root_tier);if(rc)return rc;
#if defined(MOS_STRATA_LIVE_RESIDENCY) && MOS_STRATA_LIVE_RESIDENCY
    rc=strata_joint_forward(model,instance,raw,raw_bytes);if(rc)return rc;
#endif
#if defined(MOS_STRATA_LIVE_MAX_T)
    rc=live_stage_image_probe(instance,root,root_tier);if(rc)return rc;
#endif
    u64 total=0,initialized=instance->initialized_bytes,cpu_ops=instance->cpu_ops,moves=instance->move_ops;u32 checked=0;
    for(unsigned n=0;n<MOS_STRATA_DATA_BANKS;n++)total+=strata_data_banks[n].bytes;
    for(unsigned n=0;n<MOS_STRATA_DATA_MAPS;n++) {
        const struct mos_program_alias *alias=&strata_data_aliases[n];u64 physical,bytes;u32 tier;
        rc=mos_role_object_location(a->banks[alias->bank].object,&physical,&bytes,&tier);if(rc)return rc;
        if(tier || bytes!=strata_data_banks[alias->bank].bytes)return -EINVAL;
        for(unsigned tail=0;tail<2;tail++) {
            u64 offset=tail?bytes-4096:0,actual;u32 aperture;
            rc=m3_gpu_translate(root,root_tier,alias->va+offset,&actual,&aperture);if(rc)return rc;
            if(aperture || actual!=physical+offset)return -EILSEQ;checked++;
        }
    }
    do{rc=mos_strata_image_retire(activation);if(!rc)role_pause();}while(!rc);if(rc!=1)return rc;
    pr_info("ROLE_STRATA_DATA_IMAGE_PASS objects=%u aliases=%u initialized_bytes=%llu backing_bytes=%llu translations=%u cpu_ops=%llu move_ops=%llu max_copy=65536 raw_crc=1 all_maps_fenced=1 retired_bytes=%llu model_forward=0\n",
        MOS_STRATA_DATA_BANKS,MOS_STRATA_DATA_MAPS,initialized,total,checked,cpu_ops,moves,total);
#endif
    return 0;
}

/* A control template is a driver-owned Tensor version, not model data. The
 * next graph must still stage actual tokens/positions and execute its own GPU
 * copies/CPU routing. This proves source bytes and PTE bindings only. */
#if defined(MOS_STRATA_CONTROL_BANKS) && MOS_STRATA_CONTROL_BANKS
static int control_image_probe_one(const char *name,const struct mos_data_source *source,
 const struct strata_control_binding *bindings,u32 count,const void *raw,u64 raw_bytes) {
    struct mos_program_resident banks[MOS_STRATA_CONTROL_BANKS]={0};
    struct mos_program_mapping maps[MOS_STRATA_CONTROL_MAPS]={0};
    struct mos_data_image instance={0};
    int rc=mos_data_image_start(&instance,source,raw,raw_bytes,MOS_OFFLOAD_IMAGE_SCRATCH_SLOT,
        banks,ARRAY_SIZE(banks),maps,ARRAY_SIZE(maps));if(rc)return rc;
    do{rc=mos_data_image_poll(&instance);if(!rc)role_pause();}while(!rc);
    if(rc!=1 || instance.initialized_bytes!=source->initialized_bytes)return rc<0?rc:-EIO;
    u64 root;u32 root_tier;rc=m3_gpu_root(&root,&root_tier);if(rc)return rc;
    u32 checked=0;u64 compared=0;
    for(unsigned n=0;n<count;n++) {
        const struct strata_control_binding *b=&bindings[n];u64 physical,bytes;u32 tier;
        if(b->bank>=source->count)return -EINVAL;
        rc=mos_role_object_location(banks[b->bank].object,&physical,&bytes,&tier);if(rc)return rc;
        if(tier || b->offset>bytes || b->bytes>bytes-b->offset)return -EINVAL;
        const struct mos_data_bank *bank=&source->banks[b->bank];
        const struct mos_data_span *span=&source->spans[bank->first];
        if(bank->count!=1 || span->offset || span->kind!=MOS_DATA_RAW || span->bytes!=bytes)return -EINVAL;
        const void *target=mos_owner_ram_address(banks[b->bank].object,bytes);if(!target)return -EINVAL;
        if(memcmp((const u8 *)target+b->offset,(const u8 *)raw+span->source+b->offset,b->bytes))return -EILSEQ;
        compared+=b->bytes;
        for(unsigned end=0;end<2;end++) {
            u64 offset=end?b->bytes-1:0,actual;u32 aperture;
            rc=m3_gpu_translate(root,root_tier,b->va+offset,&actual,&aperture);if(rc)return rc;
            if(aperture || actual!=physical+b->offset+offset)return -EILSEQ;checked++;
        }
    }
    u64 total=0;for(unsigned n=0;n<source->count;n++)total+=source->banks[n].bytes;
    u64 before=mos_role_memory_free_bytes();
    do{rc=mos_data_image_retire(&instance);if(!rc)role_pause();}while(!rc);
    if(rc!=1 || mos_role_memory_free_bytes()-before!=total)return rc<0?rc:-EIO;
    for(unsigned n=0;n<ARRAY_SIZE(maps);n++)if(maps[n].ticket||maps[n].lease)return -EIO;
    for(unsigned n=0;n<ARRAY_SIZE(banks);n++)if(banks[n].allocated)return -EIO;
    pr_info("ROLE_STRATA_CONTROL_IMAGE_PASS template=%s objects=%u aliases=%u bytes=%llu cb_bindings=%u translations=%u compared_bytes=%llu retired_bytes=%llu all_maps_fenced=1 model_forward=0\n",
        name,source->count,source->maps,total,count,checked,compared,total);
    return 0;
}
#endif
int role_strata_control_image_probe(void) {
#if defined(MOS_STRATA_CONTROL_BANKS) && MOS_STRATA_CONTROL_BANKS
    if(!role_has_gpu)return 0;
    u32 slot;int rc=role_image_source_find(8,&slot);if(rc)return rc;
    struct mos_object_id object;u64 bytes;
    rc=role_image_source_acquire(slot,&object,&bytes);if(rc)return rc;
    if(bytes!=strata_control_decode_source.raw_bytes || bytes!=strata_control_prefill_source.raw_bytes)return -EINVAL;
    const void *raw=mos_owner_ram_address(object,bytes);if(!raw)return -EINVAL;
    rc=control_image_probe_one("decode",&strata_control_decode_source,strata_control_decode_bindings,ARRAY_SIZE(strata_control_decode_bindings),raw,bytes);if(rc)return rc;
    rc=control_image_probe_one("prefill",&strata_control_prefill_source,strata_control_prefill_bindings,ARRAY_SIZE(strata_control_prefill_bindings),raw,bytes);if(rc)return rc;
    rc=role_image_source_put(slot);if(rc)return rc;
    rc=role_image_source_release(slot);if(rc)return rc;
#endif
    return 0;
}

#if defined(MOS_STRATA_GRAPH_TEMPLATES) && MOS_STRATA_GRAPH_TEMPLATES
/* Prepare the complete real work frames, but publish ONLY their explicitly
 * rebound native tail. Data/program/driver context are not yet jointly held
 * by a model provider. Never accidentally queue a graph with missing inputs. */
static int graph_frame_probe_one(const char *name,const struct mos_strata_frame_source *source,
    const struct mos_strata_counter_binding *original_counters,u32 counter_count) {
    if(!source->count || source->count>MOS_STRATA_GRAPH_PUBLICATIONS_MAX)return -EINVAL;
    if(!counter_count || counter_count>MOS_STRATA_GRAPH_COUNTERS_MAX || counter_count>64)return -EINVAL;
    u64 qb=ALIGN((u64)source->qmd_count*512,4096),commands=0;
    for(unsigned n=0;n<source->count;n++)commands+=source->publications[n].bytes;
    u64 cb=ALIGN(commands,4096),rb=4096,bytes=qb+cb+rb+4096;
    if((u64)source->count*16>rb-128)return -EINVAL;
    struct mos_object_id object;int rc=mos_role_ram_alloc(4,bytes,4096,&object);if(rc)return rc;
    u8 *cpu=mos_owner_ram_address(object,bytes);if(!cpu)return -EINVAL;
    u64 va,lease,map;rc=mos_role_gpu_va_acquire(bytes,4096,&lease,&va);if(rc)return rc;
    rc=mos_role_gpu_map(object,va,&map);if(rc)return rc;
    do{rc=mos_role_gpu_poll(map);if(!rc)role_pause();}while(!rc);if(rc!=1)return rc;
    memset(cpu,0xa5,bytes);
    struct mos_native_channel channel;
    struct mos_strata_graph_submission submissions[MOS_STRATA_GRAPH_PUBLICATIONS_MAX];
    struct mos_strata_frame_target target={.qmds=cpu,.commands=cpu+qb,.releases=cpu+qb+cb+64,
        .qmd_va=va,.command_va=va+qb,.release_va=va+qb+cb+64,
        .qmd_bytes=qb,.command_bytes=cb,.release_bytes=rb-128,.channel=&channel,
        .submissions=submissions,.capacity=ARRAY_SIZE(submissions)};
    struct mos_strata_counter_binding counters[MOS_STRATA_GRAPH_COUNTERS_MAX];
    for(unsigned n=0;n<counter_count;n++) {
        counters[n]=original_counters[n];counters[n].target=va+qb+cb+1024+(u64)n*16;
    }
    rc=mos_strata_frame_prepare_counters(source,&target,counters,counter_count);if(rc)return rc;
    struct mos_native_aliases aliases;u64 channel_lease;
    rc=m3_native_channel_acquire(&aliases,&channel_lease);if(rc)return rc;
    struct mos_native_channel_aliases native_aliases;
    static_assert(sizeof(native_aliases)==sizeof(aliases),"native alias ABI");
    memcpy(&native_aliases,&aliases,sizeof(aliases));
    rc=mos_native_channel_init(&channel,&native_aliases);if(rc)return rc;
    u64 offset=0;unsigned completed=0;
    for(unsigned n=0;n<source->count;n++) {
        const struct mos_strata_push_source *p=&source->publications[n];
        u32 *tail=(void *)(cpu+qb+cb+rb);
        /* Bind the already-created compute class; no source maintenance/MME
         * configuration or PCAS/model kernel is submitted by this probe. */
        tail[0]=0x20012000;tail[1]=0xcec0;
        memcpy(tail+2,cpu+qb+offset+p->bytes-20,20);offset+=p->bytes;
        u32 *release=submissions[n].release;memset(release,0xa5,16);u64 ticket;
        rc=mos_native_post(&channel,va+qb+cb+rb,7,release,p->value,&ticket);if(rc)return rc;
        u64 deadline=role_now_ns()+5000000000ULL;
        do {
            rc=mos_native_poll(&channel,ticket);
            if(!rc){if(role_now_ns()>=deadline)return -ETIMEDOUT;role_pause();}
        }while(!rc);
        if(rc!=1)return rc;
        /* The native ticket observes word0. Hold the whole target until the
         * independently checked four-word timestamp write is visible too. */
        while(READ_ONCE(release[1]) || (READ_ONCE(release[2])==0xa5a5a5a5U && READ_ONCE(release[3])==0xa5a5a5a5U)) {
            if(role_now_ns()>=deadline)return -ETIMEDOUT;role_pause();
        }
        if(READ_ONCE(release[0])!=p->value)return -EILSEQ;completed++;
    }
    /* Exercise each private MODEL storage address through the existing native
     * compute inline write port. No QMD/model shader is published here. */
    for(unsigned n=0;n<counter_count;n++) {
        if(counters[n].bytes!=4)return -EINVAL; /* current actual source ABI */
        u32 *push=(void *)(cpu+qb+cb+rb);u64 address=counters[n].target;
        u32 words[]={0x20012000,0xcec0,0x20042060,4,1,address>>32,address,
            0x2002206c,1,0};
        memcpy(push,words,sizeof(words));
        memcpy(push+ARRAY_SIZE(words),cpu+qb+source->publications[0].bytes-20,20);
        u64 ticket;int rc=mos_native_post(&channel,va+qb+cb+rb,ARRAY_SIZE(words)+5,
            submissions[0].release,source->publications[0].value,&ticket);if(rc)return rc;
        u64 deadline=role_now_ns()+5000000000ULL;
        do{rc=mos_native_poll(&channel,ticket);if(!rc){if(role_now_ns()>=deadline)return -ETIMEDOUT;role_pause();}}while(!rc);
        if(rc!=1)return rc;
        volatile u32 *counter=(void *)(cpu+qb+cb+1024+n*16);
        while(READ_ONCE(*counter)!=0){if(role_now_ns()>=deadline)return -ETIMEDOUT;role_pause();}
    }
    for(u64 n=0;n<rb;n++) {
        bool used=n>=64 && n<64+(u64)source->count*16;
        for(unsigned k=0;k<counter_count;k++)if(n>=1024+k*16 && n<1024+k*16+counters[k].bytes)used=true;
        if(!used && cpu[qb+cb+n]!=0xa5)return -EILSEQ;
    }
    rc=m3_native_channel_release(channel_lease,mos_native_put(&channel));if(rc)return rc;
    rc=mos_role_gpu_unmap(map);if(rc)return rc;
    do{rc=mos_role_gpu_poll(map);if(!rc)role_pause();}while(!rc);if(rc!=1)return rc;
    rc=mos_role_gpu_va_release(lease);if(rc)return rc;
    u64 before=mos_role_memory_free_bytes();rc=mos_role_object_free(object);if(rc)return rc;
    if(mos_role_memory_free_bytes()-before!=bytes)return -EIO;
    pr_info("ROLE_STRATA_MODEL_COUNTER_PASS template=%s bindings=%u gpu_inline_clears=%u guards=1 model_qmd_posted=0 model_forward=0\n",
        name,counter_count,counter_count);
    pr_info("ROLE_STRATA_GRAPH_FRAME_PASS template=%s qmds=%u work_publications=%u native_tails=%u retired_bytes=%llu source_flags_preserved=1 guards=1 full_graph_posted=0 model_forward=0\n",
        name,source->qmd_count,source->count,completed,bytes);
    return 0;
}
#endif
int role_strata_graph_frame_probe(void) {
#if defined(MOS_STRATA_GRAPH_TEMPLATES) && MOS_STRATA_GRAPH_TEMPLATES
    if(!role_has_gpu)return 0;
    int rc=graph_frame_probe_one("decode",&strata_graph_decode_source,strata_graph_decode_counters,ARRAY_SIZE(strata_graph_decode_counters));if(rc)return rc;
    rc=graph_frame_probe_one("prefill",&strata_graph_prefill_source,strata_graph_prefill_counters,ARRAY_SIZE(strata_graph_prefill_counters));if(rc)return rc;
#endif
    return 0;
}

#if defined(MOS_STRATA_LIVE_RESIDENCY) && MOS_STRATA_LIVE_RESIDENCY
#include "../offload/forward-probe.c"
#endif
