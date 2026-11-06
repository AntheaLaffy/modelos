/* SPDX-License-Identifier: MIT */
/* Called by the one owner after RM-free bring-up/placement activation. */
#include "platform.h"
#include "objects.h"
#include "native.h"
#include "../platform/native.h"
#include "../hw/m3/runtime.h"

struct native_input { const u8 *data; size_t bytes; };
struct native_argument { int buffer; u32 offset; u64 value; u32 bytes; };
struct native_case {
    const u8 *cubin; size_t cubin_bytes;
    const char *entry, *sha;
    u32 grid[3], block[3], shared;
    const struct native_input *inputs; u32 input_count;
    const struct native_argument *args; u32 argc, guard, output_bytes, attention;
};
#include "native-fixture-data.h"

struct native_object {
    struct mos_object_id id;
    u64 physical, bytes, va, mapping;
    u32 tier;
};
struct native_run {
    struct m3_owner_placement placement;
    struct mos_native_channel channel;
    u64 lease, next_va;
    struct native_object object[M6_FIXTURE_MAX_OBJECTS];
    unsigned count;
};
static int map_wait(u64 ticket) {
    u64 end = role_now_ns() + 5ULL * 1000000000;
    for (;;) {
        int rc = mos_role_gpu_poll(ticket);
        if (rc < 0) return rc;
        if (rc == 1) return 0;
        if (role_now_ns() >= end) return -ETIMEDOUT;
        role_pause();
    }
}
static int allocate(struct native_run *r, bool vram, u32 kind, u64 bytes,
                    struct native_object **result) {
    if (r->count == ARRAY_SIZE(r->object) || !bytes || bytes > ~0ULL - 4095)
        return -EINVAL;
    bytes = ALIGN(bytes, 4096);
    if (r->next_va < r->placement.va || r->next_va - r->placement.va > r->placement.va_bytes ||
        bytes > r->placement.va_bytes - (r->next_va - r->placement.va)) return -ENOSPC;
    struct native_object *o = &r->object[r->count++];
    int rc = vram ? mos_role_vram_alloc(kind, bytes, 4096, &o->id)
                  : mos_role_ram_alloc(kind, bytes, 4096, &o->id);
    if (rc) return rc;
    rc = mos_role_object_location(o->id, &o->physical, &o->bytes, &o->tier);
    if (rc) return rc;
    if (o->tier != (vram ? 1 : 0) || o->bytes < bytes) return -EINVAL;
    if (vram && (o->physical < r->placement.vram ||
        o->physical - r->placement.vram > r->placement.vram_bytes ||
        bytes > r->placement.vram_bytes - (o->physical - r->placement.vram))) return -EINVAL;
    o->va = r->next_va;
    r->next_va += bytes;
    rc = mos_role_gpu_map(o->id, o->va, &o->mapping);
    if (rc) return rc;
    rc = map_wait(o->mapping);
    if (!rc) *result = o;
    return rc;
}
static int upload(const struct native_object *o, const u8 *data, size_t bytes) {
    if (o->tier != 1 || bytes > o->bytes || bytes & 7) return -EINVAL;
    for (size_t at = 0; at < bytes; at += 4096) {
        u32 words = min_t(size_t, bytes - at, 4096) / 8;
        int rc = m3_gpu_write_words(o->physical + at, 1, (const u64 *)(data + at), words);
        if (rc) return rc;
    }
    return m3_gpu_flush();
}
static bool native_guard(const u8 *data, size_t bytes) {
    for (size_t i = 0; i < bytes; i++) if (data[i] != 0xa5) return false;
    return true;
}
static int check_inputs(const struct native_run *r, const struct native_case *c,
                        unsigned first_input, const char *phase) {
    for (unsigned i = 0; i < c->input_count; i++) {
        const struct native_object *o = &r->object[first_input + i];
        const u8 *actual = role_va(o->physical), *expected = c->inputs[i].data;
        for (size_t at = 0; at < c->inputs[i].bytes; at++) {
            if (actual[at] == expected[at]) continue;
            pr_err("M6_NATIVE_INPUT_MISMATCH phase=%s buffer=%u byte=%zu actual=%u expected=%u "
                   "physical=%llx va=%llx\n", phase, i, at, actual[at], expected[at],
                   o->physical, o->va);
            return -EIO;
        }
    }
    if (c->input_count)
        pr_info("M6_NATIVE_INPUTS_EXACT phase=%s inputs=%u\n", phase, c->input_count);
    return 0;
}
static int run_case(struct native_run *r, const struct native_case *c) {
    struct mos_native_prepared p;
    int rc = mos_native_requirements(c->cubin, c->cubin_bytes, (const u8 *)c->entry,
                                     strlen(c->entry), &p);
    if (rc) return rc;
    u64 image_bytes = ALIGN(p.image_bytes, 4096), bank_bytes = ALIGN(p.constant0_bytes, 4096);
    u64 stage_bytes = image_bytes + bank_bytes + 8192;
    struct mos_object_id stage_id;
    rc = mos_role_ram_alloc(4, stage_bytes, 4096, &stage_id);
    if (rc) return rc;
    u64 stage_physical, stage_capacity; u32 stage_tier;
    rc = mos_role_object_location(stage_id, &stage_physical, &stage_capacity, &stage_tier);
    if (rc) return rc;
    if (stage_tier || stage_capacity < stage_bytes) return -EINVAL;
    u8 *stage = role_va(stage_physical), *bank = stage + image_bytes;
    u32 *qmd = (void *)(bank + bank_bytes), *push = (void *)((u8 *)qmd + 4096);
    memset(stage, 0, stage_bytes);
    struct native_object *program, *constant, *descriptor, *commands, *signal;
    rc = allocate(r, true, 4, image_bytes, &program); if (rc) return rc;
    rc = allocate(r, true, 4, bank_bytes, &constant); if (rc) return rc;
    rc = allocate(r, true, 4, 4096, &descriptor); if (rc) return rc;
    rc = allocate(r, true, 4, 4096, &commands); if (rc) return rc;
    rc = allocate(r, false, 0, 4096, &signal); if (rc) return rc;
    unsigned first_input = r->count;
    for (unsigned i = 0; i < c->input_count; i++) {
        struct native_object *input;
        rc = allocate(r, false, 0, c->inputs[i].bytes, &input); if (rc) return rc;
        memset(role_va(input->physical), 0, input->bytes);
        memcpy(role_va(input->physical), c->inputs[i].data, c->inputs[i].bytes);
    }
    struct native_object *output;
    rc = allocate(r, false, 0, c->guard * 2 + c->output_bytes, &output); if (rc) return rc;
    memset(role_va(output->physical), 0xa5, output->bytes);
    if (c->argc > M6_FIXTURE_MAX_ARGS) return -EINVAL;
    u64 values[M6_FIXTURE_MAX_ARGS];
    struct mos_native_argument arguments[M6_FIXTURE_MAX_ARGS];
    for (unsigned i = 0; i < c->argc; i++) {
        const struct native_argument *a = &c->args[i];
        if (a->buffer < 0) values[i] = a->value;
        else {
            if ((unsigned)a->buffer > c->input_count || a->bytes != 8) return -EINVAL;
            struct native_object *source = &r->object[first_input + a->buffer];
            if (a->offset >= source->bytes) return -EINVAL;
            values[i] = source->va + a->offset;
        }
        if (a->bytes != 4 && a->bytes != 8) return -EINVAL;
        arguments[i] = (struct mos_native_argument){(const u8 *)&values[i], a->bytes};
    }
    /* Neither selected entry reads the shared/local window words; no foreign
     * context window is guessed. Both also leave the initialized R1 unused. */
    const struct mos_native_windows windows = {0};
    rc = mos_native_prepare(c->cubin, c->cubin_bytes, (const u8 *)c->entry, strlen(c->entry),
                             program->va, stage, image_bytes, constant->va, bank, bank_bytes,
                             arguments, c->argc, &windows, &p);
    if (rc) return rc;
    struct mos_native_launch launch = {
        .program = p.program, .code_bytes = p.code_bytes, .registers = p.registers,
        .shared_bytes = max_t(u32, 1024, p.shared_section_bytes) + c->shared,
        .local_bytes = p.local_bytes, .release_address = signal->va,
        .release_value = c->attention ? 74 : 73,
    };
    memcpy(launch.constants, p.constants, sizeof(launch.constants));
    memcpy(launch.grid, c->grid, sizeof(launch.grid));
    memcpy(launch.block, c->block, sizeof(launch.block));
    rc = mos_native_qmd(&launch, qmd, bank, bank_bytes); if (rc) return rc;
    rc = mos_native_pushbuffer(descriptor->va, push); if (rc) return rc;
    rc = upload(program, stage, image_bytes); if (rc) return rc;
    rc = upload(constant, bank, bank_bytes); if (rc) return rc;
    rc = upload(descriptor, (const u8 *)qmd, 4096); if (rc) return rc;
    rc = upload(commands, (const u8 *)push, 4096); if (rc) return rc;
    for (unsigned i = 0; i < r->count; i++) {
        const struct native_object *o = &r->object[i];
        pr_info("M6_NATIVE_OBJECT entry=%s index=%u tier=%u physical=%llx bytes=%llu va=%llx\n",
                c->entry, i, o->tier, o->physical, o->bytes, o->va);
    }
    rc = check_inputs(r, c, first_input, "before"); if (rc) return rc;
    if (!native_guard(role_va(output->physical), output->bytes)) return -EIO;
    u64 ticket;
    u32 *release = role_va(signal->physical);
    pr_info("M6_NATIVE_POST entry=%s program=%llx qmd=%llx push=%llx owner_vram=1 rm_linked=0\n",
            c->entry, p.program, descriptor->va, commands->va);
    rc = mos_native_post(&r->channel, commands->va, 8, release, launch.release_value, &ticket);
    if (rc) return rc;
    u64 end = role_now_ns() + 5ULL * 1000000000;
    while ((rc = mos_native_poll(&r->channel, ticket)) == 0) {
        if (role_now_ns() >= end) return -ETIMEDOUT;
        role_pause();
    }
    if (rc != 1) return rc;
    rc = check_inputs(r, c, first_input, "after"); if (rc) return rc;
    const u8 *data = role_va(output->physical);
    if (!native_guard(data, c->guard) || !native_guard(data + c->guard + c->output_bytes,
        output->bytes - c->guard - c->output_bytes)) return -EIO;
    if (!c->attention) {
        const u32 *words = (const u32 *)(data + c->guard);
        for (unsigned i = 0; i < 1739; i++) if (words[i] != 37 * i + 11) return -EIO;
        pr_info("M6_NATIVE_AFFINE_PASS words=1739 matched=1739 guards=1 release=%u\n", *release);
    } else {
        unsigned total = c->guard * 2 + c->output_bytes;
        pr_info("M6_NATIVE_STAGE2_BEGIN bytes=%u cubin=%s\n", total, c->sha);
        const char *digits = "0123456789abcdef";
        for (unsigned at = 0; at < total; at += 128) {
            char hex[257]; unsigned bytes = min_t(unsigned, 128, total - at);
            for (unsigned i = 0; i < bytes; i++) {
                hex[2 * i] = digits[data[at + i] >> 4];
                hex[2 * i + 1] = digits[data[at + i] & 15];
            }
            hex[bytes * 2] = 0;
            pr_info("M6_NATIVE_BYTES offset=%u hex=%s\n", at, hex);
        }
        pr_info("M6_NATIVE_STAGE2_END release=%u expected=%u\n", *release, launch.release_value);
    }
    /* Every Op has completed. Retire mappings only through their MMU fences;
     * any error above retains all storage/leases until device-reset recovery. */
    for (unsigned i = r->count; i; i--) {
        struct native_object *o = &r->object[i - 1];
        rc = mos_role_gpu_unmap(o->mapping); if (rc) return rc;
        rc = map_wait(o->mapping); if (rc) return rc;
        rc = mos_role_object_free(o->id); if (rc) return rc;
    }
    r->count = 0;
    r->next_va = r->placement.va;
    return mos_role_object_free(stage_id);
}
static int fixture_run(void) {
    struct native_run run = {0};
    int rc = m3_gpu_placement(&run.placement);
    if (rc) return rc;
    if (run.placement.version != M3_OWNER_PLACEMENT_VERSION ||
        run.placement.va >= (1ULL << 40)) return -EOPNOTSUPP;
    run.next_va = run.placement.va;
    struct mos_native_aliases inherited;
    u64 acquire_end = role_now_ns() + 5ULL * 1000000000;
    do {
        rc = m3_native_channel_acquire(&inherited, &run.lease);
        if (rc != -EBUSY) break;
        role_pause();
    } while (role_now_ns() < acquire_end);
    if (rc) return rc;
    static_assert(sizeof(inherited) == sizeof(struct mos_native_channel_aliases));
    struct mos_native_channel_aliases aliases;
    memcpy(&aliases, &inherited, sizeof(aliases));
    rc = mos_native_channel_init(&run.channel, &aliases);
    if (rc) return rc;
    for (unsigned i = 0; i < ARRAY_SIZE(native_cases); i++) {
        rc = run_case(&run, &native_cases[i]);
        if (rc) { pr_err("M6_NATIVE_FAIL case=%u status=%d retain_until_reset=1\n", i, rc); return rc; }
    }
    u64 end = role_now_ns() + 5ULL * 1000000000;
    do {
        rc = m3_native_channel_release(run.lease, mos_native_put(&run.channel));
        if (rc != -EBUSY) return rc;
        role_pause();
    } while (role_now_ns() < end);
    return -ETIMEDOUT;
}

int mos_native_fixture_run(void) {
    int rc = fixture_run();
    if (rc) pr_err("M6_NATIVE_FAIL status=%d retain_until_reset=1\n", rc);
    return rc;
}
