// SPDX-License-Identifier: MIT
/* CUPTI observation only: no launch, kernel, placement or synchronization change.
 * CSV timestamps are CUPTI ns. C brackets its conversion to guest MONOTONIC.
 * W is the existing GPU doorbell wait; P is the existing mapped-copy kernel.
 * Keep both separate from useful computation, and never sum overlapping spans.
 */
#define _POSIX_C_SOURCE 200809L
#include <cupti.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static FILE *output;
static FILE *tiers;
static pthread_mutex_t output_lock = PTHREAD_MUTEX_INITIALIZER;

static void check(CUptiResult result, const char *operation)
{
    if (result != CUPTI_SUCCESS) {
        const char *message = NULL;
        cuptiGetResultString(result, &message);
        fprintf(stderr, "STRATA_ACTIVITY_ERROR %s: %s\n", operation, message ? message : "unknown");
        exit(207);
    }
}

static uint64_t monotonic_ns(void)
{
    struct timespec time;
    clock_gettime(CLOCK_MONOTONIC, &time);
    return (uint64_t)time.tv_sec*1000000000ULL+time.tv_nsec;
}

/* Weak host hooks in the separately compiled source-observed engine. These
 * never change placement or add a GPU readback. Counts include prefill and
 * speculative work, normalized separately to committed HTTP output tokens. */
void modelos_strata_routes(int phase, int64_t layer, uint64_t gpu, uint64_t ram,
                          uint64_t file, uint64_t skip, uint64_t peer)
{
    if (!tiers) return;
    pthread_mutex_lock(&output_lock);
    fprintf(tiers, "R,%llu,%d,%lld,%llu,%llu,%llu,%llu,%llu\n",
        (unsigned long long)monotonic_ns(), phase, (long long)layer,
        (unsigned long long)gpu, (unsigned long long)ram, (unsigned long long)file,
        (unsigned long long)skip, (unsigned long long)peer);
    pthread_mutex_unlock(&output_lock);
}

void modelos_strata_work(const char *name, uint64_t start, uint64_t end, uint64_t count)
{
    if (!tiers) return;
    pthread_mutex_lock(&output_lock);
    fprintf(tiers, "H,%llu,%s,%llu,%llu,%llu\n",
        (unsigned long long)monotonic_ns(), name, (unsigned long long)start,
        (unsigned long long)end, (unsigned long long)count);
    pthread_mutex_unlock(&output_lock);
}

static void CUPTIAPI allocated(uint8_t **buffer, size_t *size, size_t *records)
{
    *size = 1U << 20;
    *records = 0;
    if (posix_memalign((void **)buffer, 8, *size))
        exit(208);
}

static void CUPTIAPI completed(CUcontext context, uint32_t stream, uint8_t *buffer,
                              size_t size, size_t valid)
{
    CUpti_Activity *record = NULL;
    CUptiResult status;
    pthread_mutex_lock(&output_lock);
    while ((status = cuptiActivityGetNextRecord(buffer, valid, &record)) == CUPTI_SUCCESS) {
        if (record->kind == CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL) {
            CUpti_ActivityKernel10 *k = (void *)record;
            const char *name = k->name ? k->name : "";
            char kind = strstr(name, "wait_copy_i32_kernel") ? 'V' :
                        (strstr(name, "doorbell_wait") || strstr(name, "wait_flag_ge") ||
                         strstr(name, "wait_handoff_kernel")) ? 'W' :
                        strstr(name, "copy_from_mapped") ? 'P' : 'K';
            fprintf(output, "%c,%llu,%llu,0,0,%u\n", kind,
                (unsigned long long)k->start, (unsigned long long)k->end, k->correlationId);
        } else if (record->kind == CUPTI_ACTIVITY_KIND_MEMCPY) {
            CUpti_ActivityMemcpy6 *m = (void *)record;
            fprintf(output, "M,%llu,%llu,%llu,%u,%u\n", (unsigned long long)m->start,
                (unsigned long long)m->end, (unsigned long long)m->bytes, m->copyKind, m->correlationId);
        } else if (record->kind == CUPTI_ACTIVITY_KIND_MEMSET) {
            CUpti_ActivityMemset4 *m = (void *)record;
            fprintf(output, "S,%llu,%llu,0,0,%u\n", (unsigned long long)m->start,
                (unsigned long long)m->end, m->correlationId);
        } else if (record->kind == CUPTI_ACTIVITY_KIND_RUNTIME) {
            CUpti_ActivityAPI *a = (void *)record;
            fprintf(output, "A,%llu,%llu,0,%u,%u\n", (unsigned long long)a->start,
                (unsigned long long)a->end, a->cbid, a->correlationId);
        }
    }
    if (status != CUPTI_ERROR_MAX_LIMIT_REACHED)
        fprintf(output, "E,%u,0,0,0,0\n", (unsigned)status);
    size_t dropped = 0;
    status = cuptiActivityGetNumDroppedRecords(context, stream, &dropped);
    if (status != CUPTI_SUCCESS)
        fprintf(output, "E,%u,0,0,0,0\n", (unsigned)status);
    fprintf(output, "D,%zu,0,0,0,0\n", dropped);
    pthread_mutex_unlock(&output_lock);
    free(buffer);
}

__attribute__((constructor)) static void start(void)
{
    const char *path = getenv("STRATA_ACTIVITY_FILE");
    if (!path) return;
    const char *tier_path = getenv("STRATA_TIER_FILE");
    if (tier_path) {
        tiers = fopen(tier_path, "w");
        if (!tiers) exit(209);
        setvbuf(tiers, NULL, _IOFBF, 1U << 20);
    }
    output = fopen(path, "w");
    if (!output) exit(209);
    setvbuf(output, NULL, _IOFBF, 8U << 20);
    uint64_t timestamp, before = monotonic_ns();
    check(cuptiGetTimestamp(&timestamp), "timestamp");
    fprintf(output, "C,%llu,%llu,%llu,0,0\n", (unsigned long long)timestamp,
        (unsigned long long)before, (unsigned long long)monotonic_ns());
    check(cuptiActivityRegisterCallbacks(allocated, completed), "register callbacks");
    check(cuptiActivityEnable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL), "concurrent kernel");
    check(cuptiActivityEnable(CUPTI_ACTIVITY_KIND_MEMCPY), "memcpy");
    check(cuptiActivityEnable(CUPTI_ACTIVITY_KIND_MEMSET), "memset");
    check(cuptiActivityEnable(CUPTI_ACTIVITY_KIND_RUNTIME), "runtime");
}

__attribute__((destructor)) static void stop(void)
{
    if (!output) return;
    check(cuptiActivityDisable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL), "disable kernel");
    check(cuptiActivityDisable(CUPTI_ACTIVITY_KIND_MEMCPY), "disable memcpy");
    check(cuptiActivityDisable(CUPTI_ACTIVITY_KIND_MEMSET), "disable memset");
    check(cuptiActivityDisable(CUPTI_ACTIVITY_KIND_RUNTIME), "disable runtime");
    check(cuptiActivityFlushAll(0), "flush");
    uint64_t timestamp, before = monotonic_ns();
    check(cuptiGetTimestamp(&timestamp), "final timestamp");
    fprintf(output, "C,%llu,%llu,%llu,0,0\n", (unsigned long long)timestamp,
        (unsigned long long)before, (unsigned long long)monotonic_ns());
    check(cuptiFinalize(), "finalize");
    fclose(output);
    if (tiers) fclose(tiers);
    tiers = NULL;
    output = NULL;
}
