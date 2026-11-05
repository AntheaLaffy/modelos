/* SPDX-License-Identifier: MIT */
#ifndef MODELOS_ROLE_STEP_H
#define MODELOS_ROLE_STEP_H
#include <linux/types.h>
struct mos_core_disk_segment { u64 sector,destination;u32 bytes; };
/* One owner, fixed Image addresses. bind once; post copies at most eight
 * metadata records; poll services bounded work and returns 0 pending, 1 fenced,
 * or a negative error. Uncertain completion keeps the Step/targets quarantined. */
int mos_core_role_disk_bind(void *disk);
int mos_core_role_disk_post(u64 id,const struct mos_core_disk_segment *,u32 count);
int mos_core_role_disk_poll(void);
/* Runtime typed object-move plans, reserved in the owner's ObjectMemory and
 * retained until the entire Step (including mapping/TLB where needed) fences.
 * C treats Rust Move pointers as opaque; it never constructs their layout. */
int mos_core_role_moves_post(u64 id,const void *const *plans,u32 count);
/* cpu-worker build only: AP initializes once, then polls its exclusive ring.
 * The owner retains CPU args/output until the graph's full completion. */
int mos_core_role_worker_init(void);
int mos_core_role_worker_poll(void);
int mos_core_role_disk_cpu_post(u64 id,const struct mos_core_disk_segment *,u32 count,
                               u64 kernel,u64 args,u32 first,u32 rows);
void mos_core_role_panic(void) __attribute__((noreturn));
#endif
