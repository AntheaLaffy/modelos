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
void mos_core_role_panic(void) __attribute__((noreturn));
#endif
