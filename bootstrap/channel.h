/* SPDX-License-Identifier: MIT */
#ifndef MODELOS_CAPTURE_CHANNEL_H
#define MODELOS_CAPTURE_CHANNEL_H
#include <linux/types.h>
/* Offline owner operation over an actual RM-returned instance allocation. */
int modelos_capture_channel_replay(u64 physical,u64 bytes,u32 tier,u32 *roots);
#endif
