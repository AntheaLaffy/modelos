// SPDX-License-Identifier: MIT
// Shared four-pointer ABI. Page size 1, separate token-major K/V pools.
#ifndef DPS_BATCH_PROTOCOL_H
#define DPS_BATCH_PROTOCOL_H
#define DB_SLOTS 16
#define DB_CONTEXT 2048
#define DB_OUTPUT 256
#define DB_CHUNK 128
#define DB_DESC 4608
// L1 reserves byte offsets 0x1000..0x11ff for completion/timestamps.
#define DB_HEADER 2048
#define DB_WORDS (DB_HEADER+DB_SLOTS*DB_DESC)
#define DB_STATE 0
#define DB_INPUTS 1
#define DB_BUDGET 2
#define DB_CANCEL 3
#define DB_PRODUCED 4
#define DB_PROGRESS 5
#define DB_ID 6
#define DB_TOKENS 32
#define DB_PAGES (DB_TOKENS+DB_CONTEXT)
#define DB_IDS (DB_PAGES+DB_CONTEXT)
#define DB_FREE 0
#define DB_NEW 1
#define DB_RUNNING 2
#define DB_DONE 3
#define DB_CANCELLED 4
// Header: stop, completion, capacity, pages, automatic exit, stage, iteration,
//         engine policy (0=interleave, 1=serial tickets); clocks at 16/18.
#endif
