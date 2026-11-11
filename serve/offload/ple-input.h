/* SPDX-License-Identifier: MIT */
#ifndef MODELOS_PLE_INPUT_H
#define MODELOS_PLE_INPUT_H
#include "catalog.h"
/* One Instance's production PLE history/hash -> cold row Move -> IQ4_NL
 * decode dependency. Caller pins output and history until retirement and
 * keeps the selected immutable source bound. No worker owns the disk bridge.
 * Tokens/history are snapshotted before posting; history commits only after
 * every decoded row fences. A failed gather never advances token history. */
/* Eight tokens of sixteen rows. Each row lands in its own page. */
#define MOS_PLE_ROWS 128U
#define MOS_PLE_ROW_STRIDE 4096U
enum mos_ple_input_state {
 MOS_PLE_EMPTY,MOS_PLE_HASH_POST,MOS_PLE_HASH_POLL,MOS_PLE_ROWS_POST,
 MOS_PLE_ROWS_POLL,MOS_PLE_DECODE_POST,MOS_PLE_DECODE_POLL,MOS_PLE_READY,MOS_PLE_FAILED,MOS_PLE_QUARANTINED
};
struct mos_ple_input {
 int tokens[8],next[2],*history,row_next[8][2],per_row;
 mos_u32 rows[MOS_PLE_ROWS],shifts[MOS_PLE_ROWS],count;
 mos_u64 logical,table_rows,ticket,buffer_physical;
 const unsigned char *buffer;
 float *output;
 enum mos_ple_input_state state;
 int result;
};
int mos_ple_input_start(struct mos_ple_input *,const struct mos_source_object *,
 const int *tokens,mos_u32 count,int history[2],const unsigned char *buffer,mos_u64 buffer_physical,float *output,mos_u64 output_bytes);
/*0 pending,1 decoded output/history committed,negative fenced failure or-117
 * unknown ownership. The same coordinator/Move port as expert inputs. */
/* count independent rows (a slot window): row r has its own history row_history[2r..2r+1], advanced in place at the end. */
int mos_ple_input_start_rows(struct mos_ple_input *,const struct mos_source_object *,
 const int *tokens,mos_u32 count,int *row_history,const unsigned char *buffer,mos_u64 buffer_physical,float *output,mos_u64 output_bytes);
int mos_ple_input_poll(struct mos_ple_input *);
/* Does not free output. Fence later GPU consumers before freeing that object.
 * Unknown CPU/disk ownership cannot retire the context. */
int mos_ple_input_retire(struct mos_ple_input *);
#endif
