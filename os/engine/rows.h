/* SPDX-License-Identifier: MIT */
#ifndef MODELOS_ENGINE_ROWS_H
#define MODELOS_ENGINE_ROWS_H
/* First member of an owner-held Request record. Key lifetime equals used;
 * slotted rows retain their bank even while not live. No model geometry here. */
struct mos_request_row {unsigned char used,live,slotted,reserved;u32 bank,slot,generation,request;};
int mos_request_rows_find(const void *,size_t stride,u32 count,u32 slot,u32 generation,u32 request);
int mos_request_rows_empty(const void *,size_t stride,u32 count);
int mos_request_rows_any(const void *,size_t stride,u32 count);
int mos_request_rows_live(const void *,size_t stride,u32 count);
int mos_request_rows_bank(const void *,size_t stride,u32 count,u32 bank_capacity);
#endif
