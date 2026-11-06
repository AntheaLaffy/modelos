/* SPDX-License-Identifier: MIT */
#ifndef MODELOS_REGISTER_SETUP_H
#define MODELOS_REGISTER_SETUP_H
/* NV906F DMA packet format; NVCDC0 register methods shared by CEC0.
 * Prove that a setup PB needs only its explicitly copied command bytes and
 * release target, not a restored model snapshot. Loading MME instruction RAM
 * is configuration; invoking a macro, dispatching PCAS, DMA/copy or an unknown
 * method is deliberately not admitted. Unknown programs retain the complete
 * restore path. The owner passes one bound bit per channel across its PBs.
 */
static bool mos_setup_method(u32 sub, u32 method, u32 value, bool *bound) {
    if (!method) {
        if (sub == 1 && value == 0xcec0) {
            *bound = true;
            return true;
        }
        return sub == 4 && value == 0xcab5; /* bind only, no CE work */
    }
    if (sub != 1 || !*bound)
        return false;
    switch (method) {
    case 0x100: /* NO_OPERATION */
    case 0x114: case 0x118: /* LOAD_MME_INSTRUCTION_RAM{_POINTER,} */
    case 0x11c: case 0x120: /* LOAD_MME_START_ADDRESS_RAM{_POINTER,} */
    case 0x200: case 0x204: case 0x208: /* VALID_SPAN_OVERFLOW_AREA */
    case 0x248: /* CWD_REF_COUNTER */
    case 0x288: /* QMD_VERSION */
    case 0x2a0: case 0x2a4: /* SHARED_MEMORY_WINDOW */
    case 0x2e4: case 0x2e8: case 0x2ec: /* LOCAL_MEMORY_NON_THROTTLED */
    case 0x310: /* SPA_VERSION */
    case 0x790: case 0x794: /* LOCAL_MEMORY */
    case 0x7ac: /* TEXTURE_HEADER_VERSION */
    case 0x7b0: case 0x7b4: /* LOCAL_MEMORY_WINDOW */
    case 0x155c: case 0x1560: case 0x1564: /* TEX_SAMPLER_POOL */
    case 0x1574: case 0x1578: case 0x157c: /* TEX_HEADER_POOL */
    case 0x1b00: case 0x1b04: case 0x1b08: /* REPORT_SEMAPHORE address/value */
    case 0x25f8: case 0x25fc: /* TRAP_HANDLER address, not invocation */
        return true;
    case 0x1b0c: /* release four words, no acquire/reduction/conditional trap */
        return value == 0;
    default:
        return false;
    }
}
static u32 mos_setup_word(const u8 *data) {
    return (u32)data[0] | (u32)data[1] << 8 | (u32)data[2] << 16 | (u32)data[3] << 24;
}
static bool mos_setup_registers(const u8 *data, u64 bytes, bool *bound) {
    if (!bytes || bytes & 3)
        return false;
    u64 at = 0;
    while (at < bytes) {
        u32 h = mos_setup_word(data + at), kind = h >> 29;
        u32 count = (h >> 16) & 8191, method = (h & 8191) * 4, sub = (h >> 13) & 7;
        at += 4;
        if (kind == 4) {
            if (!mos_setup_method(sub, method, count, bound))
                return false;
            continue;
        }
        if ((kind != 1 && kind != 3 && kind != 5) || !count || count > (bytes-at)/4)
            return false;
        for (u32 i = 0; i < count; i++) {
            u32 delta = kind == 1 ? i * 4 : kind == 5 && i ? 4 : 0;
            if (!mos_setup_method(sub, method + delta, mos_setup_word(data + at), bound))
                return false;
            at += 4;
        }
    }
    return true;
}
#endif
