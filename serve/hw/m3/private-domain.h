/* SPDX-License-Identifier: MIT */
/* Sole-owner scope for the supported explicit private VAS constructor.
 * Read actual successful GSP replies, not a requested-size output assumption.
 * Pinned vaspace_api.c/gpu_vaspace.c retain base and base+size-1 for index0,
 * flags0. Scope adds VA authority only; physical ObjectMemory is unchanged. */
#ifndef MODELOS_PRIVATE_DOMAIN_H
#define MODELOS_PRIVATE_DOMAIN_H
#include "runtime.h"
struct m3_domain_trace {
    struct m3_image_domain domain;
    u32 alloc_sequence, root_sequence;
    bool allocated, rooted, invalid;
};
static inline u32 m3_domain_u32(const u8 *p) {
    return (u32)p[0] | (u32)p[1]<<8 | (u32)p[2]<<16 | (u32)p[3]<<24;
}
static inline u64 m3_domain_u64(const u8 *p) {
    return m3_domain_u32(p) | (u64)m3_domain_u32(p+4)<<32;
}
static inline void m3_domain_request(struct m3_domain_trace *t,const u8 *p,u32 n) {
    if (n<64 || t->invalid) return;
    u32 fn=m3_domain_u32(p+12),seq=m3_domain_u32(p+24);
    u32 client=m3_domain_u32(p+32),parent=m3_domain_u32(p+36);
    u32 object=m3_domain_u32(p+40),cls=m3_domain_u32(p+44);
    if (fn==0x67 && cls==0x90f1 && n>=120) {
        const u8 *a=p+64;
        if (m3_domain_u32(a) || m3_domain_u32(a+4) ||
            m3_domain_u64(a+8)!=(1ULL<<47)-4096 ||
            m3_domain_u64(a+16) || m3_domain_u64(a+24) ||
            m3_domain_u32(a+32) || m3_domain_u64(a+40)!=4096 || m3_domain_u32(a+48)) return;
        if (t->domain.client || !client || !object || !seq) {t->invalid=true;return;}
        t->domain=(struct m3_image_domain){.version=1,.client=client,.vas=object,
            .va=4096,.bytes=(1ULL<<47)-4096};
        t->alloc_sequence=seq;
    } else if (fn==0x4c && client==t->domain.client && client) {
        if (object==0x80180e || object==0x801813 || object==0x801814) {
            t->invalid=true;return; /* resizing/replacing requires a new contract */
        }
        if (parent!=t->domain.vas || object!=0x90f10106) return;
        if (n<112 || t->root_sequence || !seq) {t->invalid=true;return;}
        const u8 *a=p+72;
        u64 page=m3_domain_u64(a+8),low=m3_domain_u64(a+16),high=m3_domain_u64(a+24);
        u32 count=m3_domain_u32(a+32),tops=0;
        if (!count || count>6 || n<112+count*24 || !page || (page&(page-1)) ||
            (low&(page-1)) || ((high+1)&(page-1)) || low<4096 || low>high || high>=(1ULL<<47)) {
            t->invalid=true;return;
        }
        for (u32 i=0;i<count;i++) {
            const u8 *level=a+40+i*24;
            if (level[20]!=56) continue;
            u32 space=m3_domain_u32(level+16);
            if (++tops!=1 || m3_domain_u64(level+8)!=16 || space>1) {t->invalid=true;return;}
            t->domain.root=m3_domain_u64(level);
            t->domain.tier=(space==1);
        }
        if (tops!=1 || !t->domain.root || (t->domain.root&4095)) {t->invalid=true;return;}
        t->domain.protected_va=low;t->domain.protected_bytes=high+1-low;
        t->root_sequence=seq;
    }
}
static inline void m3_domain_reply(struct m3_domain_trace *t,const u8 *p,u32 n) {
    if (n<32 || t->invalid) return;
    u32 fn=m3_domain_u32(p+12),seq=m3_domain_u32(p+24);
    bool *done=0;
    if (seq && seq==t->alloc_sequence && fn==0x67) done=&t->allocated;
    else if (seq && seq==t->root_sequence && fn==0x4c) done=&t->rooted;
    if (!done) return; /* other GSP notifications keep their own sequence semantics */
    if (*done || m3_domain_u32(p+16) || m3_domain_u32(p+20)) {t->invalid=true;return;}
    *done=true;
}
static inline bool m3_domain_finish(const struct m3_domain_trace *t,u64 root,u32 tier,
                                    struct m3_image_domain *out) {
    if (t->invalid || !t->allocated || !t->rooted ||
        t->domain.root!=root || t->domain.tier!=tier) return false;
    *out=t->domain;
    return true;
}
#endif
