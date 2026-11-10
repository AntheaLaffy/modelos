/* SPDX-License-Identifier: MIT */
#ifndef MODELOS_NET_H
#define MODELOS_NET_H
#ifdef __KERNEL__
#include <linux/types.h>
typedef u64 mos_net_u64;
typedef u32 mos_net_u32;
typedef u16 mos_net_u16;
typedef u8 mos_net_u8;
#else
#include <stdint.h>
#include <stddef.h>
typedef uint64_t mos_net_u64;
typedef uint32_t mos_net_u32;
typedef uint16_t mos_net_u16;
typedef uint8_t mos_net_u8;
#endif
#define MOS_NET_RX_BYTES 16384
#define MOS_NET_TX_BYTES 32768
#define MOS_NET_FRAME_BYTES 1536
struct mos_net_config {
 mos_net_u8 mac[6], ipv4[4], gateway[4], prefix_len, reserved;
 mos_net_u16 port; /* host byte order */
 mos_net_u32 slots; /* connections, chosen by the owner */
 mos_net_u64 random_seed;
};
/* Bytes of storage init needs for `slots` connections; 0 on overflow. */
mos_net_u64 mos_net_storage_bytes(mos_net_u32 slots);
/* One owner, no locks, callbacks, IRQs, tasks or request-time allocation.
 * Initialize once after mos_nic_init. All times are monotonic nanoseconds.
 * poll services bounded NIC/TCP work, retransmits and close timers. Call on
 * every owner iteration, including while output is backpressured/idle.
 * init takes 64-byte-aligned owner storage of mos_net_storage_bytes(slots),
 * kept for the owner's lifetime; nothing is sized at compile time.
 * accept returns a slot [0, slots), or -EAGAIN. A slot is owned until
 * close/abort; do not retain its index across release or share it with workers.
 * read/write return byte counts (partial progress is normal), -EAGAIN when
 * blocked, or another negative Linux errno. read==0 is orderly peer EOF;
 * write==0 only for zero bytes. write copies bytes into the slot's fixed TX
 * buffer; acknowledgement of a token by the owner may follow that copy.
 * close drains queued bytes then FIN; abort drops bytes and sends RST.
 * Both release the owner's index immediately. The slot is internally retained
 * until TCP teardown completes, then becomes a listener again. No new accept
 * reuses it during teardown. At capacity the open port defers new SYNs for
 * TCP retransmission instead of rejecting them as a closed port; established
 * traffic and teardown continue. The owner must cancel its Request on peer loss.
 */
int mos_net_init(const struct mos_net_config *, void *storage, mos_net_u64 bytes,
                 mos_net_u64 now_ns);
int mos_net_poll(mos_net_u64 now_ns);
/* Absolute TCP/ARP deadline, UINT64_MAX if only ingress can make progress. */
mos_net_u64 mos_net_next_poll_ns(mos_net_u64 now_ns);
/* After queueing every Request's SSE for a Step, flush ONCE. write only copies
 * into TCP storage; it never polls the socket set or kicks the NIC. flush/poll
 * drain bounded ingress and up to 32 egress passes and publish all descriptors,
 * at most one notification per queue (zero when vhost suppresses it). A full
 * ring, congestion/window limit or >32 segments requires later polls. Do not
 * delay ACKs, retransmits or backpressure progress until a Step completes.
 */
int mos_net_flush(mos_net_u64 now_ns);
int mos_net_accept(void);
/* HTTP owner only, on a connection that finished a Request and waits empty.
 * While fewer empty slots remain beside the listener's than passive opens the
 * owner accepts in one pass (4; at most 1/32 of storage, at least 1), abort
 * one such keep-alive after both byte queues drain, so a burst of SYNs finds a
 * listener and storage at once rather than after SYN retransmissions.
 * 1 yielded, 0 no need/bytes pending, negative errno. Never call for a fresh
 * connection or an admitted/partially received Request. */
int mos_net_reclaim_idle(mos_net_u32 connection);
/* Profile counters: SYNs deferred while storage was full, deferrals described,
 * then slots by phase (listen/owned/closing) x TCP state (smoltcp order, 11)
 * at the latest one. Returns values written; reset clears them. */
int mos_net_diagnostics(mos_net_u64 *out, mos_net_u32 n, int reset);
mos_net_u64 mos_net_full_snapshots(void);
int mos_net_read(mos_net_u32 connection, void *, size_t);
int mos_net_write(mos_net_u32 connection, const void *, size_t);
int mos_net_close(mos_net_u32 connection);
int mos_net_abort(mos_net_u32 connection);
/* Hardware boundary. Copies complete Ethernet frames, without virtio headers.
 * No frame pointer escapes these calls. init returns the hardware MAC.
 * receive: length, 0 if empty, negative errno; oversized/malformed RX is dropped.
 * tx_ready reserves no state; only the owner calls it/send. send returns 0 on
 * immediate copied submission (legacy ABI); -EAGAIN if full. poll reclaims TX.
 * tx_acquire reserves one owner-only DMA frame; commit enqueues it. Its pointer
 * expires on commit; do not retain it. flush publishes RX refills and TX frames
 * and notifies once per queue if required. The legacy copy-send call flushes
 * immediately; the new smoltcp adapter uses acquire/commit exclusively.
 * A real NIC implements this frame boundary without changing TCP/owner code.
 */
int mos_nic_init(mos_net_u8 mac[6]);
void mos_nic_poll(void);
int mos_nic_receive(void *, size_t);
int mos_nic_tx_ready(void);
int mos_nic_send(const void *, size_t);
void *mos_nic_tx_acquire(size_t);
int mos_nic_tx_commit(size_t);
void mos_nic_flush(void);
struct mos_nic_stats {
 mos_net_u64 tx_frames, tx_bytes, tx_kicks, rx_frames, rx_kicks, copy_bytes;
 mos_net_u64 tx_kick_ns, rx_kick_ns;
};
void mos_nic_stats(struct mos_nic_stats *, int reset);
void mos_net_panic(void) __attribute__((noreturn));
#endif
