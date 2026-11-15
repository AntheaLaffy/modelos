// SPDX-License-Identifier: MIT OR Apache-2.0
//! Allocation-free, single-owner adapter over upstream smoltcp 0.12.
//!
//! The device under it is `crate::nic`; this module owns the sockets and
//! the TCP state, and asks the driver for frames.
use core::{
    mem::{align_of, size_of, MaybeUninit},
    ptr::{addr_of, addr_of_mut},
};
use smoltcp::{
    iface::{Config, Interface, SocketHandle, SocketSet, SocketStorage},
    phy::{Device, DeviceCapabilities, Medium, RxToken, TxToken},
    socket::tcp,
    time::{Duration, Instant},
    wire::{EthernetAddress, EthernetFrame, EthernetProtocol, HardwareAddress, IpCidr, IpProtocol, Ipv4Address, Ipv4Packet, TcpPacket},
};
const RX: usize = 16384;
const TX: usize = 32768;
const FRAME: usize = 1536;
const AGAIN: i32 = -11;
const INVALID: i32 = -22;
const RESET: i32 = -104;
/// The device, as the stack calls it.
///
/// The image calls the NIC's Rust functions direct. A test replaces the whole
/// device by defining the `mos_nic_*` C names, which is what it can do from
/// outside this module, so under `test` the calls go through those names.
#[cfg(not(test))]
mod device {
    pub unsafe fn poll()      {super::device::poll()}
    pub unsafe fn flush()     {super::device::flush()}
    pub unsafe fn tx_ready() -> i32 {super::device::tx_ready()}
    pub unsafe fn tx_acquire(bytes: usize) -> *mut u8 {crate::nic::tx_acquire(bytes)}
    pub unsafe fn tx_commit(bytes: usize) -> i32 {crate::nic::tx_commit(bytes)}
    pub unsafe fn receive(out: &mut [u8]) -> i32 {crate::nic::receive(out)}
}
#[cfg(test)]
mod device {
    extern "C" {
        pub fn mos_nic_poll();
        pub fn mos_nic_flush();
        pub fn mos_nic_tx_ready() -> i32;
        pub fn mos_nic_tx_acquire(bytes: usize) -> *mut u8;
        pub fn mos_nic_tx_commit(bytes: usize) -> i32;
        pub fn mos_nic_receive(out: *mut u8, capacity: usize) -> i32;
    }
    pub unsafe fn poll()  {mos_nic_poll()}
    pub unsafe fn flush() {mos_nic_flush()}
    pub unsafe fn tx_ready() -> i32 {mos_nic_tx_ready()}
    pub unsafe fn tx_acquire(bytes: usize) -> *mut u8 {mos_nic_tx_acquire(bytes)}
    pub unsafe fn tx_commit(bytes: usize) -> i32 {mos_nic_tx_commit(bytes)}
    pub unsafe fn receive(out: &mut [u8]) -> i32 {mos_nic_receive(out.as_mut_ptr(), out.len())}
}
/// The role's serial print-and-halt, for a ring the driver no longer shares.
fn halt() -> ! {
    unsafe { crate::platform::envelope::mos_net_panic() }
}
struct Nic {
    frame: [u8; FRAME],
    // The service still listens when its fixed connection storage is full.
    // Defer passive opens instead of letting an absent Socket send a RST.
    blocked_port: Option<u16>,
    // Counters: SYNs deferred, and a deferral not yet described by a snapshot.
    deferred_syns: u64,
    snapshot_due: bool,
}
fn deferred_open(frame: &[u8], port: u16) -> bool {
    let Ok(ethernet) = EthernetFrame::new_checked(frame) else {return false;};
    if ethernet.ethertype() != EthernetProtocol::Ipv4 {return false;}
    let Ok(ip) = Ipv4Packet::new_checked(ethernet.payload()) else {return false;};
    if ip.next_header() != IpProtocol::Tcp {return false;}
    let Ok(tcp) = TcpPacket::new_checked(ip.payload()) else {return false;};
    tcp.dst_port() == port && tcp.syn() && !tcp.ack()
}
struct Receive<'a>(&'a mut [u8]);
struct Transmit;
impl RxToken for Receive<'_> {
    fn consume<R, F>(self, f: F) -> R
    where
        F: FnOnce(&[u8]) -> R,
    {
        f(self.0)
    }
}
impl TxToken for Transmit {
    fn consume<R, F>(self, len: usize, f: F) -> R
    where
        F: FnOnce(&mut [u8]) -> R,
    {
        // The sole owner reserves one fixed DMA descriptor until consume ends.
        // smoltcp writes the complete frame directly into that DMA buffer.
        let buffer = unsafe { device::tx_acquire(len) };
        assert!(!buffer.is_null());
        let result = f(unsafe { core::slice::from_raw_parts_mut(buffer, len) });
        assert_eq!(unsafe { device::tx_commit(len) }, 0);
        result
    }
}
impl Device for Nic {
    type RxToken<'a> = Receive<'a>;
    type TxToken<'a> = Transmit;
    fn receive(&mut self, _: Instant) -> Option<(Receive<'_>, Transmit)> {
        if unsafe { device::tx_ready() } <= 0 {
            return None;
        }
        let n = unsafe { device::receive(&mut self.frame) };
        if n <= 0 || n as usize > FRAME {
            None
        } else if self.blocked_port.is_some_and(|port| deferred_open(&self.frame[..n as usize], port)) {
            // A full accept queue normally drops SYNs for TCP retransmission.
            // Existing data, ACKs and FINs still progress and release storage.
            self.deferred_syns += 1;
            self.snapshot_due = true;
            None
        } else {
            Some((Receive(&mut self.frame[..n as usize]), Transmit))
        }
    }
    fn transmit(&mut self, _: Instant) -> Option<Transmit> {
        if unsafe { device::tx_ready() } > 0 {
            Some(Transmit)
        } else {
            None
        }
    }
    fn capabilities(&self) -> DeviceCapabilities {
        let mut caps = DeviceCapabilities::default();
        caps.medium = Medium::Ethernet;
        caps.max_transmission_unit = 1514;
        caps.max_burst_size = Some(32);
        caps
    }
}
#[repr(C)]
pub struct NetConfig {
    mac: [u8; 6],
    ipv4: [u8; 4],
    gateway: [u8; 4],
    prefix_len: u8,
    reserved: u8,
    port: u16,
    // Connection count chosen by the owner; storage comes from the owner too.
    slots: u32,
    random_seed: u64,
}
// Owner-provided storage, in this order: socket entries, handles, phases,
// receive buffers, transmit buffers. Nothing is sized at compile time.
const ALIGN: usize = 64;
fn align(at: usize, to: usize) -> usize {
    (at + to - 1) & !(to - 1)
}
struct Layout {
    handles: usize,
    phase: usize,
    rx: usize,
    tx: usize,
    bytes: usize,
}
fn layout(slots: usize) -> Option<Layout> {
    let sockets = slots.checked_mul(size_of::<SocketStorage<'static>>())?;
    let handles = align(sockets, align_of::<Option<SocketHandle>>());
    let phase = handles.checked_add(slots.checked_mul(size_of::<Option<SocketHandle>>())?)?;
    let rx = align(phase.checked_add(slots)?, ALIGN);
    let tx = rx.checked_add(slots.checked_mul(RX)?)?;
    let bytes = tx.checked_add(slots.checked_mul(TX)?)?;
    Some(Layout { handles, phase, rx, tx, bytes })
}
struct Stack {
    nic: Nic,
    iface: Interface,
    sockets: SocketSet<'static>,
    handles: &'static mut [Option<SocketHandle>],
    listener: Option<usize>,
    // 0=listening, 1=owned, 2=closing. Only closed, released slots are rearmed.
    phase: &'static mut [u8],
    rx: *mut u8,
    tx: *mut u8,
    port: u16,
    now: u64,
    // Slots by phase (0, 1, 2) and TCP state (smoltcp order) at the latest
    // deferred SYN, and how many deferrals were described this way.
    full_states: [u32; 3 * STATES],
    full_snapshots: u64,
    // Slots holding no socket at all; the listener's slot is not among them.
    empty: usize,
}
const STATES: usize = 11;
fn state_index(state: tcp::State) -> usize {
    match state {
        tcp::State::Closed => 0,
        tcp::State::Listen => 1,
        tcp::State::SynSent => 2,
        tcp::State::SynReceived => 3,
        tcp::State::Established => 4,
        tcp::State::FinWait1 => 5,
        tcp::State::FinWait2 => 6,
        tcp::State::CloseWait => 7,
        tcp::State::Closing => 8,
        tcp::State::LastAck => 9,
        tcp::State::TimeWait => 10,
    }
}
static mut STACK: MaybeUninit<Stack> = MaybeUninit::uninit();
static mut READY: bool = false;
unsafe fn stack() -> &'static mut Stack {
    &mut *addr_of_mut!(STACK).cast::<Stack>()
}
fn instant(ns: u64) -> Instant {
    Instant::from_micros((ns / 1000).min(i64::MAX as u64) as i64)
}
/// Storage bytes for `slots` connections; 0 if the count overflows.
#[no_mangle]
pub extern "C" fn mos_net_storage_bytes(slots: u32) -> u64 {
    layout(slots as usize).map_or(0, |l| l.bytes as u64)
}
#[no_mangle]
pub unsafe extern "C" fn mos_net_init(c: *const NetConfig, storage: *mut u8, bytes: u64, now: u64) -> i32 {
    if *addr_of!(READY) {
        return -16;
    }
    if c.is_null() {
        return INVALID;
    }
    let c = &*c;
    if c.prefix_len > 32 || c.port == 0 || c.mac[0] & 1 != 0 {
        return INVALID;
    }
    // One slot at least, for the listener; storage must hold the whole layout.
    let slots = c.slots as usize;
    let Some(l) = layout(slots) else { return INVALID; };
    if slots == 0 || storage.is_null() || storage as usize % ALIGN != 0 || (bytes as usize) < l.bytes {
        return INVALID;
    }
    let entries = storage.cast::<SocketStorage<'static>>();
    for i in 0..slots {
        entries.add(i).write(SocketStorage::EMPTY);
    }
    let handles = storage.add(l.handles).cast::<Option<SocketHandle>>();
    for i in 0..slots {
        handles.add(i).write(None);
    }
    let phase = storage.add(l.phase);
    phase.write_bytes(0, slots);
    let mut nic = Nic { frame: [0; FRAME], blocked_port: None, deferred_syns: 0, snapshot_due: false };
    let mut config = Config::new(HardwareAddress::Ethernet(EthernetAddress(c.mac)));
    config.random_seed = c.random_seed;
    let mut iface = Interface::new(config, &mut nic, instant(now));
    iface.update_ip_addrs(|ips| {
        ips.push(IpCidr::new(Ipv4Address::from(c.ipv4).into(), c.prefix_len))
            .unwrap();
    });
    if c.gateway != [0; 4] {
        if iface
            .routes_mut()
            .add_default_ipv4_route(Ipv4Address::from(c.gateway))
            .is_err()
        {
            return INVALID;
        }
    }
    let sockets = SocketSet::new(core::slice::from_raw_parts_mut(entries, slots));
    addr_of_mut!(STACK).write(MaybeUninit::new(Stack {
        nic,
        iface,
        sockets,
        handles: core::slice::from_raw_parts_mut(handles, slots),
        listener: None,
        phase: core::slice::from_raw_parts_mut(phase, slots),
        rx: storage.add(l.rx),
        tx: storage.add(l.tx),
        port: c.port,
        now,
        full_states: [0; 3 * STATES],
        full_snapshots: 0,
        empty: slots,
    }));
    ensure_listener(stack());
    addr_of_mut!(READY).write(true);
    0
}
// Keep only one actual listening TCP state, replenished after each SYN.
// SocketSet has fixed storage but unused entries stay EMPTY; only live
// connections and the one listener take TCP dispatch work.
unsafe fn ensure_listener(s: &mut Stack) {
    if let Some(i) = s.listener {
        if let Some(h) = s.handles[i] {
            if s.sockets.get::<tcp::Socket>(h).state() == tcp::State::Listen {
                s.nic.blocked_port = None;
                return;
            }
        }
    }
    s.listener = None;
    let Some(i) = s.handles.iter().position(Option::is_none) else {
        s.nic.blocked_port = Some(s.port);
        return;
    };
    s.nic.blocked_port = None;
    // Unique fixed buffers: a previous socket is removed before reusing i.
    let rx = core::slice::from_raw_parts_mut(s.rx.add(i * RX), RX);
    let tx = core::slice::from_raw_parts_mut(s.tx.add(i * TX), TX);
    let mut socket = tcp::Socket::new(tcp::SocketBuffer::new(rx), tcp::SocketBuffer::new(tx));
    socket.set_congestion_control(tcp::CongestionControl::Reno);
    socket.set_nagle_enabled(false);
    socket.set_ack_delay(None);
    // The owner bounds header/body reads. An admitted Request may prefill
    // for longer than a network-idle interval; its Step fences own lifetime.
    socket.set_timeout(None);
    socket.listen(s.port).unwrap();
    s.handles[i] = Some(s.sockets.add(socket));
    s.empty -= 1;
    s.phase[i] = 0;
    s.listener = Some(i);
}
#[no_mangle]
pub unsafe extern "C" fn mos_net_poll(now: u64) -> i32 {
    if !*addr_of!(READY) {
        return -19;
    }
    let s = stack();
    if now < s.now {
        return INVALID;
    }
    s.now = now;
    unsafe { device::poll() };
    // Upstream's poll() drains until empty. Use bounded ingress/egress passes
    // so a flood cannot prevent Step progress or HTTP admission in the owner.
    for _ in 0..32 {
        if s.iface
            .poll_ingress_single(instant(now), &mut s.nic, &mut s.sockets)
            == smoltcp::iface::PollIngressSingleResult::None
        {
            break;
        }
        ensure_listener(s);
    }
    if s.nic.snapshot_due {
        s.nic.snapshot_due = false;
        s.full_snapshots += 1;
        s.full_states = [0; 3 * STATES];
        for i in 0..s.handles.len() {
            if let Some(h) = s.handles[i] {
                let state = state_index(s.sockets.get::<tcp::Socket>(h).state());
                s.full_states[s.phase[i].min(2) as usize * STATES + state] += 1;
            }
        }
    }
    // Upstream emits at most one segment per socket per pass. Drain a bounded
    // Step batch before publishing the NIC ring, including multi-MSS SSE.
    for _ in 0..32 {
        if s.iface
            .poll_egress(instant(now), &mut s.nic, &mut s.sockets)
            == smoltcp::iface::PollResult::None
        {
            break;
        }
    }
    unsafe { device::flush() };
    for i in 0..s.handles.len() {
        let Some(h) = s.handles[i] else {
            continue;
        };
        if s.phase[i] != 1 && s.sockets.get::<tcp::Socket>(h).state() == tcp::State::Closed {
            s.sockets.remove(h);
            s.handles[i] = None;
            s.empty += 1;
            s.phase[i] = 0;
        }
    }
    ensure_listener(s);
    0
}
/// Absolute next TCP/ARP deadline; u64::MAX means ingress is the only wake.
/// The owner rechecks its socket/rings with interrupts masked before sleeping.
#[no_mangle]
pub unsafe extern "C" fn mos_net_next_poll_ns(now: u64) -> u64 {
    if !*addr_of!(READY) {
        return u64::MAX;
    }
    let s = stack();
    s.iface
        .poll_at(instant(now), &s.sockets)
        .map(|at| (at.total_micros().max(0) as u64).saturating_mul(1000))
        .unwrap_or(u64::MAX)
}
#[no_mangle]
pub unsafe extern "C" fn mos_net_accept() -> i32 {
    if !*addr_of!(READY) {
        return -19;
    }
    let s = stack();
    for i in 0..s.handles.len() {
        let Some(h) = s.handles[i] else {
            continue;
        };
        let socket = s.sockets.get::<tcp::Socket>(h);
        if s.phase[i] == 0
            && matches!(
                socket.state(),
                tcp::State::Established | tcp::State::CloseWait
            )
        {
            s.phase[i] = 1;
            return i as i32;
        }
    }
    AGAIN
}
unsafe fn owned(index: u32) -> Option<&'static mut tcp::Socket<'static>> {
    if !*addr_of!(READY) {
        return None;
    }
    let s = stack();
    let i = index as usize;
    if i >= s.handles.len() {
        return None;
    }
    if s.phase[i] != 1 {
        return None;
    }
    Some(s.sockets.get_mut::<tcp::Socket>(s.handles[i]?))
}
#[no_mangle]
pub unsafe extern "C" fn mos_net_read(index: u32, out: *mut u8, len: usize) -> i32 {
    if len > i32::MAX as usize || (len != 0 && out.is_null()) {
        return INVALID;
    }
    let Some(socket) = owned(index) else {
        return INVALID;
    };
    if len == 0 {
        return 0;
    }
    if socket.can_recv() {
        return socket
            .recv_slice(core::slice::from_raw_parts_mut(out, len))
            .map(|n| n as i32)
            .unwrap_or(RESET);
    }
    if socket.may_recv() {
        AGAIN
    } else if matches!(
        socket.state(),
        tcp::State::CloseWait | tcp::State::LastAck | tcp::State::TimeWait
    ) {
        0
    } else {
        RESET
    }
}
#[no_mangle]
pub unsafe extern "C" fn mos_net_write(index: u32, data: *const u8, len: usize) -> i32 {
    if len > i32::MAX as usize || (len != 0 && data.is_null()) {
        return INVALID;
    }
    let Some(socket) = owned(index) else {
        return INVALID;
    };
    if len == 0 {
        return 0;
    }
    if !socket.may_send() {
        return RESET;
    }
    if !socket.can_send() {
        return AGAIN;
    }
    socket
        .send_slice(core::slice::from_raw_parts(data, len))
        .map(|n| n as i32)
        .unwrap_or(RESET)
}
unsafe fn release(index: u32, abort: bool) -> i32 {
    let Some(socket) = owned(index) else {
        return INVALID;
    };
    if abort {
        socket.abort();
    } else {
        socket.close();
    }
    stack().phase[index as usize] = 2;
    0
}
/// Only the HTTP owner knows which connection is between Requests. Yield
/// one empty, fully acknowledged keep-alive while fewer empty slots remain
/// beside the listener's than passive opens the owner accepts in one pass
/// (4; at most 1/32 of storage, at least 1), so a burst of SYNs finds a
/// listener and storage to rearm into at once instead of waiting for SYN
/// retransmissions.
#[no_mangle]
pub unsafe extern "C" fn mos_net_reclaim_idle(index: u32) -> i32 {
    if !*addr_of!(READY) {return -19;}
    let s = stack();
    let spare = (s.handles.len() / 32).clamp(1, 4);
    if s.empty >= spare || s.handles.iter().enumerate().any(|(i,h)| {
        s.phase[i] == 2 && h.is_some_and(|h| s.sockets.get::<tcp::Socket>(h).state() == tcp::State::Closed)
    }) {return 0;}
    let Some(socket) = owned(index) else {return INVALID;};
    if socket.recv_queue() != 0 || socket.send_queue() != 0 {return 0;}
    let rc = release(index, true);
    if rc == 0 {1} else {rc}
}
/// Deferrals described so far, so the owner can describe its own side of one.
#[no_mangle]
pub unsafe extern "C" fn mos_net_full_snapshots() -> u64 {
    if !*addr_of!(READY) {return 0;}
    stack().full_snapshots
}
/// Counters for the owner's profile: deferred SYNs, described deferrals,
/// then slots by phase (0..3) x TCP state (smoltcp order) at the latest one.
/// Writes at most `n` values and returns how many it wrote; `reset` clears.
#[no_mangle]
pub unsafe extern "C" fn mos_net_diagnostics(out: *mut u64, n: u32, reset: i32) -> i32 {
    if !*addr_of!(READY) {return -19;}
    let s = stack();
    let mut values = [0u64; 2 + 3 * STATES];
    values[0] = s.nic.deferred_syns;
    values[1] = s.full_snapshots;
    for (v, c) in values[2..].iter_mut().zip(s.full_states.iter()) {*v = *c as u64;}
    let count = values.len().min(n as usize);
    if !out.is_null() {core::ptr::copy_nonoverlapping(values.as_ptr(), out, count);}
    if reset != 0 {
        s.nic.deferred_syns = 0;
        s.full_snapshots = 0;
        s.full_states = [0; 3 * STATES];
    }
    count as i32
}
#[no_mangle]
pub unsafe extern "C" fn mos_net_close(index: u32) -> i32 {
    release(index, false)
}
#[no_mangle]
pub unsafe extern "C" fn mos_net_abort(index: u32) -> i32 {
    release(index, true)
}

/// Owner Step boundary: copies queued by all writes are dispatched together.
/// Poll and flush both progress ACKs/timers; writes never notify hardware.
#[no_mangle]
pub unsafe extern "C" fn mos_net_flush(now: u64) -> i32 {
    mos_net_poll(now)
}

#[cfg(test)]
#[path = "stack_tests.rs"]
mod tests;
