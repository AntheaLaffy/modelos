// SPDX-License-Identifier: MIT OR Apache-2.0
//! Allocation-free, single-owner adapter over upstream smoltcp 0.12.
#![no_std]
use core::{
    mem::MaybeUninit,
    ptr::{addr_of, addr_of_mut},
};
use smoltcp::{
    iface::{Config, Interface, SocketHandle, SocketSet, SocketStorage},
    phy::{Device, DeviceCapabilities, Medium, RxToken, TxToken},
    socket::tcp,
    time::{Duration, Instant},
    wire::{EthernetAddress, HardwareAddress, IpCidr, Ipv4Address},
};
const SLOTS: usize = 128;
const RX: usize = 16384;
const TX: usize = 32768;
const FRAME: usize = 1536;
const AGAIN: i32 = -11;
const INVALID: i32 = -22;
const RESET: i32 = -104;
extern "C" {
    fn mos_nic_poll();
    fn mos_nic_receive(out: *mut u8, capacity: usize) -> i32;
    fn mos_nic_tx_ready() -> i32;
    fn mos_nic_send(data: *const u8, bytes: usize) -> i32;
    fn mos_net_panic() -> !;
}
#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    unsafe { mos_net_panic() }
}
struct Nic {
    frame: [u8; FRAME],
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
        let mut frame = [0u8; FRAME];
        let result = f(&mut frame[..len]);
        // tx_ready and send are serialized with the sole owner. Device capacity
        // cannot disappear between them. Losing a submitted frame is a fault.
        assert_eq!(unsafe { mos_nic_send(frame.as_ptr(), len) }, 0);
        result
    }
}
impl Device for Nic {
    type RxToken<'a> = Receive<'a>;
    type TxToken<'a> = Transmit;
    fn receive(&mut self, _: Instant) -> Option<(Receive<'_>, Transmit)> {
        if unsafe { mos_nic_tx_ready() } <= 0 {
            return None;
        }
        let n = unsafe { mos_nic_receive(self.frame.as_mut_ptr(), FRAME) };
        if n <= 0 || n as usize > FRAME {
            None
        } else {
            Some((Receive(&mut self.frame[..n as usize]), Transmit))
        }
    }
    fn transmit(&mut self, _: Instant) -> Option<Transmit> {
        if unsafe { mos_nic_tx_ready() } > 0 {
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
    random_seed: u64,
}
// All large buffers reside in BSS. No init-time temporary on the kernel stack.
static mut RX_BUFS: [[u8; RX]; SLOTS] = [[0; RX]; SLOTS];
static mut TX_BUFS: [[u8; TX]; SLOTS] = [[0; TX]; SLOTS];
static mut STORAGE: [SocketStorage<'static>; SLOTS] = [SocketStorage::EMPTY; SLOTS];
struct Stack {
    nic: Nic,
    iface: Interface,
    sockets: SocketSet<'static>,
    handles: [SocketHandle; SLOTS],
    // 0=listening, 1=owned, 2=closing. Only closed, released slots are rearmed.
    phase: [u8; SLOTS],
    port: u16,
    now: u64,
}
static mut STACK: MaybeUninit<Stack> = MaybeUninit::uninit();
static mut READY: bool = false;
unsafe fn stack() -> &'static mut Stack {
    &mut *addr_of_mut!(STACK).cast::<Stack>()
}
fn instant(ns: u64) -> Instant {
    Instant::from_micros((ns / 1000).min(i64::MAX as u64) as i64)
}
#[no_mangle]
pub unsafe extern "C" fn mos_net_init(c: *const NetConfig, now: u64) -> i32 {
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
    let mut nic = Nic { frame: [0; FRAME] };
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
    let storage = &mut *addr_of_mut!(STORAGE);
    let mut sockets = SocketSet::new(&mut storage[..]);
    let rx = &mut *addr_of_mut!(RX_BUFS);
    let tx = &mut *addr_of_mut!(TX_BUFS);
    let mut handles = [SocketHandle::default(); SLOTS];
    for (i, (r, t)) in rx.iter_mut().zip(tx.iter_mut()).enumerate() {
        let mut socket = tcp::Socket::new(
            tcp::SocketBuffer::new(&mut r[..]),
            tcp::SocketBuffer::new(&mut t[..]),
        );
        socket.set_congestion_control(tcp::CongestionControl::Reno);
        socket.set_nagle_enabled(false);
        socket.set_ack_delay(None);
        socket.set_timeout(Some(Duration::from_secs(30)));
        socket.listen(c.port).unwrap();
        handles[i] = sockets.add(socket);
    }
    addr_of_mut!(STACK).write(MaybeUninit::new(Stack {
        nic,
        iface,
        sockets,
        handles,
        phase: [0; SLOTS],
        port: c.port,
        now,
    }));
    addr_of_mut!(READY).write(true);
    0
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
    mos_nic_poll();
    // Upstream's poll() drains until empty. Use bounded ingress/egress passes
    // so a flood cannot prevent Step progress or HTTP admission in the owner.
    for _ in 0..32 {
        if s.iface
            .poll_ingress_single(instant(now), &mut s.nic, &mut s.sockets)
            == smoltcp::iface::PollIngressSingleResult::None
        {
            break;
        }
    }
    s.iface
        .poll_egress(instant(now), &mut s.nic, &mut s.sockets);
    for i in 0..SLOTS {
        let socket = s.sockets.get_mut::<tcp::Socket>(s.handles[i]);
        if s.phase[i] != 1 && socket.state() == tcp::State::Closed {
            socket.listen(s.port).unwrap();
            s.phase[i] = 0;
        }
    }
    0
}
#[no_mangle]
pub unsafe extern "C" fn mos_net_accept() -> i32 {
    if !*addr_of!(READY) {
        return -19;
    }
    let s = stack();
    for i in 0..SLOTS {
        let socket = s.sockets.get::<tcp::Socket>(s.handles[i]);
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
    if !*addr_of!(READY) || index as usize >= SLOTS {
        return None;
    }
    let s = stack();
    let i = index as usize;
    if s.phase[i] != 1 {
        return None;
    }
    Some(s.sockets.get_mut::<tcp::Socket>(s.handles[i]))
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
#[no_mangle]
pub unsafe extern "C" fn mos_net_close(index: u32) -> i32 {
    release(index, false)
}
#[no_mangle]
pub unsafe extern "C" fn mos_net_abort(index: u32) -> i32 {
    release(index, true)
}
