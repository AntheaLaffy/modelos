// SPDX-License-Identifier: MIT OR Apache-2.0
//! Exercise the real TCP adapter against an upstream client over a frame link.
extern crate std;
use super::*;
use std::{boxed::Box, collections::VecDeque, sync::Mutex, vec, vec::Vec};
static SERVER_RX: Mutex<VecDeque<Vec<u8>>> = Mutex::new(VecDeque::new());
static CLIENT_RX: Mutex<VecDeque<Vec<u8>>> = Mutex::new(VecDeque::new());
static mut SERVER_TX: [u8; FRAME] = [0; FRAME];
#[no_mangle] extern "C" fn mos_nic_poll() {}
#[no_mangle] unsafe extern "C" fn mos_nic_receive(out: *mut u8, capacity: usize) -> i32 {
    let Some(frame) = SERVER_RX.lock().unwrap().pop_front() else {return 0;};
    assert!(frame.len() <= capacity);
    core::ptr::copy_nonoverlapping(frame.as_ptr(), out, frame.len());
    frame.len() as i32
}
#[no_mangle] extern "C" fn mos_nic_tx_ready() -> i32 {1}
#[no_mangle] extern "C" fn mos_nic_tx_acquire(bytes: usize) -> *mut u8 {
    assert!(bytes <= FRAME);addr_of_mut!(SERVER_TX).cast::<u8>()
}
#[no_mangle] unsafe extern "C" fn mos_nic_tx_commit(bytes: usize) -> i32 {
    CLIENT_RX.lock().unwrap().push_back(core::slice::from_raw_parts(addr_of!(SERVER_TX).cast::<u8>(), bytes).to_vec());0
}
#[no_mangle] extern "C" fn mos_nic_flush() {}
#[no_mangle] extern "C" fn mos_net_panic() -> ! {panic!("TCP adapter panicked")}
struct ClientNic;
struct ClientRx(Vec<u8>);
struct ClientTx;
impl RxToken for ClientRx {
    fn consume<R, F: FnOnce(&[u8]) -> R>(self, f: F) -> R {f(&self.0)}
}
impl TxToken for ClientTx {
    fn consume<R, F: FnOnce(&mut [u8]) -> R>(self, len: usize, f: F) -> R {
        let mut frame = vec![0; len];let result = f(&mut frame);
        SERVER_RX.lock().unwrap().push_back(frame);result
    }
}
impl Device for ClientNic {
    type RxToken<'a> = ClientRx;
    type TxToken<'a> = ClientTx;
    fn receive(&mut self, _: Instant) -> Option<(ClientRx, ClientTx)> {
        CLIENT_RX.lock().unwrap().pop_front().map(|frame| (ClientRx(frame), ClientTx))
    }
    fn transmit(&mut self, _: Instant) -> Option<ClientTx> {Some(ClientTx)}
    fn capabilities(&self) -> DeviceCapabilities {
        let mut caps = DeviceCapabilities::default();caps.medium=Medium::Ethernet;caps.max_transmission_unit=1514;caps
    }
}
fn pump(iface: &mut Interface, nic: &mut ClientNic, sockets: &mut SocketSet<'_>, now: &mut u64) {
    *now += 1_000_000;
    iface.poll(instant(*now), nic, sockets);
    assert_eq!(unsafe {mos_net_poll(*now)}, 0);
}
// The owner chooses the count at run time; any count behaves the same.
const SLOTS: usize = 5;
#[test]
fn full_listener_defers_syn_without_resetting_existing_connections() {
    let mut now=0;
    let config=NetConfig{mac:[2,0,0,0,0,15],ipv4:[10,0,2,15],gateway:[0;4],prefix_len:24,reserved:0,port:8000,slots:SLOTS as u32,random_seed:1};
    let bytes=mos_net_storage_bytes(SLOTS as u32);assert!(bytes>0);
    let storage=unsafe {std::alloc::alloc(std::alloc::Layout::from_size_align(bytes as usize,ALIGN).unwrap())};
    assert_eq!(unsafe {mos_net_init(&config,storage,bytes,now)},0);
    let mut nic=ClientNic;
    let mut iface=Interface::new(Config::new(EthernetAddress([2,0,0,0,0,2]).into()),&mut nic,instant(now));
    iface.update_ip_addrs(|ips|ips.push(IpCidr::new(Ipv4Address::new(10,0,2,2).into(),24)).unwrap());
    let storage=Box::leak((0..SLOTS+2).map(|_|SocketStorage::EMPTY).collect::<Vec<_>>().into_boxed_slice());
    let mut sockets=SocketSet::new(&mut storage[..]);let mut handles=Vec::new();let mut accepted=Vec::new();
    let connect=|sockets:&mut SocketSet<'_>,iface:&mut Interface,i:usize| {
        let rx=Box::leak(vec![0;RX].into_boxed_slice());let tx=Box::leak(vec![0;TX].into_boxed_slice());
        let mut socket=tcp::Socket::new(tcp::SocketBuffer::new(&mut rx[..]),tcp::SocketBuffer::new(&mut tx[..]));
        socket.connect(iface.context(),(Ipv4Address::new(10,0,2,15),8000),10000+i as u16).unwrap();
        sockets.add(socket)
    };
    for i in 0..SLOTS {
        let h=connect(&mut sockets,&mut iface,i);handles.push(h);
        for _ in 0..100 {pump(&mut iface,&mut nic,&mut sockets,&mut now);if sockets.get::<tcp::Socket>(h).state()==tcp::State::Established {break;}}
        assert_eq!(sockets.get::<tcp::Socket>(h).state(),tcp::State::Established);
        for _ in 0..3 {pump(&mut iface,&mut nic,&mut sockets,&mut now);}
        let id=unsafe {mos_net_accept()};assert!(id>=0);accepted.push(id as u32);
    }
    let mut bytes=[0;16];
    let mut read=|index:u32| {assert_eq!(unsafe {mos_net_read(index,bytes.as_mut_ptr(),bytes.len())},5);assert_eq!(&bytes[..5],b"hello");};
    for &h in &handles {sockets.get_mut::<tcp::Socket>(h).send_slice(b"hello").unwrap();}
    for _ in 0..5 {pump(&mut iface,&mut nic,&mut sockets,&mut now);}
    for &a in &accepted {assert_eq!(unsafe {mos_net_reclaim_idle(a)},0,"unread Request bytes must never be evicted");}
    let late=connect(&mut sockets,&mut iface,SLOTS);handles.push(late);
    for _ in 0..20 {pump(&mut iface,&mut nic,&mut sockets,&mut now);}
    assert_eq!(sockets.get::<tcp::Socket>(late).state(),tcp::State::SynSent,"full service defers the SYN, never a closed-port RST");
    assert_eq!(unsafe {mos_net_accept()},AGAIN);
    read(accepted[0]);
    assert_eq!(unsafe {mos_net_write(accepted[0],b"later".as_ptr(),5)},5);
    assert_eq!(unsafe {mos_net_reclaim_idle(accepted[0])},0,"unacknowledged response bytes must never be evicted");
    // The client acknowledges after its delayed-ACK interval.
    for _ in 0..30 {pump(&mut iface,&mut nic,&mut sockets,&mut now);}
    assert_eq!(unsafe {mos_net_reclaim_idle(accepted[0])},1,"a drained keep-alive yields while no slot is empty");
    read(accepted[1]);
    assert_eq!(unsafe {mos_net_reclaim_idle(accepted[1])},0,"one eviction pending at a time");
    for _ in 0..5 {pump(&mut iface,&mut nic,&mut sockets,&mut now);}
    now+=2_000_000_000;
    for _ in 0..100 {pump(&mut iface,&mut nic,&mut sockets,&mut now);if sockets.get::<tcp::Socket>(late).state()==tcp::State::Established {break;}}
    assert_eq!(sockets.get::<tcp::Socket>(late).state(),tcp::State::Established,"retransmitted SYN must use released storage");
    for _ in 0..3 {pump(&mut iface,&mut nic,&mut sockets,&mut now);}
    assert_eq!(unsafe {mos_net_accept()},accepted[0] as i32);
    // Full again: drained keep-alives yield until the listener and one empty
    // slot are ready, then every other keep-alive stays.
    assert_eq!(unsafe {mos_net_reclaim_idle(accepted[1])},1);
    for _ in 0..5 {pump(&mut iface,&mut nic,&mut sockets,&mut now);}
    read(accepted[2]);
    assert_eq!(unsafe {mos_net_reclaim_idle(accepted[2])},1);
    for _ in 0..5 {pump(&mut iface,&mut nic,&mut sockets,&mut now);}
    read(accepted[3]);
    assert_eq!(unsafe {mos_net_reclaim_idle(accepted[3])},0,"a listener and an empty slot are ready");
    let next=connect(&mut sockets,&mut iface,SLOTS+1);handles.push(next);
    for _ in 0..10 {pump(&mut iface,&mut nic,&mut sockets,&mut now);if sockets.get::<tcp::Socket>(next).state()==tcp::State::Established {break;}}
    assert_eq!(sockets.get::<tcp::Socket>(next).state(),tcp::State::Established,"the next passive open is accepted at once");
    for _ in 0..3 {pump(&mut iface,&mut nic,&mut sockets,&mut now);}
    assert!(unsafe {mos_net_accept()}>=0);
    assert_eq!(sockets.get::<tcp::Socket>(handles[4]).state(),tcp::State::Established);
    assert_eq!(sockets.get::<tcp::Socket>(handles[3]).state(),tcp::State::Established);
}
