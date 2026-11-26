// SPDX-License-Identifier: MIT OR Apache-2.0
//! Exercise the real TCP adapter against an upstream client over a frame link.
extern crate std;
use super::*;
use std::{collections::VecDeque, sync::Mutex, vec, vec::Vec};
static SERVER_RX: Mutex<VecDeque<Vec<u8>>> = Mutex::new(VecDeque::new());
static CLIENT_RX: Mutex<VecDeque<Vec<u8>>> = Mutex::new(VecDeque::new());
static mut SERVER_TX: [u8; FRAME] = [0; FRAME];
#[no_mangle]
extern "C" fn mos_nic_poll() {}
#[no_mangle]
unsafe extern "C" fn mos_nic_receive(out: *mut u8, capacity: usize) -> i32 {
    let Some(frame) = SERVER_RX.lock().unwrap().pop_front() else {
        return 0;
    };
    assert!(frame.len() <= capacity);
    core::ptr::copy_nonoverlapping(frame.as_ptr(), out, frame.len());
    frame.len() as i32
}
#[no_mangle]
extern "C" fn mos_nic_tx_ready() -> i32 {
    1
}
#[no_mangle]
extern "C" fn mos_nic_tx_acquire(bytes: usize) -> *mut u8 {
    assert!(bytes <= FRAME);
    addr_of_mut!(SERVER_TX).cast::<u8>()
}
#[no_mangle]
unsafe extern "C" fn mos_nic_tx_commit(bytes: usize) -> i32 {
    CLIENT_RX
        .lock()
        .unwrap()
        .push_back(core::slice::from_raw_parts(addr_of!(SERVER_TX).cast::<u8>(), bytes).to_vec());
    0
}
#[no_mangle]
extern "C" fn mos_nic_flush() {}
struct ClientNic;
struct ClientRx(Vec<u8>);
struct ClientTx;
impl RxToken for ClientRx {
    fn consume<R, F: FnOnce(&[u8]) -> R>(self, f: F) -> R {
        f(&self.0)
    }
}
impl TxToken for ClientTx {
    fn consume<R, F: FnOnce(&mut [u8]) -> R>(self, len: usize, f: F) -> R {
        let mut frame = vec![0; len];
        let result = f(&mut frame);
        SERVER_RX.lock().unwrap().push_back(frame);
        result
    }
}
impl Device for ClientNic {
    type RxToken<'a> = ClientRx;
    type TxToken<'a> = ClientTx;
    fn receive(&mut self, _: Instant) -> Option<(ClientRx, ClientTx)> {
        CLIENT_RX
            .lock()
            .unwrap()
            .pop_front()
            .map(|frame| (ClientRx(frame), ClientTx))
    }
    fn transmit(&mut self, _: Instant) -> Option<ClientTx> {
        Some(ClientTx)
    }
    fn capabilities(&self) -> DeviceCapabilities {
        let mut caps = DeviceCapabilities::default();
        caps.medium = Medium::Ethernet;
        caps.max_transmission_unit = 1514;
        caps
    }
}
fn pump(iface: &mut Interface, nic: &mut ClientNic, sockets: &mut SocketSet<'_>, now: &mut u64) {
    *now += 1_000_000;
    iface.poll(instant(*now), nic, sockets);
    assert_eq!(unsafe { poll(*now) }, 0);
}
// The owner chooses the count at run time; any count behaves the same.
const SLOTS: usize = 5;
#[test]
fn full_listener_defers_syn_without_resetting_existing_connections() {
    let mut now = 0;
    let config = NetConfig {
        mac: [2, 0, 0, 0, 0, 15],
        ipv4: [10, 0, 2, 15],
        gateway: [0; 4],
        prefix_len: 24,
        port: 8000,
        slots: SLOTS as u32,
        random_seed: 1,
    };
    assert_eq!(unsafe { init(&config, now) }, 0);
    let mut nic = ClientNic;
    let mut iface = Interface::new(
        Config::new(EthernetAddress([2, 0, 0, 0, 0, 2]).into()),
        &mut nic,
        instant(now),
    );
    iface.update_ip_addrs(|ips| {
        ips.push(IpCidr::new(Ipv4Address::new(10, 0, 2, 2).into(), 24))
            .unwrap()
    });
    let mut sockets = SocketSet::new(Vec::new());
    let mut handles = Vec::new();
    let mut accepted = Vec::new();
    let connect = |sockets: &mut SocketSet<'_>, iface: &mut Interface, i: usize| {
        let rx = vec![0; RX];
        let tx = vec![0; TX];
        let mut socket = tcp::Socket::new(tcp::SocketBuffer::new(rx), tcp::SocketBuffer::new(tx));
        socket
            .connect(
                iface.context(),
                (Ipv4Address::new(10, 0, 2, 15), 8000),
                10000 + i as u16,
            )
            .unwrap();
        sockets.add(socket)
    };
    for i in 0..SLOTS {
        let h = connect(&mut sockets, &mut iface, i);
        handles.push(h);
        for _ in 0..100 {
            pump(&mut iface, &mut nic, &mut sockets, &mut now);
            if sockets.get::<tcp::Socket>(h).state() == tcp::State::Established {
                break;
            }
        }
        assert_eq!(
            sockets.get::<tcp::Socket>(h).state(),
            tcp::State::Established
        );
        for _ in 0..3 {
            pump(&mut iface, &mut nic, &mut sockets, &mut now);
        }
        let id = unsafe { accept() };
        assert!(id >= 0);
        accepted.push(id as u32);
    }
    let mut bytes = [0; 16];
    let mut read = |index: u32| {
        assert_eq!(unsafe { read(index, bytes.as_mut_ptr(), bytes.len()) }, 5);
        assert_eq!(&bytes[..5], b"hello");
    };
    for &h in &handles {
        sockets
            .get_mut::<tcp::Socket>(h)
            .send_slice(b"hello")
            .unwrap();
    }
    for _ in 0..5 {
        pump(&mut iface, &mut nic, &mut sockets, &mut now);
    }
    for &a in &accepted {
        assert_eq!(
            unsafe { reclaim_idle(a) },
            0,
            "unread Request bytes must never be evicted"
        );
    }
    let late = connect(&mut sockets, &mut iface, SLOTS);
    handles.push(late);
    for _ in 0..20 {
        pump(&mut iface, &mut nic, &mut sockets, &mut now);
    }
    assert_eq!(
        sockets.get::<tcp::Socket>(late).state(),
        tcp::State::SynSent,
        "full service defers the SYN, never a closed-port RST"
    );
    assert_eq!(unsafe { accept() }, AGAIN);
    read(accepted[0]);
    assert_eq!(unsafe { write(accepted[0], b"later".as_ptr(), 5) }, 5);
    assert_eq!(
        unsafe { reclaim_idle(accepted[0]) },
        0,
        "unacknowledged response bytes must never be evicted"
    );
    // The client acknowledges after its delayed-ACK interval.
    for _ in 0..30 {
        pump(&mut iface, &mut nic, &mut sockets, &mut now);
    }
    assert_eq!(
        unsafe { reclaim_idle(accepted[0]) },
        1,
        "a drained keep-alive yields while no slot is empty"
    );
    read(accepted[1]);
    assert_eq!(
        unsafe { reclaim_idle(accepted[1]) },
        0,
        "one eviction pending at a time"
    );
    for _ in 0..5 {
        pump(&mut iface, &mut nic, &mut sockets, &mut now);
    }
    now += 2_000_000_000;
    for _ in 0..100 {
        pump(&mut iface, &mut nic, &mut sockets, &mut now);
        if sockets.get::<tcp::Socket>(late).state() == tcp::State::Established {
            break;
        }
    }
    assert_eq!(
        sockets.get::<tcp::Socket>(late).state(),
        tcp::State::Established,
        "retransmitted SYN must use released storage"
    );
    for _ in 0..3 {
        pump(&mut iface, &mut nic, &mut sockets, &mut now);
    }
    assert_eq!(unsafe { accept() }, accepted[0] as i32);
    // Full again: drained keep-alives yield until the listener and one empty
    // slot are ready, then every other keep-alive stays.
    assert_eq!(unsafe { reclaim_idle(accepted[1]) }, 1);
    for _ in 0..5 {
        pump(&mut iface, &mut nic, &mut sockets, &mut now);
    }
    read(accepted[2]);
    assert_eq!(unsafe { reclaim_idle(accepted[2]) }, 1);
    for _ in 0..5 {
        pump(&mut iface, &mut nic, &mut sockets, &mut now);
    }
    read(accepted[3]);
    assert_eq!(
        unsafe { reclaim_idle(accepted[3]) },
        0,
        "a listener and an empty slot are ready"
    );
    let next = connect(&mut sockets, &mut iface, SLOTS + 1);
    handles.push(next);
    for _ in 0..10 {
        pump(&mut iface, &mut nic, &mut sockets, &mut now);
        if sockets.get::<tcp::Socket>(next).state() == tcp::State::Established {
            break;
        }
    }
    assert_eq!(
        sockets.get::<tcp::Socket>(next).state(),
        tcp::State::Established,
        "the next passive open is accepted at once"
    );
    for _ in 0..3 {
        pump(&mut iface, &mut nic, &mut sockets, &mut now);
    }
    assert!(unsafe { accept() } >= 0);
    assert_eq!(
        sockets.get::<tcp::Socket>(handles[4]).state(),
        tcp::State::Established
    );
    assert_eq!(
        sockets.get::<tcp::Socket>(handles[3]).state(),
        tcp::State::Established
    );
    // Socket 4 still has its original unread hello. Queue a response before
    // growing, then use both original endpoints afterwards.
    assert_eq!(unsafe { write(accepted[4], b"queued".as_ptr(), 6) }, 6);
    assert_eq!(unsafe { grow(17) }, 0);
    assert_eq!(unsafe { capacity() }, 17);
    read(accepted[4]);
    for _ in 0..5 {
        pump(&mut iface, &mut nic, &mut sockets, &mut now);
    }
    let mut received = [0u8; 16];
    assert_eq!(
        sockets
            .get_mut::<tcp::Socket>(handles[4])
            .recv_slice(&mut received),
        Ok(6)
    );
    assert_eq!(&received[..6], b"queued");
    sockets
        .get_mut::<tcp::Socket>(handles[4])
        .send_slice(b"hello")
        .unwrap();
    for _ in 0..5 {
        pump(&mut iface, &mut nic, &mut sockets, &mut now);
    }
    read(accepted[4]);
    assert_eq!(unsafe { grow(7) }, 0);
    assert_eq!(
        unsafe { capacity() },
        17,
        "growth never shrinks a live table"
    );
    for i in SLOTS + 2..SLOTS + 14 {
        let h = connect(&mut sockets, &mut iface, i);
        for _ in 0..20 {
            pump(&mut iface, &mut nic, &mut sockets, &mut now);
            if sockets.get::<tcp::Socket>(h).state() == tcp::State::Established {
                break;
            }
        }
        assert_eq!(
            sockets.get::<tcp::Socket>(h).state(),
            tcp::State::Established
        );
        for _ in 0..3 {
            pump(&mut iface, &mut nic, &mut sockets, &mut now);
        }
        assert!(
            unsafe { accept() } >= 0,
            "expanded storage accepts new sockets beyond the old count"
        );
    }
    assert_eq!(
        sockets.get::<tcp::Socket>(handles[4]).state(),
        tcp::State::Established
    );

    // Release the original fixture's live connections, then send many more
    // short HTTP sessions through the real server/transport/stack path. A
    // write EOF marks the HTTP connection but does not release TCP ownership
    // until the serving owner returns that exact idle slot.
    for i in 0..unsafe { capacity() } {
        unsafe { abort(i as u32) };
    }
    for _ in 0..50 {
        pump(&mut iface, &mut nic, &mut sockets, &mut now);
    }
    let mut connections = vec![crate::server::stage::Connection::EMPTY; 17];
    let mut input = vec![Vec::new(); 17];
    let mut output = [0u8; 1024];
    for sequence in 0..17 + 96 {
        if sequence == 17 {
            // The former production caller stopped after marking EOF.
            // Every HTTP response completed, yet all sockets remain owned
            // CloseWait entries and another connect cannot get a listener.
            let s = unsafe { stack() };
            assert!(s.listener.is_none());
            assert_eq!(
                s.handles
                    .iter()
                    .enumerate()
                    .filter(|(i, h)| s.phase[*i] == 1
                        && h.is_some_and(
                            |h| s.sockets.get::<tcp::Socket>(h).state() == tcp::State::CloseWait
                        ))
                    .count(),
                17
            );
            let late = connect(&mut sockets, &mut iface, 500);
            for _ in 0..20 {
                pump(&mut iface, &mut nic, &mut sockets, &mut now);
            }
            assert_eq!(
                sockets.get::<tcp::Socket>(late).state(),
                tcp::State::SynSent
            );
            sockets.get_mut::<tcp::Socket>(late).abort();
            for i in 0..17 {
                assert_eq!(unsafe { abort(i) }, 0);
            }
            for _ in 0..50 {
                pump(&mut iface, &mut nic, &mut sockets, &mut now);
            }
            connections.fill(crate::server::stage::Connection::EMPTY);
        }
        let h = connect(&mut sockets, &mut iface, 100 + sequence);
        for _ in 0..20 {
            pump(&mut iface, &mut nic, &mut sockets, &mut now);
        }
        assert_eq!(
            sockets.get::<tcp::Socket>(h).state(),
            tcp::State::Established
        );
        let mut net = crate::net::Net {
            now,
            _marker: core::marker::PhantomData,
        };
        assert_eq!(
            crate::server::serve::accept(&mut net, &mut connections, now, sequence as u64 + 1),
            Ok(1)
        );
        sockets
            .get_mut::<tcp::Socket>(h)
            .send_slice(b"GET /server_info HTTP/1.1\r\n\r\n")
            .unwrap();
        for _ in 0..10 {
            pump(&mut iface, &mut nic, &mut sockets, &mut now);
        }
        net.now = now;
        crate::server::serve::read(&mut net, &mut connections, &mut input, now).unwrap();
        assert!(
            crate::server::serve::control_reply(
                &mut net,
                &mut connections,
                &mut input,
                &mut output
            )
            .unwrap()
                > 0
        );
        for _ in 0..30 {
            pump(&mut iface, &mut nic, &mut sockets, &mut now);
        }
        let mut bytes = [0u8; 1024];
        assert!(
            sockets
                .get_mut::<tcp::Socket>(h)
                .recv_slice(&mut bytes)
                .unwrap()
                > 0
        );
        sockets.get_mut::<tcp::Socket>(h).close();
        for _ in 0..10 {
            pump(&mut iface, &mut nic, &mut sockets, &mut now);
        }
        net.now = now;
        crate::server::serve::read(&mut net, &mut connections, &mut input, now).unwrap();
        if sequence < 17 {
            assert_eq!(
                connections.iter().filter(|c| c.used && c.read_eof).count(),
                sequence + 1
            );
            continue;
        }
        assert_eq!(
            crate::server::serve::retire_connections(
                &mut connections,
                |i, reset| {
                    assert!(!reset);
                    assert_eq!(unsafe { close(i) }, 0);
                    Ok(())
                },
                |_| panic!("EOF must close before idle pressure policy")
            ),
            1
        );
        for _ in 0..30 {
            pump(&mut iface, &mut nic, &mut sockets, &mut now);
        }
        assert!(connections.iter().all(|c| !c.used));
    }
}
