// SPDX-License-Identifier: MIT
extern crate std;
use super::*;
use core::ptr;
#[derive(Default)]
struct Port {
    size: u32,
    get: u32,
    put: u32,
    drained: bool,
    published: usize,
    lo: u32,
    hi: u32,
    fail_ack: bool,
}
impl Registers for Port {
    fn read32(&mut self, at: u64) -> Result<u32> {
        match at {
            SIZE => Ok(self.size),
            GET => Ok(self.get),
            PUT => Ok(self.put),
            _ => Err(Error::Invalid),
        }
    }
    fn write32(&mut self, at: u64, value: u32) -> Result<()> {
        match at {
            SIZE => self.size = value,
            HI => self.hi = value,
            LO => self.lo = value,
            GET => {
                if self.fail_ack {
                    return Err(Error::Uncertain);
                }
                self.get = value & INDEX;
            }
            _ => return Err(Error::Invalid),
        }
        Ok(())
    }
    fn fault_dma_stopped(&mut self) -> Result<bool> {
        Ok(self.drained)
    }
    fn publish_dma(&mut self) -> Result<()> {
        self.published += 1;
        Ok(())
    }
}
#[test]
fn physical_ring_bind_and_actual_get_ack_precede_fault_publication() {
    unsafe {
        let mut storage = [[0x1234u32; 8]; 2];
        let at = storage.as_mut_ptr();
        let mut buffer = FaultBuffer::bind(&mut storage, 0x123450000)
            .map_err(|e| e.0)
            .unwrap();
        let mut io = Port {
            size: ENABLE | 2,
            put: 1,
            ..Port::default()
        };
        assert_eq!(buffer.progress(&mut io), Ok(Progress::Pending));
        assert_eq!(io.size, 2);
        assert_eq!(buffer.progress(&mut io), Ok(Progress::Pending));
        assert_eq!(io.published, 0);
        assert_eq!(ptr::read_volatile(ptr::addr_of!((*at)[0])), 0x1234); // not reset while DMA may run
        io.drained = true;
        buffer.progress(&mut io).unwrap();
        assert_eq!(buffer.progress(&mut io), Ok(Progress::Live));
        assert_eq!((io.lo, io.hi, io.get, io.published), (0x23450005, 1, 1, 1));
        assert_eq!(buffer.poll(&mut io), Ok(None));
        ptr::write_volatile(
            at.add(1),
            [
                0xdeadb200, 0x12, 0xcdef0003, 0x23, 0x456, 0x789, 0x100, 0xc0000082,
            ],
        );
        let fault = buffer.poll(&mut io).unwrap().unwrap();
        assert_eq!(fault.address, 0x23cdef0000);
        assert_eq!(io.get, 0);
        assert_eq!(fault.instance_aperture, 2);
        assert!(buffer.release().is_err());
    }
}
