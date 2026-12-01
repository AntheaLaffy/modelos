//! The host tests' boot pool.

use super::*;
extern crate std;

/// One pool, one process: a test that allocates while another is mid-way
/// sees the other's objects, or its free bytes, so only one runs at a time.
/// Every test module that touches the pool takes this lock, not one of its
/// own — a second lock would serialize nothing.
pub static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// A host test's own boot pool: the canonical table is swapped for an empty
/// one under `SERIAL` for the fixture's life, and `bytes` of host memory, if
/// any, become its RAM (a host allocation's address is its physical address
/// here, `map_base` being 0); a pool of numerical ranges passes 0. Dropping
/// restores the table and the id counter, also after a failed assertion, so
/// no test's ranges stay in the table later tests allocate from and
/// dereference; only then does the host memory go.
pub(crate) struct HostPool {
    saved: Option<std::boxed::Box<ObjectMemory<OBJECTS, RANGES>>>,
    next_slot: u32,
    _backing: std::boxed::Box<[u64]>,
    _serial: std::sync::MutexGuard<'static, ()>,
}
impl HostPool {
    pub(crate) fn new(bytes: usize) -> Self {
        let serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let mut backing = std::vec![0u64; bytes.div_ceil(8)].into_boxed_slice();
        let range = Range {
            address: backing.as_mut_ptr() as u64,
            bytes: (backing.len() * 8) as u64,
        };
        // The tables swap through the heap, so no test thread holds a copy of
        // one on its stack. SAFETY: SERIAL is held, and drop swaps it back.
        let mut saved = std::boxed::Box::new(ObjectMemory::new(NAMESPACE));
        let pool = unsafe {
            core::mem::swap(&mut *core::ptr::addr_of_mut!(MEMORY), &mut *saved);
            Self {
                saved: Some(saved),
                next_slot: core::mem::replace(&mut *core::ptr::addr_of_mut!(NEXT_SLOT), 0),
                _backing: backing,
                _serial: serial,
            }
        };
        if range.bytes != 0 {
            unsafe { add_ram(range) }.unwrap();
        }
        pool
    }
}
impl Drop for HostPool {
    fn drop(&mut self) {
        unsafe {
            if let Some(mut saved) = self.saved.take() {
                core::mem::swap(&mut *core::ptr::addr_of_mut!(MEMORY), &mut *saved);
            }
            core::ptr::addr_of_mut!(NEXT_SLOT).write(self.next_slot);
        }
    }
}
