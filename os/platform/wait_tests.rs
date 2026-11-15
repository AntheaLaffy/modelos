// SPDX-License-Identifier: MIT
//! Tests share the production wait algorithm and replace only CPU instructions.
extern crate std;
use super::mos_role_wait_word;
use core::sync::atomic::{AtomicBool,AtomicU32,AtomicU64,Ordering::Relaxed};

/// The substituted CPU instructions keep their counters in statics, so two
/// tests in parallel reset each other's counts. Each test holds this for its
/// whole body; the algorithm under test is unchanged.
static TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
pub(super) fn serial(what: &str) -> std::sync::MutexGuard<'static, ()> {
    TEST_LOCK.lock().unwrap_or_else(|poisoned| {
        // A panicking test poisons the lock; the counters are reset by every
        // test anyway, so the guard is still usable.
        let _ = what;
        poisoned.into_inner()
    })
}
pub(super) mod arch {
    use super::*;
    pub static AVAILABLE: AtomicBool=AtomicBool::new(true);
    pub static MODE: AtomicU32=AtomicU32::new(0);
    pub static TARGET: AtomicU32=AtomicU32::new(0);
    pub static MONITORS: AtomicU32=AtomicU32::new(0);
    pub static SLEEPS: AtomicU32=AtomicU32::new(0);
    pub static PAUSES: AtomicU32=AtomicU32::new(0);
    pub static DEADLINE: AtomicU64=AtomicU64::new(0);
    static mut WATCHED: *const u32=core::ptr::null();
    pub fn supported()->bool{AVAILABLE.load(Relaxed)}
    pub unsafe fn ticks()->u64{0xffff_ffff}
    pub unsafe fn monitor(word:*const u32){
        MONITORS.fetch_add(1,Relaxed);WATCHED=word;
        if MODE.load(Relaxed)==1 {core::ptr::write_volatile(word.cast_mut(),TARGET.load(Relaxed));}
    }
    pub unsafe fn sleep(deadline:u64){
        SLEEPS.fetch_add(1,Relaxed);DEADLINE.store(deadline,Relaxed);
        if MODE.load(Relaxed)==2 {core::ptr::write_volatile(WATCHED.cast_mut(),TARGET.load(Relaxed));}
    }
    pub unsafe fn pause(){PAUSES.fetch_add(1,Relaxed);}
    pub fn reset(mode:u32,target:u32){
        AVAILABLE.store(true,Relaxed);MODE.store(mode,Relaxed);TARGET.store(target,Relaxed);
        MONITORS.store(0,Relaxed);SLEEPS.store(0,Relaxed);PAUSES.store(0,Relaxed);DEADLINE.store(0,Relaxed);
    }
}
#[test]
fn exact_values_poison_and_bounded_spurious_wake(){unsafe{
    let _serial=serial("exact_values_poison_and_bounded_spurious_wake");
    arch::reset(0,7);let word=!7u32;
    assert_eq!(mos_role_wait_word(&word,7,4096),0);
    assert_eq!(arch::MONITORS.load(Relaxed),1);
    assert_eq!(arch::SLEEPS.load(Relaxed),1);
    assert_eq!(arch::DEADLINE.load(Relaxed),0x1_0000_0fff);
    arch::reset(0,0);let word=!0u32;
    assert_eq!(mos_role_wait_word(&word,0,4096),0);
    assert_eq!(arch::SLEEPS.load(Relaxed),1);
    assert_eq!(mos_role_wait_word(&0,0,4096),1);
    assert_eq!(mos_role_wait_word(&7,7,4096),1);
    assert_eq!(arch::MONITORS.load(Relaxed),1);
}}
#[test]
fn completion_between_load_and_monitor_cannot_be_lost(){unsafe{
    let _serial=serial("completion_between_load_and_monitor_cannot_be_lost");
    arch::reset(1,9);let word=core::cell::UnsafeCell::new(!9u32);
    assert_eq!(mos_role_wait_word(word.get(),9,4096),1);
    assert_eq!(arch::MONITORS.load(Relaxed),1);
    assert_eq!(arch::SLEEPS.load(Relaxed),0);
}}
#[test]
fn completion_during_sleep_is_exact_and_acquired(){unsafe{
    let _serial=serial("completion_during_sleep_is_exact_and_acquired");
    arch::reset(2,8);let word=core::cell::UnsafeCell::new(!8u32);
    assert_eq!(mos_role_wait_word(word.get(),8,4096),1);
    arch::reset(2,3);let word=core::cell::UnsafeCell::new(!8u32);
    assert_eq!(mos_role_wait_word(word.get(),8,4096),0);
}}
#[test]
fn absent_waitpkg_has_one_bounded_fallback(){unsafe{
    let _serial=serial("absent_waitpkg_has_one_bounded_fallback");
    arch::reset(0,0);arch::AVAILABLE.store(false,Relaxed);
    assert_eq!(mos_role_wait_word(&42,9,4096),0);
    assert_eq!(arch::PAUSES.load(Relaxed),1);
    assert_eq!(arch::MONITORS.load(Relaxed),0);
    assert_eq!(arch::SLEEPS.load(Relaxed),0);
}}
#[test]
fn invalid_or_zero_budget_never_enters_a_wait(){unsafe{
    let _serial=serial("invalid_or_zero_budget_never_enters_a_wait");
    arch::reset(0,0);
    assert_eq!(mos_role_wait_word(core::ptr::null(),0,4096),-22);
    let aligned=[0u32;2];let unaligned=aligned.as_ptr().cast::<u8>().add(1).cast();
    assert_eq!(mos_role_wait_word(unaligned,0,4096),-22);
    assert_eq!(mos_role_wait_word(&42,9,0),0);
    assert_eq!(arch::MONITORS.load(Relaxed),0);
    assert_eq!(arch::SLEEPS.load(Relaxed),0);
}}