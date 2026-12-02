// SPDX-License-Identifier: MIT
//! Tests share the production wait algorithm and replace only CPU instructions.
extern crate std;
use super::mos_role_wait_word;
// The CPU instruction substitute belongs to the calling test thread. Workers
// also call this production wait algorithm, so a lock held only by these
// platform tests cannot keep their simulated writes out of worker fixtures.
pub(crate) mod arch {
    extern crate std;
    use core::cell::Cell;
    #[derive(Clone, Copy)]
    pub struct State {
        available: bool,
        mode: u32,
        target: u32,
        pub monitors: u32,
        pub sleeps: u32,
        pub pauses: u32,
        pub deadline: u64,
        pub watched: *const u32,
    }
    const EMPTY: State = State {
        available: true,
        mode: 0,
        target: 0,
        monitors: 0,
        sleeps: 0,
        pauses: 0,
        deadline: 0,
        watched: core::ptr::null(),
    };
    std::thread_local! { static STATE: Cell<State> = const { Cell::new(EMPTY) }; }
    pub fn snapshot() -> State {
        STATE.with(Cell::get)
    }
    fn update(run: impl FnOnce(&mut State)) {
        STATE.with(|cell| {
            let mut state = cell.get();
            run(&mut state);
            cell.set(state);
        });
    }
    pub fn supported() -> bool {
        snapshot().available
    }
    pub fn set_available(available: bool) {
        update(|state| state.available = available);
    }
    pub unsafe fn ticks() -> u64 {
        0xffff_ffff
    }
    pub unsafe fn monitor(word: *const u32) {
        update(|state| {
            state.monitors += 1;
            state.watched = word;
            if state.mode == 1 {
                core::ptr::write_volatile(word.cast_mut(), state.target);
            }
        });
    }
    pub unsafe fn sleep(deadline: u64) {
        update(|state| {
            state.sleeps += 1;
            state.deadline = deadline;
            if state.mode == 2 {
                core::ptr::write_volatile(state.watched.cast_mut(), state.target);
            }
        });
    }
    pub unsafe fn pause() {
        update(|state| state.pauses += 1);
    }
    pub fn reset(mode: u32, target: u32) {
        STATE.with(|cell| {
            cell.set(State {
                mode,
                target,
                ..EMPTY
            })
        });
    }
}
#[test]
fn exact_values_poison_and_bounded_spurious_wake() {
    unsafe {
        arch::reset(0, 7);
        let word = !7u32;
        assert_eq!(mos_role_wait_word(&word, 7, 4096), 0);
        assert_eq!(arch::snapshot().monitors, 1);
        assert_eq!(arch::snapshot().sleeps, 1);
        assert_eq!(arch::snapshot().deadline, 0x1_0000_0fff);
        arch::reset(0, 0);
        let word = !0u32;
        assert_eq!(mos_role_wait_word(&word, 0, 4096), 0);
        assert_eq!(arch::snapshot().sleeps, 1);
        assert_eq!(mos_role_wait_word(&0, 0, 4096), 1);
        assert_eq!(mos_role_wait_word(&7, 7, 4096), 1);
        assert_eq!(arch::snapshot().monitors, 1);
    }
}
#[test]
fn completion_between_load_and_monitor_cannot_be_lost() {
    unsafe {
        arch::reset(1, 9);
        let word = core::cell::UnsafeCell::new(!9u32);
        assert_eq!(mos_role_wait_word(word.get(), 9, 4096), 1);
        assert_eq!(arch::snapshot().monitors, 1);
        assert_eq!(arch::snapshot().sleeps, 0);
    }
}
#[test]
fn completion_during_sleep_is_exact_and_acquired() {
    unsafe {
        arch::reset(2, 8);
        let word = core::cell::UnsafeCell::new(!8u32);
        assert_eq!(mos_role_wait_word(word.get(), 8, 4096), 1);
        arch::reset(2, 3);
        let word = core::cell::UnsafeCell::new(!8u32);
        assert_eq!(mos_role_wait_word(word.get(), 8, 4096), 0);
    }
}
#[test]
fn absent_waitpkg_has_one_bounded_fallback() {
    unsafe {
        arch::reset(0, 0);
        arch::set_available(false);
        assert_eq!(mos_role_wait_word(&42, 9, 4096), 0);
        assert_eq!(arch::snapshot().pauses, 1);
        assert_eq!(arch::snapshot().monitors, 0);
        assert_eq!(arch::snapshot().sleeps, 0);
    }
}
#[test]
fn invalid_or_zero_budget_never_enters_a_wait() {
    unsafe {
        arch::reset(0, 0);
        assert_eq!(mos_role_wait_word(core::ptr::null(), 0, 4096), -22);
        let aligned = [0u32; 2];
        let unaligned = aligned.as_ptr().cast::<u8>().add(1).cast();
        assert_eq!(mos_role_wait_word(unaligned, 0, 4096), -22);
        assert_eq!(mos_role_wait_word(&42, 9, 0), 0);
        assert_eq!(arch::snapshot().monitors, 0);
        assert_eq!(arch::snapshot().sleeps, 0);
    }
}

#[test]
fn instruction_substitution_is_private_to_each_test_thread() {
    arch::reset(1, 9);
    std::thread::spawn(|| unsafe {
        let word = core::cell::UnsafeCell::new(0u32);
        assert_eq!(mos_role_wait_word(word.get(), 7, 4096), 0);
        assert_eq!(
            *word.get(),
            0,
            "another test's simulated producer must not publish this worker's word"
        );
    })
    .join()
    .unwrap();
    unsafe {
        let own = core::cell::UnsafeCell::new(0u32);
        assert_eq!(
            mos_role_wait_word(own.get(), 9, 4096),
            1,
            "the caller retains its own configured producer"
        );
    }
}
