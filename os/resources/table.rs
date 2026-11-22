// SPDX-License-Identifier: MIT
//! Typed views of caller-owned charged Object storage. No allocation or policy.
use core::{
    marker::PhantomData,
    ops::{Deref, DerefMut},
    slice,
};
pub struct Table<T> {
    address: *mut T,
    length: usize,
    marker: PhantomData<T>,
}
impl<T> Table<T> {
    /// # Safety
    /// Initialized, aligned, exclusive elements, retained through all users.
    /// Each table is disjoint from the owner and every other live mutable view.
    pub unsafe fn from_raw_parts(address: *mut T, length: usize) -> Self {
        Self {
            address,
            length,
            marker: PhantomData,
        }
    }
}
impl<T> Deref for Table<T> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        unsafe { slice::from_raw_parts(self.address, self.length) }
    }
}
impl<T> DerefMut for Table<T> {
    fn deref_mut(&mut self) -> &mut [T] {
        unsafe { slice::from_raw_parts_mut(self.address, self.length) }
    }
}
