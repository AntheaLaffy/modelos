// SPDX-License-Identifier: MIT
//! GPU mechanism errors, shared by the loader, channel and encoders.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Busy,
    Invalid,
    Bounds,
    Unsupported,
    Missing,
    Arguments,
}
pub type Result<T> = core::result::Result<T, Error>;
