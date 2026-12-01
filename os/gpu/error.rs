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
impl From<crate::resources::Error> for Error {
    fn from(error: crate::resources::Error) -> Self {
        match error {
            crate::resources::Error::Busy => Self::Busy,
            crate::resources::Error::Missing => Self::Missing,
            _ => Self::Invalid,
        }
    }
}
