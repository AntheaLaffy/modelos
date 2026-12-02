// SPDX-License-Identifier: MIT
//! Norm roles selected while publishing the Image recipe.
#[derive(Clone, Copy)]
pub enum Kind {
    Rms,
    Residual,
}
