// SPDX-License-Identifier: MIT
//! Engine port to Memory's one tier service. Snapshot placement, retained
//! frames, migration and transfer ownership live in `memory::tier`.
pub(crate) use crate::memory::tier::Store;
