// SPDX-License-Identifier: MIT
//! OS-owned architecture interfaces. Models implement these ports; engine
//! scheduling and Image resource owners depend only on this contract.
pub mod runtime;
/// Image-owned initialization and executable-supplied model factory.
pub mod activation;
