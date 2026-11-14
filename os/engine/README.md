# Execution engine

`execution.rs` owns one Step's descriptor upload, Program start, full graph
completion, policy placement and final retirement. Its ports borrow the
Instance's existing resources; it allocates no device state and performs no
model arithmetic. Queue-tail completion precedes the independent full graph
fence. An uncertain upload keeps its ticket and cannot be reposted.

The remaining C owner provides typed device/Instance ports while its other
Image, state and architecture functions move to their respective modules.
The old Step control switch is deleted. Model outputs remain borrowed through
pending final channel return; retiring the Instance is never repeated.

Adjacent unit checks: `rustc --edition=2021 --test execution.rs -o /tmp/execution-test`
then run the resulting test binary. These check protocol ownership, not GPU
arithmetic or model output agreement.
