// SPDX-License-Identifier: MIT
//! Wall-time boundaries of the existing serialized activation owner.
//! No clock, allocator, device work or readiness policy is owned here.

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Stage {
    Prepare,
    Upload,
    Code,
    State,
    Acceptance,
    Bind,
    Ready,
}
impl Stage {
    pub(crate) fn name(self) -> &'static core::ffi::CStr {
        match self {
            Self::Prepare => c"prepare",
            Self::Upload => c"upload",
            Self::Code => c"code",
            Self::State => c"state",
            Self::Acceptance => c"acceptance",
            Self::Bind => c"bind",
            Self::Ready => c"ready",
        }
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Interval {
    pub stage: Stage,
    pub start: u64,
    pub end: u64,
    pub elapsed: u64,
    pub total: u64,
    pub ready: bool,
}
#[derive(Default)]
pub(crate) struct Timing {
    stage: Option<Stage>,
    begin: u64,
    since: u64,
}
impl Timing {
    pub(crate) fn begin(&mut self, now: u64) {
        self.stage = Some(Stage::Prepare);
        self.begin = now;
        self.since = now;
    }
    /// The owner re-polls earlier completed stages while a later stage waits.
    /// Only a forward boundary can change the current stage's wall clock.
    pub(crate) fn enter(&mut self, next: Stage, now: u64) -> Option<Interval> {
        let stage = self.stage?;
        if next <= stage {
            return None;
        }
        let row = Interval {
            stage,
            start: self.since,
            end: now,
            elapsed: now.saturating_sub(self.since),
            total: now.saturating_sub(self.begin),
            ready: next == Stage::Ready,
        };
        self.stage = if row.ready { None } else { Some(next) };
        self.since = now;
        Some(row)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn owner_repolls_do_not_erase_pending_stage_time_and_ready_closes_once() {
        let mut t = Timing::default();
        t.begin(100);
        let mut rows = alloc::vec::Vec::new();
        rows.push(t.enter(Stage::Upload, 110).unwrap());
        rows.push(t.enter(Stage::Code, 130).unwrap());
        assert_eq!(t.enter(Stage::Prepare, 140), None);
        assert_eq!(t.enter(Stage::Upload, 150), None);
        assert_eq!(t.enter(Stage::Code, 170), None);
        rows.push(t.enter(Stage::State, 180).unwrap());
        rows.push(t.enter(Stage::Acceptance, 190).unwrap());
        rows.push(t.enter(Stage::Bind, 200).unwrap());
        rows.push(t.enter(Stage::Ready, 220).unwrap());
        assert_eq!(rows[2].stage, Stage::Code);
        assert_eq!(
            (rows[2].start, rows[2].end, rows[2].elapsed),
            (130, 180, 50)
        );
        assert_eq!(rows.iter().map(|r| r.elapsed).sum::<u64>(), 120);
        assert_eq!(rows.last().unwrap().total, 120);
        assert_eq!(rows.iter().filter(|r| r.ready).count(), 1);
        assert_eq!(t.enter(Stage::Ready, 250), None);
        t.begin(300);
        assert_eq!(t.enter(Stage::Upload, 305).unwrap().elapsed, 5);
    }
    #[test]
    fn graph_skips_upload_without_inventing_an_interval_and_failure_is_not_ready() {
        let mut t = Timing::default();
        assert_eq!(t.enter(Stage::Code, 1), None);
        t.begin(10);
        let prepare = t.enter(Stage::Code, 20).unwrap();
        assert_eq!(prepare.stage, Stage::Prepare);
        assert!(!prepare.ready);
        assert_eq!(t.enter(Stage::Upload, 30), None);
        let code = t.enter(Stage::State, 50).unwrap();
        assert_eq!(code.elapsed, 30);
        assert!(!code.ready);
        // A failure retains this owner and never enters Ready. A later poll
        // cannot turn an old, already-completed Code poll into a completion.
        assert_eq!(t.enter(Stage::Code, 1000), None);
    }
}
