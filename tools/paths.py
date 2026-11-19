"""Host roots from the one configuration retained with every queued worker."""
from contextlib import contextmanager, ExitStack
import fcntl
from pathlib import Path
import tomllib

CONFIG = Path(__file__).resolve().parents[1] / "paths.toml"
with CONFIG.open("rb") as stream:
    _specification = tomllib.load(stream)["paths"]


class _Paths(dict):
    def __missing__(self, name):
        value = Path(_specification[name].format_map(self))
        self[name] = value
        return value


paths = _Paths()


@contextmanager
def build_locks(build, exclusive=False):
    """Hold the one build's two leases: `<build>.lock` and `<build>/.build.lock`.

    Both exist because two writers chose them at different times, and either
    alone would let a rebuild land under a reader. A builder takes both
    exclusively; a reader (a job, a diagnostic, a translation-unit check)
    takes both shared, so any number read at once and only a rebuild waits.
    """
    with ExitStack() as held:
        for path in [build.with_name(build.name + ".lock"), build / ".build.lock"]:
            stream = held.enter_context(path.open("a"))
            fcntl.flock(stream, fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH)
        # The stack itself, so a caller with more to hold can add it here and
        # release everything in one order.
        yield held


@contextmanager
def build_submission(build):
    """Serialize build-to-submission handoffs across the one shared output.

    A builder and a reader still acquire their own artifact leases. This
    outer lock spans the gap between those child processes, without holding
    an exclusive artifact lease that would deadlock the child builder.
    """
    build = Path(build).resolve()
    with build.with_name(build.name + ".submit.lock").open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        yield
