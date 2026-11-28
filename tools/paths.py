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


def receipt_path(value):
    """Resolve a public receipt alias through the operator's private mapping."""
    path = Path(value)
    if path.exists():
        return path
    mapping = Path("/workspaces/.agent-state/operator/identifier-map.tsv")
    if mapping.is_file():
        for row in mapping.read_text().splitlines():
            original, public = row.split("\t", 1)
            candidate = Path(original) if public == str(path) else path.with_name(original) if public == path.name and "/" not in original else None
            if candidate is not None and candidate.exists():
                return candidate
    return path
