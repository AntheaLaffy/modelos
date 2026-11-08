"""Host roots from the one configuration retained with every queued worker."""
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
