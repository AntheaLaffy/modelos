# Source this to read host roots in shell: `root=$(mos_path build)`.
# The values live in paths.toml; nothing here repeats them.
_mos_paths_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)

mos_path() {
    python3 -c 'import sys; sys.path.insert(0, sys.argv[1]); from tools.paths import paths; print(paths[sys.argv[2]])' \
        "$_mos_paths_root" "$1"
}