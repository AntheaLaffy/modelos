#!/usr/bin/env bash
# Installs only inside the isolated Ubuntu root. Never installs a host driver.
set -euo pipefail
phase=${1:?phase}
repo=/workspaces/repository
mkdir -p /workspaces/serve /workspaces/logs/gpu-serve
exec > >(tee -a /workspaces/bootstrap.log) 2>&1
trap 'printf "BOOTSTRAP_FAILED line=%s command=%s\n" "$LINENO" "$BASH_COMMAND" >&2' ERR
printf 'BOOTSTRAP_STAGE=%s\n' "$phase"
if [ "$phase" = serve ]; then
    exec python3 "$repo/bootstrap/serve_native.py"
fi
if [ ! -e /workspaces/serve/cpu-ready.json ]; then
    snapshot=$(sed -n 's/.*"apt_snapshot": "\([^"]*\)".*/\1/p' "$repo/bootstrap/pins.json")
    rm -f /etc/apt/sources.list.d/*.sources
    printf 'deb [check-valid-until=no] %s noble main universe restricted multiverse\ndeb [check-valid-until=no] %s noble-updates main universe restricted multiverse\ndeb [check-valid-until=no] %s noble-security main universe restricted multiverse\n' "$snapshot" "$snapshot" "$snapshot" > /etc/apt/sources.list
    # The minimal base has apt but no Python; bootstrap it from the same snapshot.
    apt-get -o Acquire::Check-Valid-Until=false update
    apt-get install -y --no-install-recommends python3 ca-certificates
    readarray -t packages < <(python3 -c 'import json;print("\n".join(json.load(open("/workspaces/repository/bootstrap/pins.json"))["cpu_packages"]))')
    apt-get install -y --no-install-recommends "${packages[@]}"
    python3 -m venv /opt/modelos-tools
    /opt/modelos-tools/bin/pip install uv==0.13.6
    rustup_url=$(python3 -c 'import json;print(json.load(open("/workspaces/repository/bootstrap/pins.json"))["rustup"]["url"])')
    rustup_sha=$(python3 -c 'import json;print(json.load(open("/workspaces/repository/bootstrap/pins.json"))["rustup"]["sha256"])')
    curl --fail --location --retry 2 "$rustup_url" -o /opt/rustup-init
    printf '%s  /opt/rustup-init\n' "$rustup_sha" | sha256sum -c -
    chmod +x /opt/rustup-init
    CARGO_HOME=/opt/modelos-cargo RUSTUP_HOME=/opt/modelos-rustup /opt/rustup-init -y --no-modify-path --profile minimal --default-toolchain 1.98.1 --component rust-src --target x86_64-unknown-none --target wasm32-unknown-unknown
fi
export CARGO_HOME=/opt/modelos-cargo RUSTUP_HOME=/opt/modelos-rustup
export PATH=/opt/modelos-cargo/bin:/opt/modelos-tools/bin:$PATH
export CARGO_TARGET_DIR=/workspaces/serve/cpu-target
cd "$repo"
cargo build --manifest-path serve/core/Cargo.toml
cargo test --manifest-path serve/core/Cargo.toml
dpkg-query -W > /workspaces/serve/ubuntu-packages.lock
python3 - "$phase" <<'PY'
import json,subprocess,sys
from pathlib import Path
r={'pass':True,'gpu':False,'environment':'pinned Ubuntu rootfs; no host build environment/caches','phase':sys.argv[1],'gpu_device_nodes_present':bool(list(Path('/dev').glob('nvidia*'))),'kvm_device_present':Path('/dev/kvm').exists(),'rust':subprocess.check_output(['rustc','--version'],text=True).strip(),'source':json.loads(Path('BOOTSTRAP-SOURCE.json').read_text())}
Path('/workspaces/serve/cpu-ready.json').write_text(json.dumps(r,indent=2)+'\n')
PY
if [ "$phase" = cpu ]; then
    echo 'BOOTSTRAP_CPU_PASS (no LLM or HTTP inference claimed)'
    exit 0
fi
exec python3 bootstrap/prepare_gpu.py "$phase"
