#!/usr/bin/env bash
# Called only inside unshare's private mount/PID namespace.
set -euo pipefail
state=${1:?state}; phase=${2:?phase}
root=$state/rootfs
mount --make-rprivate /
mkdir -p "$root"/{proc,sys,dev,run,workspaces}
mount -t proc proc "$root/proc"
if [ "$phase" = cpu ]; then
    mount -t tmpfs -o mode=755 tmpfs "$root/dev"
    for entry in 'null 1 3' 'zero 1 5' 'random 1 8' 'urandom 1 9'; do
        read -r name major minor <<< "$entry"
        mknod -m 666 "$root/dev/$name" c "$major" "$minor"
    done
    mkdir -p "$root/dev/pts" "$root/dev/shm"
    ln -s /proc/self/fd "$root/dev/fd"
else
    mount --rbind /dev "$root/dev"
    mount --rbind /sys "$root/sys"
fi
mount -t tmpfs tmpfs "$root/run"
mount --bind "$state/workspace" "$root/workspaces"
if [ "$phase" != cpu ]; then
    lock_path=$(cat "$state/workspace/gpu-lock-source")
    touch "$root/workspaces/gpu.lock"
    mount --bind "$lock_path" "$root/workspaces/gpu.lock"
fi
exec chroot "$root" /usr/bin/env -i PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin DEBIAN_FRONTEND=noninteractive \
    bash /workspaces/repository/bootstrap/system.sh "$phase"
