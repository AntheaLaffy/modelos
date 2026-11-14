# L2: incomplete RM replacement

The recorder/classifiers and native builder tested GSP/MMIO replay and measured
RM reductions. The implemented path still depends on RM; independent RM-free
bootstrap and general recovery were never qualified. This is retained research,
not a second supported runner. See the [owner report](../../docs/gpu-serve/l2.md)
and [archived records](../../results/archive/experiments/gpu-l2/results/README.md).
Its scripts use `experiments/gpu-l2` directly; the old `serve/gpu-l2` symlink
is gone.
