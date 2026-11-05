# Canonical kernel and driver source

The current implementations live in the public forks, not an applied local
patch stack. Exact tested commits are in [`../sources.env`](../sources.env).

- [Linux modelos/v6.18.57](https://github.com/yunwei37/linux/tree/modelos/v6.18.57), based on v6.18.57.
- [NVIDIA modelos/615.78.08](https://github.com/yunwei37/open-gpu-kernel-modules/tree/modelos/615.78.08), based on 615.78.08.

The numbered trim patches and driver/submission copy were removed after their
contents were committed to the forks. Their old revisions remain in ModelOS
history. The build scripts check the pinned fork commits; they do not apply
patches or copy submission code over the driver. `serve-*` patches belong to
the separate serve lane and are unaffected.

The fork also carries an application-independent deletion series at
`tools/modelos/trim-series` and `tools/modelos/export-trim-series.sh`.
Run the exporter into an empty directory: twenty-seven core commits, or twenty-eight with
`--with-kho`, on v6.18.57. Generated mail patches are build/rebase artifacts;
keep them outside this repository. The immutable commit manifest remains
canonical. See [the serving rebase recipe](../../docs/kernel-trim/serving-rebase.md)
for the historical three-patch prefix and the application merge points.

The PCI/platform/bus attribute cut and the separately qualified current fork pin
are documented in `docs/kernel-trim/bus-attributes.md`; source remains only in
the public fork/export manifest.
