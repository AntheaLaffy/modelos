# Retired ModelOS text bindings

These are historical Linux-task/socket bindings and their standalone linker,
not alternative ModelOS entry points. The one image uses serve/platform/text.c
and serve/core/http-owner.c through ./modelos build. They were not compiled by
the qualified isolated-text image (source d477c96, kernel cedeaea12f).

For the pinned /workspaces/hw/eval-image control, restore the exact original
source revision and prepared inputs named by its receipts. Do not link this
old single-context runtime against the current two-context text object. The
source has been moved intact, not discarded or qualified on the new system.
The allowed stock-Linux text adapter and HTTP component remain at their
original paths; this archive does not change a baseline setup or oracle.
