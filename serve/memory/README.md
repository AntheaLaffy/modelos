# Placement policy bindings

The allocator, residency, Select, leases and batched Move implementations are
in [os/mem](../../os/mem/README.md). Their former C implementations are removed.
This directory retains the existing placement-policy C bindings until their
policy owner moves them; no new policy algorithm is added here.
