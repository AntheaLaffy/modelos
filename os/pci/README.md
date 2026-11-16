# PCI resources and virtio transport

The PCI module reads configuration space and describes actual BAR resources.
`virtio` is the shared polled capability, split-ring, feature and notification
mechanism. Device adapters own negotiation and data formats; each supplies its
queue capacity and retains the original RAM Objects through every DMA user.

The public transport interface is `virtio::Device` and `virtio::Queue` with
`map_capabilities`, `bind_queue` and `notify`. Block and network capacities are
caller data, not a global transport limit. The block adapter uses this port;
the duplicate NIC mechanism is still pending removal by its owner.

Dependencies are PCI configuration access and the platform retained MMIO/RAM
resource adapters. Run `cargo test --lib pci::virtio` and
`cargo test --lib disk::virtio_blk` via `os/Cargo.toml`, using the canonical
Cargo target. These CPU ring checks do not execute a device or guest.

The shared virtio `Queue::bind` initializes its exact device-visible ring
extent before queue enable or DRIVER_OK. Object allocation does not promise
zero-filled RAM. Binding excludes prior live device users; initialization
never touches an adjacent queue in the same Object. The transport wire case
starts from nonzero RAM and verifies both fresh indices and the live neighbour.
