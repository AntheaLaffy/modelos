"""Explicit guest RAM sizing, separate from streamed model disk lengths."""

def q35_ram_top(memory_mib):
    """Physical end for the role guest's q35 two-GiB low-RAM split.

    Large guests put two GiB below the PCI hole and the remainder above4GiB.
    This is an address translation, not extra RAM or a working allowance.
    Smaller guests are irrelevant to the fixed role arenas; use their byte
    count as a conservative bound without assuming a large-guest split.
    """
    return (memory_mib << 20) + ((2 << 30) if memory_mib >= 4096 else 0)


def required_memory_mib(physical_end, requested=None):
    if type(physical_end) is not int or physical_end < 0:
        raise ValueError('boot physical_end must be a nonnegative integer byte address')
    floor=max(32768,((physical_end+(4<<30)+(1<<30)-1)//(1<<30))*1024)
    if requested is None:return floor
    if type(requested) is not int or requested<=0:
        raise ValueError('role_memory_mib must be a positive integer MiB count')
    top=q35_ram_top(requested)
    if physical_end>top:
        raise ValueError(f'role_memory_mib={requested} ({requested << 20} RAM bytes) cannot fit '
                         f'occupied boot physical_end={physical_end}; q35 RAM physical_end={top}')
    return requested
