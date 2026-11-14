"""Explicit guest RAM sizing, separate from streamed model disk lengths."""

def required_memory_mib(physical_end, requested=None):
    floor=max(32768,((physical_end+(4<<30)+(1<<30)-1)//(1<<30))*1024)
    if requested is None:return floor
    if type(requested) is not int or requested<0:
        raise ValueError('role_memory_mib must be a nonnegative integer MiB count')
    return max(floor,requested)
