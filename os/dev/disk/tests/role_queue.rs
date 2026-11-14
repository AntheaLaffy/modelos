extern "C" { fn complete_command(status: u8, used_bytes: u32); }
#[no_mangle]
pub unsafe extern "C" fn role_adapter_denial(disk: *mut core::ffi::c_void) {
    let mut queue = role::RoleBlockQueue::from_raw(disk).unwrap();
    assert_eq!(queue.validate_write(512, 512), Err(Error::Invalid));
    assert_eq!(queue.post_flush(), Err(Error::Invalid));
}
#[no_mangle]
pub unsafe extern "C" fn role_adapter_round_trip(
    disk: *mut core::ffi::c_void, source: u64, destination: u64,
) {
    let mut queue = role::RoleBlockQueue::from_raw(disk).unwrap();
    assert_eq!(queue.validate_write(512, 1024), Ok(()));
    assert_eq!(queue.validate_write(513, 1024), Err(Error::Invalid));
    assert_eq!(queue.validate_write(512, 1023), Err(Error::Invalid));
    assert_eq!(queue.max_write_bytes(source, 512, 1024), 1 << 20);
    assert_eq!(queue.post_write(source, 512, 1024), Ok(Posted::Accepted));
    assert_eq!(queue.post_flush(), Ok(Posted::Busy));
    assert_eq!(queue.poll(), Ok(None));
    complete_command(0, 1);
    assert_eq!(queue.poll(), Ok(Some(Ok(()))));
    assert_eq!(queue.post_flush(), Ok(Posted::Accepted));
    assert_eq!(queue.poll(), Ok(None));
    complete_command(0, 1);
    assert_eq!(queue.poll(), Ok(Some(Ok(()))));
    assert_eq!(queue.post(512, destination, 1024), Ok(Posted::Accepted));
    complete_command(0, 1025);
    assert_eq!(queue.poll(), Ok(Some(Ok(()))));
    // A device-reported write failure is fenced, never a successful Move.
    assert_eq!(queue.post_write(source, 2048, 512), Ok(Posted::Accepted));
    complete_command(1, 1);
    assert_eq!(queue.poll(), Ok(Some(Err(Error::Engine))));
}
