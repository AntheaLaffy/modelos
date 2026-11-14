// SPDX-License-Identifier: MIT
//! One owner-driven Flash activation: raw directory, Programs, initialized
//! Tensors, provider binding, then the initialized state version's fence.
//! The raw view precedes opening the Expert disk on the serialized port.
use super::flash::Description;
use core::ffi::c_void;

#[repr(C)]
pub struct Activation {
    phase: u32,
    error: i32,
    model: *mut c_void,
    image: *mut c_void,
    description: Description,
}
type Poll = unsafe extern "C" fn(*mut c_void) -> i32;
type View =
    unsafe extern "C" fn(*mut c_void, *mut *mut c_void, *mut *const c_void, *mut u64) -> i32;
type Create = unsafe extern "C" fn(*mut *mut c_void, *const c_void, u64) -> i32;
type Bind = unsafe extern "C" fn(*mut c_void, *mut c_void, *const c_void, u64) -> i32;
type Describe = unsafe extern "C" fn(*mut c_void, *mut Description) -> i32;
#[repr(C)]
pub struct Ports {
    image_poll: Option<Poll>,
    image_view: Option<View>,
    model_create: Option<Create>,
    model_prepare_poll: Option<Poll>,
    model_bind: Option<Bind>,
    model_bind_poll: Option<Poll>,
    model_describe: Option<Describe>,
    state_post: Option<Poll>,
    state_poll: Option<Poll>,
}
fn zero(rc: i32) -> Result<(), i32> {
    if rc == 0 {
        Ok(())
    } else {
        Err(if rc < 0 { rc } else { -5 })
    }
}
fn fenced(rc: i32) -> Result<bool, i32> {
    match rc {
        0 => Ok(false),
        1 => Ok(true),
        n => Err(if n < 0 { n } else { -5 }),
    }
}
impl Activation {
    unsafe fn poll(&mut self, p: &Ports) -> Result<i32, i32> {
        match self.phase {
            1 => {
                let rc = p.image_poll.ok_or(-95)?(self.image);
                fenced(rc)?;
                let mut data = core::ptr::null_mut();
                let mut raw = core::ptr::null();
                let mut bytes = 0;
                let rc = p.image_view.ok_or(-95)?(self.image, &mut data, &mut raw, &mut bytes);
                if rc == -16 {
                    return Ok(0);
                }
                zero(rc)?;
                if !data.is_null() || raw.is_null() || bytes == 0 || !self.model.is_null() {
                    return Err(-22);
                }
                zero(p.model_create.ok_or(-95)?(&mut self.model, raw, bytes))?;
                if self.model.is_null() {
                    return Err(-22);
                }
                self.phase = 2;
                Ok(0)
            }
            2 => {
                if !fenced(p.model_prepare_poll.ok_or(-95)?(self.model))? {
                    return Ok(0);
                }
                self.phase = 7;
                Ok(0)
            }
            7 => {
                if !fenced(p.image_poll.ok_or(-95)?(self.image))? {
                    return Ok(0);
                }
                let mut data = core::ptr::null_mut();
                let mut raw = core::ptr::null();
                let mut bytes = 0;
                zero(p.image_view.ok_or(-95)?(
                    self.image, &mut data, &mut raw, &mut bytes,
                ))?;
                if data.is_null() || raw.is_null() || bytes == 0 {
                    return Err(-22);
                }
                zero(p.model_bind.ok_or(-95)?(self.model, data, raw, bytes))?;
                self.phase = 3;
                Ok(0)
            }
            3 => {
                if !fenced(p.model_bind_poll.ok_or(-95)?(self.model))? {
                    return Ok(0);
                }
                zero(p.model_describe.ok_or(-95)?(
                    self.model,
                    &mut self.description,
                ))?;
                zero(p.state_post.ok_or(-95)?(self.model))?;
                self.phase = 6;
                Ok(0)
            }
            6 => {
                if !fenced(p.state_poll.ok_or(-95)?(self.model))? {
                    return Ok(0);
                }
                self.phase = 4;
                Ok(1)
            }
            4 => Ok(1),
            _ => Err(-16),
        }
    }
}
/// # Safety
/// The serialized owner supplies valid disjoint ABI records. Every callback
/// retains accepted work and may update the model pointer even on failure.
/// No timeout or error releases either Image/model; the owner retires them.
#[no_mangle]
pub unsafe extern "C" fn mos_flash_activation_poll(
    state: *mut Activation,
    ports: *const Ports,
) -> i32 {
    if state.is_null() || ports.is_null() {
        return -22;
    }
    let state = &mut *state;
    if state.error != 0 {
        return state.error;
    }
    match state.poll(&*ports) {
        Ok(rc) => rc,
        Err(error) => {
            state.error = error;
            error
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn owner_port_and_state_abi_sizes_are_explicit() {
        assert_eq!(core::mem::size_of::<Activation>(), 48);
        assert_eq!(core::mem::size_of::<Ports>(), 72);
    }
}
