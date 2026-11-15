// SPDX-License-Identifier: MIT
//! The actual firmware-described CMOS wall clock for bootstrap. Each call is
//! one bounded stable read; UIP, a changed second, dead battery or absent
//! century returns an error. No captured epoch or elapsed-uptime fallback.
use crate::gpu::{Error, Result};
#[derive(Clone, Copy)]
struct Sample {
    second: u8,
    minute: u8,
    hour: u8,
    day: u8,
    month: u8,
    year: u8,
    century: u8,
    control: u8,
    valid: u8,
}
fn digit(x: u8, binary: bool) -> Result<u64> {
    if binary {
        return Ok(x as u64);
    }
    if x & 15 > 9 || x >> 4 > 9 {
        return Err(Error::Invalid);
    }
    Ok((x >> 4) as u64 * 10 + (x & 15) as u64)
}
fn leap(y: u64) -> bool {
    y % 4 == 0 && (y % 100 != 0 || y % 400 == 0)
}
impl Sample {
    fn epoch(self) -> Result<u64> {
        if self.control & 0x80 != 0 || self.valid & 0x80 == 0 {
            return Err(Error::Invalid);
        }
        let binary = self.control & 4 != 0;
        let (second, minute, mut hour, day, month, year, century) = (
            digit(self.second, binary)?,
            digit(self.minute, binary)?,
            digit(self.hour & 0x7f, binary)?,
            digit(self.day, binary)?,
            digit(self.month, binary)?,
            digit(self.year, binary)?,
            digit(self.century, binary)?,
        );
        if year > 99 || century < 19 || century > 99 {
            return Err(Error::Invalid);
        }
        if self.control & 2 == 0 {
            if !(1..=12).contains(&hour) {
                return Err(Error::Invalid);
            }
            hour = hour % 12 + if self.hour & 0x80 != 0 { 12 } else { 0 };
        } else if self.hour & 0x80 != 0 {
            return Err(Error::Invalid);
        }
        let y = century * 100 + year;
        if second > 59 || minute > 59 || hour > 23 || y < 1970 || !(1..=12).contains(&month) {
            return Err(Error::Invalid);
        }
        let mut months = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31];
        if leap(y) {
            months[1] = 29;
        }
        if day == 0 || day > months[month as usize - 1] {
            return Err(Error::Invalid);
        }
        let before = |y: u64| {
            let n = y - 1;
            365 * n + n / 4 - n / 100 + n / 400
        };
        let days =
            before(y) - before(1970) + months[..month as usize - 1].iter().sum::<u64>() + day - 1;
        let seconds = ((days * 24 + hour) * 60 + minute) * 60 + second;
        seconds.checked_mul(1_000_000_000).ok_or(Error::Bounds)
    }
}
/// Firmware-described actual RTC. Its epoch resolution is one second, as
/// reported by the hardware; this is not a nanosecond accuracy claim.
#[cfg(feature = "kernel")]
pub struct Rtc {
    century: u8,
}
#[cfg(feature = "kernel")]
impl Rtc {
    /// Use the SAME checksum-checked ACPI finder as CPU topology. An absent
    /// century/legacy RTC is unsupported, never guessed from the current year.
    /// # Safety
    /// BSP owns CMOS ports 70/71 exclusively across cores and interrupt/NMI
    /// handlers. The retained firmware tables are readable/immutable, the TSC
    /// is calibrated, and this NMI-enabled profile has no CMOS-using NMI code.
    pub unsafe fn discover() -> Result<Self> {
        let fadt = super::acpi::find(*b"FACP").ok_or(Error::Missing)?;
        let b = fadt.bytes();
        if b.len() < 116 || b[8] < 3 {
            return Err(Error::Unsupported);
        }
        let architecture = u16::from_le_bytes(b[109..111].try_into().unwrap());
        let flags = u32::from_le_bytes(b[112..116].try_into().unwrap());
        if architecture & (1 << 5) != 0 || flags & (1 << 20) != 0 || b[108] <= 0x0d || b[108] > 0x7f
        {
            return Err(Error::Unsupported);
        }
        if super::envelope::ticks_per_second() == 0 {
            return Err(Error::Missing);
        }
        Ok(Self { century: b[108] })
    }
    unsafe fn read(index: u8) -> u8 {
        core::arch::asm!("out dx, al",in("dx")0x70u16,in("al")index,options(nostack));
        let value: u8;
        core::arch::asm!("in al, dx",in("dx")0x71u16,out("al")value,options(nostack));
        value
    }
    unsafe fn sample(&mut self) -> Result<u64> {
        // Same MC146818 ordering: sample seconds BEFORE testing UIP and again
        // around the fields. One call never spins or sleeps waiting for UIP.
        let start = super::envelope::tsc();
        let hz = super::envelope::ticks_per_second();
        if hz == 0 {
            return Err(Error::Missing);
        }
        let second = Self::read(0);
        if Self::read(0x0a) & 0x80 != 0 || Self::read(0) != second {
            return Err(Error::Busy);
        }
        let sample = Sample {
            second,
            minute: Self::read(2),
            hour: Self::read(4),
            day: Self::read(7),
            month: Self::read(8),
            year: Self::read(9),
            century: Self::read(self.century),
            control: Self::read(0x0b),
            valid: Self::read(0x0d),
        };
        if Self::read(0x0a) & 0x80 != 0
            || Self::read(0) != second
            || super::envelope::tsc().wrapping_sub(start) > hz / 500
        {
            return Err(Error::Busy);
        }
        sample.epoch()
    }
}
#[cfg(feature = "kernel")]
unsafe impl crate::gpu::bootstrap::ports::Clock for Rtc {
    fn realtime_ns(&mut self) -> Result<u64> {
        unsafe { self.sample() }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    fn sample() -> Sample {
        Sample {
            second: 0,
            minute: 0,
            hour: 0,
            day: 1,
            month: 1,
            year: 70,
            century: 19,
            control: 6,
            valid: 0x80,
        }
    }
    #[test]
    fn epoch_and_binary_bcd_12h_modes_agree_on_actual_calendar() {
        assert_eq!(sample().epoch(), Ok(0));
        let mut s = Sample {
            second: 6,
            minute: 7,
            hour: 13,
            day: 15,
            month: 11,
            year: 26,
            century: 20,
            ..sample()
        };
        assert_eq!(s.epoch(), Ok(1794748026000000000));
        let actual = s.epoch();
        s.control = 0;
        s.hour = 0x81;
        s.day = 0x15;
        s.month = 0x11;
        s.year = 0x26;
        s.century = 0x20;
        assert_eq!(s.epoch(), actual);
        s.hour = 0x12;
        s.minute = 0;
        s.second = 0;
        s.day = 1;
        s.month = 1;
        s.year = 0x70;
        s.century = 0x19;
        assert_eq!(s.epoch(), Ok(0));
    }
    #[test]
    fn calendar_leaps_and_bad_cmos_never_guess_an_epoch() {
        let mut s = Sample {
            year: 0,
            century: 20,
            month: 2,
            day: 29,
            ..sample()
        };
        assert!(s.epoch().is_ok());
        s.century = 21;
        assert_eq!(s.epoch(), Err(Error::Invalid));
        s.century = 20;
        s.month = 13;
        assert_eq!(s.epoch(), Err(Error::Invalid));
        s = sample();
        s.valid = 0;
        assert_eq!(s.epoch(), Err(Error::Invalid));
        s = sample();
        s.control |= 0x80;
        assert_eq!(s.epoch(), Err(Error::Invalid));
        s = sample();
        s.control = 2;
        s.second = 0x6a;
        assert_eq!(s.epoch(), Err(Error::Invalid));
        s = sample();
        s.year = 99;
        s.century = 99;
        assert_eq!(s.epoch(), Err(Error::Bounds));
    }
}
