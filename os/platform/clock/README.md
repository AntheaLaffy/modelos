# Bootstrap wall clock

## What it is

`clock::Rtc::discover` obtains the actual century register and legacy RTC
presence from the same checked ACPI walker CPU topology uses. Its public
runtime interface is the existing `bootstrap::ports::Clock`; it reads actual
CMOS in bounded calls. UIP or a changed second returns Busy for the original
Executor to retry, without publication or a second polling loop. Missing RTC,
century, battery validity or calibrated TSC refuses use. No epoch is guessed.

## Public interface

`clock::Rtc::discover`, and the runtime `bootstrap::ports::Clock` it backs.

## Depends on

Dependencies: original firmware tables, exclusively owned CMOS ports, and the
calibrated TSC for bounding each read. The hardware resolution is one second;
this does not claim nanosecond accuracy. Run `platform::clock::tests` and
`platform::acpi::tests`, then kernel-feature check. CPU calendar/checksum tests
do not qualify actual RTC, ACPI mapping, GPU bootstrap or a served request.

## Test
