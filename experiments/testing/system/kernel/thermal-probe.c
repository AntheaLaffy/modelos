// SPDX-License-Identifier: GPL-2.0
/* Explicit CPU-VM test overlay; never part of a shipped ModelOS image. */
#include <linux/delay.h>
#include <linux/err.h>
#include <linux/init.h>
#include <linux/kthread.h>
#include <linux/sched.h>
#include <linux/thermal.h>

static int temperature = 20000, low_trip, high_trip, programs, criticals;
static unsigned long cooling_state;
static struct thermal_cooling_device *cooler;
static int get_temp(struct thermal_zone_device *tz, int *temp)
{ *temp = READ_ONCE(temperature); return 0; }
static int set_trips(struct thermal_zone_device *tz, int low, int high)
{ low_trip = low; high_trip = high; programs++; return 0; }
static void critical(struct thermal_zone_device *tz)
{ criticals++; } /* A synthetic zone must not shut down the VM. */
static bool bind(struct thermal_zone_device *tz, const struct thermal_trip *trip,
                 struct thermal_cooling_device *cdev, struct cooling_spec *spec)
{
 if (cdev != cooler || trip->type != THERMAL_TRIP_PASSIVE) return false;
 spec->lower = 0; spec->upper = 3; spec->weight = THERMAL_WEIGHT_DEFAULT;
 return true;
}
static int max_state(struct thermal_cooling_device *cdev, unsigned long *state)
{ *state = 3; return 0; }
static int get_state(struct thermal_cooling_device *cdev, unsigned long *state)
{ *state = cooling_state; return 0; }
static int set_state(struct thermal_cooling_device *cdev, unsigned long state)
{ cooling_state = state; return 0; }
static const struct thermal_cooling_device_ops cdev_ops = {
 .get_max_state = max_state, .get_cur_state = get_state, .set_cur_state = set_state,
};
static const struct thermal_zone_device_ops zone_ops = {
 .should_bind = bind, .get_temp = get_temp, .set_trips = set_trips,
 .critical = critical,
};
static const struct thermal_zone_params params = {
 .governor_name = "step_wise", .no_hwmon = true,
};
static const struct thermal_trip trips[] = {
 { .temperature = 40000, .hysteresis = 1000, .type = THERMAL_TRIP_PASSIVE },
 { .temperature = 90000, .type = THERMAL_TRIP_CRITICAL },
};
static void update(struct thermal_zone_device *tz, int temp)
{
 int i;
 WRITE_ONCE(temperature, temp);
 for (i = 0; i < 8; i++) {
  thermal_zone_device_update(tz, THERMAL_EVENT_UNSPECIFIED);
  msleep(20);
 }
}
static int verify(void *unused)
{
 struct thermal_zone_device *tz = NULL;
 unsigned long raised = 0;
 int hot_low = 0, hot_high = 0;
 unsigned short cs;
 const char *reason = "cooling registration";
 bool pass = false;
 msleep(100);
 cooler = thermal_cooling_device_register("modelos-probe", NULL, &cdev_ops);
 if (IS_ERR(cooler)) goto done;
 reason = "zone registration";
 tz = thermal_zone_device_register_with_trips("modelos-verify", trips,
       ARRAY_SIZE(trips), NULL, &zone_ops, &params, 0, 0);
 if (IS_ERR(tz)) { tz = NULL; goto unregister_cooler; }
 reason = "enable";
 if (thermal_zone_device_enable(tz)) goto unregister_zone;
 update(tz, 20000);
 reason = "cold boundary";
 if (cooling_state || high_trip != 40000) goto unregister_zone;
 update(tz, 60000); raised = cooling_state;
 hot_low = low_trip; hot_high = high_trip;
 reason = "governor or hardware trip window";
 /* thermal_zone_handle_trips programs an exclusive lower bound: 39000 - 1. */
 if (!raised || low_trip != 38999 || high_trip != 90000) goto unregister_zone;
 update(tz, 110000);
 reason = "critical callback";
 if (!criticals) goto unregister_zone;
 update(tz, 20000);
 reason = "cooldown";
 if (cooling_state) goto unregister_zone;
 asm volatile("mov %%cs,%0" : "=r"(cs));
 reason = "execution context";
 if ((cs & 3) || current->mm) goto unregister_zone;
 pass = true;
unregister_zone:
 thermal_zone_device_unregister(tz);
unregister_cooler:
 thermal_cooling_device_unregister(cooler);
done:
 if (pass)
  pr_info("MODELOS_THERMAL_PROBE PASS high_state=%lu cooldown=%lu critical=%d trip_programs=%d low=%d high=%d cleanup=ok cpl=0 mm=none\n",
          raised, cooling_state, criticals, programs, hot_low, hot_high);
 else
  pr_err("MODELOS_THERMAL_PROBE FAIL reason=%s high_state=%lu current=%lu critical=%d low=%d high=%d\n",
         reason, raised, cooling_state, criticals, low_trip, high_trip);
 return 0;
}
static int __init start_probe(void)
{
 struct task_struct *task = kthread_run(verify, NULL, "modelos-thermal-probe");
 if (IS_ERR(task)) pr_err("MODELOS_THERMAL_PROBE FAIL reason=kthread\n");
 return 0;
}
late_initcall(start_probe);
