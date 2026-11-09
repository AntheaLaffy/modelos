/* SPDX-License-Identifier: MIT */
#ifndef MODELOS_IMAGE_POLICY_H
#define MODELOS_IMAGE_POLICY_H
#include "../memory/policy.h"
/* Resident-tier preset from the pinned source engine's generate.cpp.
 * Immutable Image data; mutable scores and observations belong to Instances. */
static const struct mos_frequency_config mos_image_frequency_policy={
 .numerator=7,.denominator=10,.interval=4,.move_limit=96,.min_gain=3ULL<<31,
};
#endif
