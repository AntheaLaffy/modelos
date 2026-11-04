/* SPDX-License-Identifier: MIT */
/* Cold Linux factory retains production graphs without recording a snapshot. */
int l1_checkpoint(const char *label){(void)label;return 0;}
int l1_image_auxiliary(int on){(void)on;return 0;}
int l1_image_detach(void){return 0;}
