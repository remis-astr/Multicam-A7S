/* SPDX-License-Identifier: GPL-2.0 */
/*
 * Sony Starvis 2 RAW sensor driver (IMX585, IMX678, IMX662) for the Allwinner
 * VIN framework (Radxa Cubie A7S, A733 / sun60iw2, BSP kernel 6.6.98-aw2511).
 *
 * One source, three modules: imx585_mipi.c / imx678_mipi.c / imx662_mipi.c
 * define STARVIS2_IMX585 / _IMX678 / _IMX662 and include this file. The three
 * sensors share their register map (STANDBY 0x3000, XMSTA 0x3002, INCK_SEL
 * 0x3014, DATARATE_SEL 0x3015, VMAX 0x3028, HMAX 0x302c, SHR0 0x3050, gain
 * 0x306c / 0x3070 on the IMX678, BLKLEVEL 0x30dc, window 0x303c-0x3046);
 * their init tables differ (starvis2_tables.h).
 *
 * Written 2026-10-17 WITHOUT hardware, from:
 *  - the VIN framework, exposure/gain handling and long-pose strategy of
 *    drivers/imx327/imx327_mipi.c (validated on the A7S);
 *  - Will Whang's Raspberry Pi drivers (github.com/will127534, GPL-2.0):
 *    init tables (extracted unchanged), stream-on sequence, link rates,
 *    INCK table, HMAX per link rate (4-lane table x2 on 2 lanes), window
 *    cropping registers (imx585.c), 500 ms power-on delay.
 *
 * Output: MEDIA_BUS_FMT_SRGGB12_1X12 (Will's unflipped RGGB), 2 data lanes.
 *
 * Exposure: same unit as every A7S driver, lines of 29.63 us in Q4 (16 = one
 * line of HMAX 4400 at 148.5 MHz, the IMX327's 445.5 Mbit/s line). Converted
 * here to lines of the current HMAX (HMAX / 74.25 MHz; at 891 Mbit/s the
 * full-width HMAX is 2200, i.e. exactly that unit). Poses longer than the
 * frame stretch VMAX (20 bits), then HMAX, as in imx327_mipi.c.
 *
 * Modes:
 *  - IMX585 / IMX678: 1920x1080 2x2 binned (full field), 3840x2160 native,
 *    and centered native-resolution "planetary" crops 1916x1080 (not 1920:
 *    the VIN picks a window by size alone), 1280x720, 640x480 through the sensor's window cropping mode (WINMODE crop,
 *    PIX_HST/HWIDTH/VST/VWIDTH), which reads fewer lines and pixels;
 *  - IMX662: 1920x1080 native and the 1280x720, 640x480 crops.
 *
 * TO VALIDATE ON HARDWARE (nothing here has run yet):
 *  - crop timing: VMAX = height + the full frame's vertical blanking, HMAX
 *    scaled to the cropped width (link budget), floored at hmax_min (the
 *    4-lane minimum, i.e. the readout limit) — parameters vmargin/hmax_min;
 *  - window origin (CROP_HST0/VST0 below: Will's IMX585 values, assumed for
 *    the IMX678/IMX662) and the Bayer phase of the crops;
 *  - REGHOLD at 0x3001 (Sony convention, not used by Will's drivers);
 *  - whether stream off (STANDBY) puts the MIPI clock lane back to LP-11
 *    (the IMX327 needed a software reset for the A733 receiver; here the
 *    module power is cycled by PE8 at each open of /dev/video0);
 *  - 1188 / 1440 Mbit/s on the A733 receiver (only 891 is validated).
 */

#include "utility/vin_log.h"
#include <linux/init.h>
#include <linux/module.h>
#include <linux/slab.h>
#include <linux/i2c.h>
#include <linux/delay.h>
#include <linux/videodev2.h>
#include <linux/clk.h>
#include <media/v4l2-device.h>
#include <media/v4l2-mediabus.h>
#include <linux/io.h>

#include "camera.h"
#include "sensor_helper.h"

MODULE_AUTHOR("Remi Sanderre");
MODULE_DESCRIPTION("A low-level driver for Sony Starvis 2 sensors (RAW, Allwinner VIN)");
MODULE_LICENSE("GPL");

/* ------------------------------------------------------------------------
 * Per-sensor constants
 */
#if defined(STARVIS2_IMX585)
#define SENSOR_NAME		"imx585_mipi"
#define SENSOR_LABEL		"IMX585"
#define V4L2_IDENT_SENSOR	0x0585
#define SV2_REG_GAIN		0x306c
#define SV2_ACTIVE_W		3840
#define SV2_ACTIVE_H		2160
#define SV2_VMAX_FULL		2250
#define SV2_HAS_BINNING		1
/* min HMAX, 4-lane, 12-bit, all pixels, at 891 / 1188 / 1440 Mbit/s */
#define SV2_HMAX_4L		{1100, 792, 660}
#elif defined(STARVIS2_IMX678)
#define SENSOR_NAME		"imx678_mipi"
#define SENSOR_LABEL		"IMX678"
#define V4L2_IDENT_SENSOR	0x0678
#define SV2_REG_GAIN		0x3070
#define SV2_ACTIVE_W		3840
#define SV2_ACTIVE_H		2160
#define SV2_VMAX_FULL		2250
#define SV2_HAS_BINNING		1
#define SV2_HMAX_4L		{1100, 792, 660}
#elif defined(STARVIS2_IMX662)
#define SENSOR_NAME		"imx662_mipi"
#define SENSOR_LABEL		"IMX662"
#define V4L2_IDENT_SENSOR	0x0662
#define SV2_REG_GAIN		0x306c
#define SV2_ACTIVE_W		1920
#define SV2_ACTIVE_H		1080
#define SV2_VMAX_FULL		1250
#define SV2_HAS_BINNING		0
#define SV2_HMAX_4L		{990, 660, 660}
#else
#error "define STARVIS2_IMX585, STARVIS2_IMX678 or STARVIS2_IMX662"
#endif

/* Window origin of the active area (Will's imx585.c: PIX_HST 8, PIX_VST 12). */
#define CROP_HST0		8
#define CROP_VST0		12

/* ------------------------------------------------------------------------
 * Registers
 */
#define SV2_STANDBY		0x3000
#define SV2_REGHOLD		0x3001
#define SV2_XMSTA		0x3002
#define SV2_INCK_SEL		0x3014
#define SV2_DATARATE_SEL	0x3015
#define SV2_WINMODE		0x3018
#define SV2_WINMODE_CROP	0x04	/* bit 2: window cropping */
#define SV2_BIN_MODE		0x3019	/* 0 = colour */
#define SV2_ADDMODE		0x301b	/* 1 = 2x2 binning */
#define SV2_FDG_SEL0		0x3030	/* 1 = HCG */
#define SV2_PIX_HST		0x303c
#define SV2_PIX_HWIDTH		0x303e
#define SV2_LANEMODE		0x3040
#define SV2_PIX_VST		0x3044
#define SV2_PIX_VWIDTH		0x3046
#define SV2_VMAX		0x3028	/* 20 bits, little endian */
#define SV2_VMAX_MAX		0xfffff
#define SV2_HMAX		0x302c	/* 16 bits */
#define SV2_HMAX_MAX		0xffff
#define SV2_SHR0		0x3050	/* 20 bits */
#define SV2_SHR_MIN		8
#define SV2_XXS_OUTSEL		0x30a4
#define SV2_XXS_DRV		0x30a6
#define SV2_EXTMODE		0x30ce
#define SV2_DIG_CLP_VSTART	0x30d5	/* IMX585: 4 native, 2 binned */
#define SV2_BLKLEVEL		0x30dc	/* 16 bits */
#define SV2_DIGITAL_CLAMP	0x3458

#define SV2_CLK			74250000	/* HMAX counts this clock */
#define SV2_HMAX_NOMINAL	2200		/* one 29.63 us exposure unit */
#define SV2_EXP_MIN		2
/* Longest pose in nominal lines: (VMAX_MAX - SHR_MIN) x HMAX_MAX / 2200. */
#define SV2_EXP_LINES_MAX	31237000
/* 0..240 at 0.3 dB/step (72 dB, analog then digital). */
#define SV2_GAIN_REG_MAX	240
#define SV2_GAIN_REG_MIN_HCG	34
#define SV2_GAIN_Q4_MAX		(3981 << 4)	/* 10^(72/20) */

/* ------------------------------------------------------------------------
 * Module parameters
 */
static uint inck = 24000000;
module_param(inck, uint, 0444);
MODULE_PARM_DESC(inck, "Module oscillator in Hz: 24000000 (StarlightEye, default), 27000000, 37125000, 72000000, 74250000");

static uint link_mbps = 891;	/* set through link_ops, after the mode table */

static bool hcg_mode;
module_param(hcg_mode, bool, 0664);
MODULE_PARM_DESC(hcg_mode, "High conversion gain (FDG_SEL0); gain register then starts at 34");

static uint black_level = 50;
module_param(black_level, uint, 0664);
MODULE_PARM_DESC(black_level, "BLKLEVEL register (default 50, Will Whang's drivers; 200 in 12-bit data)");

static bool isp_ae;
module_param(isp_ae, bool, 0664);
MODULE_PARM_DESC(isp_ae, "Accept exposure/gain requests from the ISP 3A; off = manual RAW control only");

static uint vmargin = SV2_VMAX_FULL - SV2_ACTIVE_H;	/* set through timing_ops */
static uint hmax_min = 550;				/* idem */

/* ------------------------------------------------------------------------
 * Register tables
 */
#include "starvis2_tables.h"

static struct regval_list sensor_fmt_raw[] = {
};

static int sv2_write_table(struct v4l2_subdev *sd, struct regval_list *regs,
			   int size, const char *name)
{
	int i, ret;

	for (i = 0; i < size; i++) {
		ret = sensor_write(sd, regs[i].addr, regs[i].data);
		if (ret < 0) {
			sensor_err("%s failed at %d/%d: reg=0x%04x val=0x%02x ret=%d\n",
				   name, i, size, regs[i].addr, regs[i].data, ret);
			return ret;
		}
		usleep_range(100, 200);
	}
	return 0;
}

static int sv2_write16(struct v4l2_subdev *sd, addr_type reg, unsigned int val)
{
	int ret = sensor_write(sd, reg, val & 0xff);

	return ret ? ret : sensor_write(sd, reg + 1, (val >> 8) & 0xff);
}

static int sv2_write20(struct v4l2_subdev *sd, addr_type reg, unsigned int val)
{
	int ret = sensor_write(sd, reg, val & 0xff);

	if (!ret)
		ret = sensor_write(sd, reg + 1, (val >> 8) & 0xff);
	return ret ? ret : sensor_write(sd, reg + 2, (val >> 16) & 0x0f);
}

/* ------------------------------------------------------------------------
 * Modes. hts/vts/fps_fixed/mipi_bps are recomputed by sv2_update_timing()
 * from the link rate and the crop parameters.
 */
struct sv2_mode {
	unsigned int width, height;
	bool binned;
};

static const struct sv2_mode sv2_modes[] = {
#if SV2_HAS_BINNING
	{1920, 1080, true},			/* full field, 2x2 binned */
	{SV2_ACTIVE_W, SV2_ACTIVE_H, false},	/* native */
#endif
	/*
	 * Centered crop. The VIN picks a window by size alone, so it must not
	 * equal the binned mode's: 1916 wide, as the Pi's IMX477 crop modes
	 * (1920 on the IMX662, which has no binned mode).
	 */
	{SV2_HAS_BINNING ? 1916 : 1920, 1080, false},
	{1280, 720, false},
	{640, 480, false},
};

#define SV2_WIN(i) {						\
	.width = 0, .height = 0, .hoffset = 0, .voffset = 0,	\
	.pclk = SV2_CLK, .bin_factor = 1,			\
	.intg_min = SV2_EXP_MIN << 4,				\
	.intg_max = SV2_EXP_LINES_MAX << 4,			\
	.gain_min = 1 << 4, .gain_max = SV2_GAIN_Q4_MAX,	\
	.regs = NULL, .regs_size = 0, .set_size = NULL,		\
	.top_clk = 300000000, .isp_clk = 297000000,		\
	.mipi_bps = 891 * 1000 * 1000,				\
}

static struct sensor_win_size sensor_win_sizes[ARRAY_SIZE(sv2_modes)] = {
	SV2_WIN(0), SV2_WIN(1), SV2_WIN(2),
#if SV2_HAS_BINNING
	SV2_WIN(3), SV2_WIN(4),
#endif
};
#define N_WIN_SIZES (ARRAY_SIZE(sensor_win_sizes))

static const struct sv2_mode *sv2_mode_of(struct sensor_win_size *w)
{
	return &sv2_modes[w - sensor_win_sizes];
}

static int sv2_rate_index(void)
{
	return link_mbps >= 1440 ? 2 : link_mbps >= 1188 ? 1 : 0;
}

/* Minimum HMAX of a mode: the full-width 2-lane value (4-lane table x2),
 * scaled to the transmitted width, never below the readout limit. */
static unsigned int sv2_mode_hmax(const struct sv2_mode *m)
{
	static const unsigned int hmax_4l[] = SV2_HMAX_4L;
	unsigned int full = hmax_4l[sv2_rate_index()] * 2;
	unsigned int h;

	if (m->binned || m->width >= SV2_ACTIVE_W)
		return full;
	h = DIV_ROUND_UP(full * m->width, SV2_ACTIVE_W);
	return max(h, hmax_min);
}

static unsigned int sv2_mode_vmax(const struct sv2_mode *m)
{
	if (m->binned || m->height >= SV2_ACTIVE_H)
		return SV2_VMAX_FULL;
	return m->height + vmargin;
}

static bool sv2_streaming;
static unsigned int sv2_base_vts;	/* VMAX for the requested frame rate */
static unsigned int sv2_vts;		/* VMAX programmed */
static unsigned int sv2_hmax;		/* HMAX programmed */
static unsigned int sv2_gain_reg;

static void sv2_update_timing(void)
{
	static const unsigned int mbps[] = {891, 1188, 1440};
	int i;

	link_mbps = mbps[sv2_rate_index()];
	for (i = 0; i < N_WIN_SIZES; i++) {
		struct sensor_win_size *w = &sensor_win_sizes[i];
		const struct sv2_mode *m = &sv2_modes[i];

		w->width = m->width;
		w->height = m->height;
		w->hts = sv2_mode_hmax(m);
		w->vts = sv2_mode_vmax(m);
		w->mipi_bps = link_mbps * 1000 * 1000;
		w->fps_fixed = SV2_CLK / (w->hts * w->vts);
	}
}

static int sv2_set_uint(const char *val, const struct kernel_param *kp)
{
	int ret;

	if (sv2_streaming)
		return -EBUSY;
	ret = param_set_uint(val, kp);
	if (!ret)
		sv2_update_timing();
	return ret;
}

static const struct kernel_param_ops sv2_timing_ops = {
	.set = sv2_set_uint,
	.get = param_get_uint,
};
module_param_cb(link_mbps, &sv2_timing_ops, &link_mbps, 0664);
MODULE_PARM_DESC(link_mbps, "MIPI rate per lane: 891 (default, validated on the A733 with the IMX327), 1188, 1440; change only while not streaming");
module_param_cb(vmargin, &sv2_timing_ops, &vmargin, 0664);
MODULE_PARM_DESC(vmargin, "Crop modes: VMAX = height + vmargin (default: the full frame's blanking)");
module_param_cb(hmax_min, &sv2_timing_ops, &hmax_min, 0664);
MODULE_PARM_DESC(hmax_min, "Crop modes: lowest HMAX (default 550, the 4-lane readout limit)");

/* ------------------------------------------------------------------------
 * Exposure (see the header): exp_val in Q4 nominal 29.63 us lines.
 */
static int sv2_write_timing(struct v4l2_subdev *sd, unsigned int hmax,
			    unsigned int vmax, unsigned int shr)
{
	int ret = 0;

	ret |= sensor_write(sd, SV2_REGHOLD, 0x01);
	ret |= sv2_write16(sd, SV2_HMAX, hmax);
	ret |= sv2_write20(sd, SV2_VMAX, vmax);
	ret |= sv2_write20(sd, SV2_SHR0, shr);
	ret |= sensor_write(sd, SV2_REGHOLD, 0x00);
	return ret ? -EIO : 0;
}

static int sensor_g_exp(struct v4l2_subdev *sd, __s32 *value)
{
	*value = to_state(sd)->exp;
	return 0;
}

static int sensor_s_exp(struct v4l2_subdev *sd, unsigned int exp_val)
{
	struct sensor_info *info = to_state(sd);
	struct sensor_win_size *wsize = info->current_wins;
	unsigned int base_h = wsize ? wsize->hts : sensor_win_sizes[0].hts;
	unsigned int lines, eff, hmax, vmax;
	int ret;

	if (exp_val > SV2_EXP_LINES_MAX << 4)
		exp_val = SV2_EXP_LINES_MAX << 4;
	lines = DIV_ROUND_CLOSEST_ULL((u64)exp_val * SV2_HMAX_NOMINAL, 16 * base_h);
	if (lines < SV2_EXP_MIN)
		lines = SV2_EXP_MIN;

	if (lines + SV2_SHR_MIN <= SV2_VMAX_MAX) {
		hmax = base_h;
		eff = lines;
		vmax = max(sv2_base_vts, eff + SV2_SHR_MIN);
	} else {
		hmax = DIV_ROUND_UP_ULL((u64)lines * base_h, SV2_VMAX_MAX - SV2_SHR_MIN);
		if (hmax > SV2_HMAX_MAX)
			hmax = SV2_HMAX_MAX;
		eff = DIV_ROUND_CLOSEST_ULL((u64)lines * base_h, hmax);
		if (eff > SV2_VMAX_MAX - SV2_SHR_MIN)
			eff = SV2_VMAX_MAX - SV2_SHR_MIN;
		vmax = eff + SV2_SHR_MIN;
	}

	ret = sv2_write_timing(sd, hmax, vmax, vmax - eff);
	if (ret)
		return ret;
	sv2_hmax = hmax;
	sv2_vts = vmax;
	info->exp = exp_val;
	sensor_dbg("exp q4 %u -> lines %u, hmax %u, vmax %u\n", exp_val, lines, hmax, vmax);
	return 0;
}

/* ------------------------------------------------------------------------
 * Gain: register in 0.3 dB steps, as on the IMX327 (same conversion).
 */
static const u16 sv2_db_steps_q10[20] = {
	1024, 1060, 1097, 1136, 1176, 1217, 1260, 1304, 1350, 1397,
	1446, 1497, 1550, 1604, 1661, 1719, 1780, 1842, 1907, 1974,
};
#define SV2_6DB_Q10		2043

static unsigned int sv2_gain_q4_to_reg(unsigned int gain_q4)
{
	u64 x;
	unsigned int reg = 0;
	int k;

	if (gain_q4 <= 16)
		return 0;
	x = (u64)gain_q4 << 6;
	while (x >= SV2_6DB_Q10 && reg + 20 <= SV2_GAIN_REG_MAX) {
		x = div_u64(x * 1024, SV2_6DB_Q10);
		reg += 20;
	}
	for (k = 19; k > 0; k--)
		if (x >= sv2_db_steps_q10[k])
			break;
	return min_t(unsigned int, reg + k, SV2_GAIN_REG_MAX);
}

static unsigned int sv2_gain_reg_to_q4(unsigned int reg)
{
	u64 x = sv2_db_steps_q10[reg % 20];
	unsigned int n;

	for (n = reg / 20; n; n--)
		x = div_u64(x * SV2_6DB_Q10, 1024);
	return (unsigned int)(x >> 6);
}

static int sv2_write_gain_reg(struct v4l2_subdev *sd, unsigned int reg)
{
	int ret;

	if (hcg_mode && reg < SV2_GAIN_REG_MIN_HCG)
		reg = SV2_GAIN_REG_MIN_HCG;
	if (reg > SV2_GAIN_REG_MAX)
		reg = SV2_GAIN_REG_MAX;
	ret = sv2_write16(sd, SV2_REG_GAIN, reg);
	if (!ret)
		sv2_gain_reg = reg;
	return ret;
}

static int sensor_g_gain(struct v4l2_subdev *sd, __s32 *value)
{
	*value = to_state(sd)->gain;
	return 0;
}

static int sensor_s_gain(struct v4l2_subdev *sd, int gain_val)
{
	struct sensor_info *info = to_state(sd);
	int ret;

	ret = sv2_write_gain_reg(sd, sv2_gain_q4_to_reg(max(gain_val, 16)));
	if (!ret)
		info->gain = sv2_gain_reg_to_q4(sv2_gain_reg);
	return ret;
}

static int sensor_s_analogue_gain(struct v4l2_subdev *sd, int reg)
{
	struct sensor_info *info = to_state(sd);
	int ret = sv2_write_gain_reg(sd, reg);

	if (!ret)
		info->gain = sv2_gain_reg_to_q4(sv2_gain_reg);
	return ret;
}

static int sensor_s_exp_gain(struct v4l2_subdev *sd, struct sensor_exp_gain *eg)
{
	int ret = sensor_s_exp(sd, eg->exp_val);

	return ret ? ret : sensor_s_gain(sd, eg->gain_val);
}

static int sensor_s_fps(struct v4l2_subdev *sd, struct sensor_fps *fps)
{
	struct sensor_info *info = to_state(sd);
	struct sensor_win_size *wsize = info->current_wins;
	unsigned int vts;

	if (!wsize || !fps->fps)
		return -EINVAL;
	vts = wsize->pclk / fps->fps / wsize->hts;
	vts = clamp_t(unsigned int, vts, wsize->vts, SV2_VMAX_MAX);
	sv2_base_vts = vts;
	return sensor_s_exp(sd, info->exp);
}

/* ------------------------------------------------------------------------
 * Power, reset, detection. Pi camera modules: own oscillator and
 * regulators switched by the CAM_GPIO line (connector pin 11 = PE8 here,
 * driven as PWDN, active high). Will's drivers wait 500 ms after it.
 */
static int sensor_power(struct v4l2_subdev *sd, int on)
{
	switch (on) {
	case STBY_ON:
		cci_lock(sd);
		sensor_write(sd, SV2_STANDBY, 0x01);
		cci_unlock(sd);
		break;
	case STBY_OFF:
		cci_lock(sd);
		sensor_write(sd, SV2_STANDBY, 0x00);
		cci_unlock(sd);
		break;
	case PWR_ON:
		cci_lock(sd);
		vin_gpio_set_status(sd, PWDN, 1);
		vin_gpio_set_status(sd, RESET, 1);
		vin_gpio_set_status(sd, POWER_EN, 1);
		vin_gpio_write(sd, RESET, CSI_GPIO_LOW);
		vin_gpio_write(sd, PWDN, CSI_GPIO_LOW);
		vin_gpio_write(sd, POWER_EN, CSI_GPIO_HIGH);
		vin_set_pmu_channel(sd, IOVDD, ON);
		usleep_range(10000, 12000);
		vin_set_pmu_channel(sd, DVDD, ON);
		vin_set_pmu_channel(sd, AVDD, ON);
		vin_gpio_write(sd, RESET, CSI_GPIO_HIGH);
		vin_gpio_write(sd, PWDN, CSI_GPIO_HIGH);
		vin_set_mclk_freq(sd, inck);
		vin_set_mclk(sd, ON);
		msleep(500);
		cci_unlock(sd);
		break;
	case PWR_OFF:
		cci_lock(sd);
		vin_gpio_set_status(sd, PWDN, 1);
		vin_gpio_set_status(sd, RESET, 1);
		vin_gpio_write(sd, RESET, CSI_GPIO_LOW);
		vin_gpio_write(sd, PWDN, CSI_GPIO_LOW);
		vin_set_mclk(sd, OFF);
		vin_set_pmu_channel(sd, AVDD, OFF);
		vin_set_pmu_channel(sd, DVDD, OFF);
		vin_set_pmu_channel(sd, IOVDD, OFF);
		vin_gpio_write(sd, POWER_EN, CSI_GPIO_LOW);
		vin_gpio_set_status(sd, RESET, 0);
		vin_gpio_set_status(sd, PWDN, 0);
		vin_gpio_set_status(sd, POWER_EN, 0);
		cci_unlock(sd);
		break;
	default:
		return -EINVAL;
	}
	return 0;
}

static int sensor_reset(struct v4l2_subdev *sd, u32 val)
{
	vin_gpio_write(sd, RESET, val ? CSI_GPIO_LOW : CSI_GPIO_HIGH);
	usleep_range(1000, 1200);
	return 0;
}

/* No chip ID register (Will's drivers read BLKLEVEL as a presence test). */
static int sensor_detect(struct v4l2_subdev *sd)
{
	data_type lo = 0, hi = 0;

	if (sensor_read(sd, SV2_BLKLEVEL, &lo) || sensor_read(sd, SV2_BLKLEVEL + 1, &hi)) {
		sensor_err("no answer on I2C\n");
		return -ENODEV;
	}
	sensor_print(SENSOR_LABEL " probe: BLKLEVEL = %u\n", (hi << 8) | lo);
	return 0;
}

static int sensor_init(struct v4l2_subdev *sd, u32 val)
{
	struct sensor_info *info = to_state(sd);
	int ret = sensor_detect(sd);

	if (ret)
		return ret;
	info->focus_status = 0;
	info->low_speed = 0;
	info->width = sensor_win_sizes[0].width;
	info->height = sensor_win_sizes[0].height;
	info->hflip = 0;
	info->vflip = 0;
	info->gain = 16;
	info->exp = 0;
	info->tpf.numerator = 1;
	info->tpf.denominator = sensor_win_sizes[0].fps_fixed;
	info->preview_first_flag = 1;
	return 0;
}

static long sensor_ioctl(struct v4l2_subdev *sd, unsigned int cmd, void *arg)
{
	struct sensor_info *info = to_state(sd);

	switch (cmd) {
	case GET_CURRENT_WIN_CFG:
		if (!info->current_wins)
			return -1;
		memcpy(arg, info->current_wins, sizeof(*info->current_wins));
		return 0;
	case SET_FPS:
		return 0;
	case VIDIOC_VIN_SENSOR_EXP_GAIN:
		return isp_ae ? sensor_s_exp_gain(sd, (struct sensor_exp_gain *)arg) : 0;
	case VIDIOC_VIN_SENSOR_SET_FPS:
		return sensor_s_fps(sd, (struct sensor_fps *)arg);
	case VIDIOC_VIN_SENSOR_CFG_REQ:
		sensor_cfg_req(sd, (struct sensor_config *)arg);
		return 0;
	}
	return -EINVAL;
}

static struct sensor_format_struct sensor_formats[] = {
	{
		.desc = "Raw RGB Bayer",
		.mbus_code = MEDIA_BUS_FMT_SRGGB12_1X12,
		.regs = sensor_fmt_raw,
		.regs_size = ARRAY_SIZE(sensor_fmt_raw),
		.bpp = 1
	},
};
#define N_FMTS ARRAY_SIZE(sensor_formats)

/* ------------------------------------------------------------------------
 * Stream on/off
 */
static int sv2_write_window(struct v4l2_subdev *sd, const struct sv2_mode *m)
{
	/* Window in native pixels: the whole active area when binned. */
	unsigned int w = m->binned ? SV2_ACTIVE_W : m->width;
	unsigned int h = m->binned ? SV2_ACTIVE_H : m->height;
	unsigned int hst = CROP_HST0 + (((SV2_ACTIVE_W - w) / 2) & ~1);
	unsigned int vst = CROP_VST0 + (((SV2_ACTIVE_H - h) / 2) & ~1);
	data_type winmode = 0;
	int ret;

	ret = sensor_read(sd, SV2_WINMODE, &winmode);
	ret |= sensor_write(sd, SV2_WINMODE, winmode | SV2_WINMODE_CROP);
	ret |= sv2_write16(sd, SV2_PIX_HST, hst);
	ret |= sv2_write16(sd, SV2_PIX_HWIDTH, w);
	ret |= sv2_write16(sd, SV2_PIX_VST, vst);
	ret |= sv2_write16(sd, SV2_PIX_VWIDTH, h);
	ret |= sensor_write(sd, SV2_ADDMODE, m->binned ? 0x01 : 0x00);
#ifdef STARVIS2_IMX585
	/* imx585.c mode tables: ADBIT/MDBIT 12-bit, clamp start per binning */
	ret |= sensor_write(sd, 0x3022, 0x02);
	ret |= sensor_write(sd, 0x3023, 0x01);
	ret |= sensor_write(sd, SV2_DIG_CLP_VSTART, m->binned ? 0x02 : 0x04);
	ret |= sensor_write(sd, SV2_BIN_MODE, 0x00);
#endif
	return ret ? -EIO : 0;
}

static int sensor_reg_init(struct sensor_info *info)
{
	static const struct { u32 hz; u8 sel; } inck_tab[] = {
		{74250000, 0x00}, {37125000, 0x01}, {72000000, 0x02},
		{27000000, 0x03}, {24000000, 0x04},
	};
	static const u8 datarate[] = {0x05, 0x04, 0x03};	/* 891, 1188, 1440 */
	struct v4l2_subdev *sd = &info->sd;
	struct sensor_win_size *wsize = info->current_wins;
	const struct sv2_mode *m = sv2_mode_of(wsize);
	u8 inck_sel = 0x04;
	int i, ret;

	for (i = 0; i < ARRAY_SIZE(inck_tab); i++)
		if (inck_tab[i].hz == inck)
			inck_sel = inck_tab[i].sel;

	sensor_write(sd, SV2_STANDBY, 0x01);
	ret = sv2_write_table(sd, starvis2_common_regs,
			      ARRAY_SIZE(starvis2_common_regs), "common");
	if (ret < 0)
		return ret;
	ret = sensor_write(sd, SV2_INCK_SEL, inck_sel);
	ret |= sv2_write16(sd, SV2_BLKLEVEL, black_level);
	ret |= sensor_write(sd, SV2_DATARATE_SEL, datarate[sv2_rate_index()]);
	ret |= sensor_write(sd, SV2_LANEMODE, 0x01);		/* 2 lanes */
	/* internal sync leader: XVS/XHS outputs (Will's SYNC_INT_LEADER) */
	ret |= sensor_write(sd, SV2_EXTMODE, 0x00);
	ret |= sensor_write(sd, SV2_XXS_DRV, 0x00);
	ret |= sensor_write(sd, SV2_XXS_OUTSEL, 0x0a);
	ret |= sensor_write(sd, SV2_FDG_SEL0, hcg_mode ? 0x01 : 0x00);
	ret |= sv2_write_window(sd, m);
	ret |= sensor_write(sd, SV2_DIGITAL_CLAMP, 0x00);
	if (ret)
		return -EIO;

	info->width = wsize->width;
	info->height = wsize->height;
	sv2_base_vts = wsize->vts;
	sensor_s_exp(sd, info->exp ? info->exp :
		     ((wsize->vts - SV2_SHR_MIN) * wsize->hts / SV2_HMAX_NOMINAL) << 4);
	sv2_write_gain_reg(sd, sv2_gain_reg);

	sensor_write(sd, SV2_XMSTA, 0x00);
	sensor_write(sd, SV2_STANDBY, 0x00);
	msleep(25);	/* Will's STREAM_DELAY */

	sensor_print("s_fmt %ux%u%s, hmax %u, vmax %u, %u Mbit/s, inck %u\n",
		     wsize->width, wsize->height, m->binned ? " binned" : "",
		     sv2_hmax, sv2_vts, link_mbps, inck);
	return 0;
}

static int sensor_s_stream(struct v4l2_subdev *sd, int enable)
{
	struct sensor_info *info = to_state(sd);

	if (!enable) {
		sensor_write(sd, SV2_STANDBY, 0x01);
		sensor_write(sd, SV2_XMSTA, 0x01);
		sv2_streaming = false;
		return 0;
	}
	sv2_streaming = true;
	return sensor_reg_init(info);
}

static int sensor_g_mbus_config(struct v4l2_subdev *sd, unsigned int pad,
				struct v4l2_mbus_config *cfg)
{
	cfg->type = V4L2_MBUS_CSI2_DPHY;
	cfg->bus.mipi_csi2.num_data_lanes = 0 | V4L2_MBUS_CSI2_2_LANE | V4L2_MBUS_CSI2_CHANNEL_0;
	return 0;
}

/* ------------------------------------------------------------------------
 * Controls (VOLATILE | EXECUTE_ON_WRITE: see imx327_mipi.c)
 */
static int sensor_g_ctrl(struct v4l2_ctrl *ctrl)
{
	struct sensor_info *info = container_of(ctrl->handler, struct sensor_info, handler);
	struct v4l2_subdev *sd = &info->sd;

	switch (ctrl->id) {
	case V4L2_CID_GAIN:
		return sensor_g_gain(sd, &ctrl->val);
	case V4L2_CID_EXPOSURE:
		return sensor_g_exp(sd, &ctrl->val);
	case V4L2_CID_ANALOGUE_GAIN:
		ctrl->val = sv2_gain_reg;
		return 0;
	}
	return -EINVAL;
}

static int sensor_s_ctrl(struct v4l2_ctrl *ctrl)
{
	struct sensor_info *info = container_of(ctrl->handler, struct sensor_info, handler);
	struct v4l2_subdev *sd = &info->sd;

	switch (ctrl->id) {
	case V4L2_CID_GAIN:
		return sensor_s_gain(sd, ctrl->val);
	case V4L2_CID_EXPOSURE:
		return sensor_s_exp(sd, ctrl->val);
	case V4L2_CID_ANALOGUE_GAIN:
		return sensor_s_analogue_gain(sd, ctrl->val);
	}
	return -EINVAL;
}

static const struct v4l2_ctrl_ops sensor_ctrl_ops = {
	.g_volatile_ctrl = sensor_g_ctrl,
	.s_ctrl = sensor_s_ctrl,
};

static const struct v4l2_subdev_core_ops sensor_core_ops = {
	.reset = sensor_reset,
	.init = sensor_init,
	.s_power = sensor_power,
	.ioctl = sensor_ioctl,
#if IS_ENABLED(CONFIG_COMPAT)
	.compat_ioctl32 = sensor_compat_ioctl32,
#endif
};

static const struct v4l2_subdev_video_ops sensor_video_ops = {
	.s_stream = sensor_s_stream,
};

static const struct v4l2_subdev_pad_ops sensor_pad_ops = {
	.enum_mbus_code = sensor_enum_mbus_code,
	.enum_frame_size = sensor_enum_frame_size,
	.enum_frame_interval = sensor_enum_frame_interval,
	.get_fmt = sensor_get_fmt,
	.set_fmt = sensor_set_fmt,
	.get_mbus_config = sensor_g_mbus_config,
};

static const struct v4l2_subdev_ops sensor_ops = {
	.core = &sensor_core_ops,
	.video = &sensor_video_ops,
	.pad = &sensor_pad_ops,
};

static struct cci_driver cci_drv = {
	.name = SENSOR_NAME,
	.addr_width = CCI_BITS_16,
	.data_width = CCI_BITS_8,
};

static int sensor_init_controls(struct v4l2_subdev *sd, const struct v4l2_ctrl_ops *ops)
{
	struct sensor_info *info = to_state(sd);
	struct v4l2_ctrl_handler *handler = &info->handler;
	struct v4l2_ctrl *ctrl;
	int ret = 0;

	v4l2_ctrl_handler_init(handler, 3);
	ctrl = v4l2_ctrl_new_std(handler, ops, V4L2_CID_EXPOSURE, SV2_EXP_MIN << 4,
				 SV2_EXP_LINES_MAX << 4, 1, 1000 << 4);
	if (ctrl)
		ctrl->flags |= V4L2_CTRL_FLAG_VOLATILE | V4L2_CTRL_FLAG_EXECUTE_ON_WRITE;
	ctrl = v4l2_ctrl_new_std(handler, ops, V4L2_CID_GAIN, 1 << 4, SV2_GAIN_Q4_MAX, 1, 1 << 4);
	if (ctrl)
		ctrl->flags |= V4L2_CTRL_FLAG_VOLATILE | V4L2_CTRL_FLAG_EXECUTE_ON_WRITE;
	ctrl = v4l2_ctrl_new_std(handler, ops, V4L2_CID_ANALOGUE_GAIN, 0, SV2_GAIN_REG_MAX, 1, 0);
	if (ctrl)
		ctrl->flags |= V4L2_CTRL_FLAG_VOLATILE | V4L2_CTRL_FLAG_EXECUTE_ON_WRITE;
	if (handler->error) {
		ret = handler->error;
		v4l2_ctrl_handler_free(handler);
	}
	sd->ctrl_handler = handler;
	return ret;
}

/* ------------------------------------------------------------------------
 * I2C driver
 */
static int sensor_probe(struct i2c_client *client)
{
	struct v4l2_subdev *sd;
	struct sensor_info *info;

	info = kzalloc(sizeof(*info), GFP_KERNEL);
	if (!info)
		return -ENOMEM;
	sv2_update_timing();
	sd = &info->sd;
	cci_dev_probe_helper(sd, client, &sensor_ops, &cci_drv);
	sensor_init_controls(sd, &sensor_ctrl_ops);
	mutex_init(&info->lock);

	info->fmt = &sensor_formats[0];
	info->fmt_pt = &sensor_formats[0];
	info->win_pt = &sensor_win_sizes[0];
	info->fmt_num = N_FMTS;
	info->win_size_num = N_WIN_SIZES;
	info->sensor_field = V4L2_FIELD_NONE;
	info->af_first_flag = 1;
	info->exp = 0;
	info->gain = 16;

	sv2_base_vts = sensor_win_sizes[0].vts;
	sv2_vts = sv2_base_vts;
	sv2_hmax = sensor_win_sizes[0].hts;
	sv2_gain_reg = 0;
	return 0;
}

static void sensor_remove(struct i2c_client *client)
{
	struct v4l2_subdev *sd = cci_dev_remove_helper(client, &cci_drv);

	kfree(to_state(sd));
}

static const struct i2c_device_id sensor_id[] = {
	{SENSOR_NAME, 0},
	{}
};
MODULE_DEVICE_TABLE(i2c, sensor_id);

static struct i2c_driver sensor_driver = {
	.driver = {
		.owner = THIS_MODULE,
		.name = SENSOR_NAME,
	},
	.probe = sensor_probe,
	.remove = sensor_remove,
	.id_table = sensor_id,
};

static __init int init_sensor(void)
{
	sv2_update_timing();
	return cci_dev_init_helper(&sensor_driver);
}

static __exit void exit_sensor(void)
{
	cci_dev_exit_helper(&sensor_driver);
}

VIN_INIT_DRIVERS(init_sensor);
module_exit(exit_sensor);
