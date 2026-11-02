/*
 * aw_venc: H.264 on the Allwinner A733 hardware encoder (Cedarc, VE2), for
 * the night videos of minicam (allsky_app._AsyncWriter, codec "h264_hw").
 *
 *   stdin  : NV12 frames, tightly packed (width x height Y, then UV)
 *   stdout : H.264 Annex-B (SPS/PPS first), muxed by ffmpeg -c copy
 *   stderr : diagnostics (the vendor library prints to stdout: redirected)
 *
 * Fixed QP (AW_FIXQP), High profile, CABAC, no P-skip and no surveillance
 * "product" tuning: the vendor demo's defaults freeze a still night sky into
 * blocks after the second frame.
 *
 * Needs libcedarc-dev-2.0.0-arm64 (the 3.0.0 library cannot create the
 * encoder on the A733) and read/write access to /dev/cedar_dev* and
 * /dev/dma_heap/system.
 *
 * The call sequence follows aw-h264-encoder.c of A733-Cedarc
 * (https://github.com/mashiqi/A733-Cedarc), MIT License,
 * Copyright (c) 2026 mashiqi.
 */
#define _POSIX_C_SOURCE 200809L

#include <errno.h>
#include <getopt.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "memoryAdapter.h"
#include "sc_interface.h"
#include "vencoder.h"

#define NAME "aw_venc"

typedef struct {
	unsigned width, height, fps, gop, vbv;
	int qp_i, qp_p, pskip, product;
} Options;

static volatile sig_atomic_t g_stop;

static void on_signal(int s)
{
	(void)s;
	g_stop = 1;
}

static unsigned align16(unsigned v)
{
	return (v + 15u) & ~15u;
}

static int write_all(int fd, const void *p, size_t n)
{
	const unsigned char *b = p;
	while (n > 0) {
		ssize_t w = write(fd, b, n);
		if (w < 0) {
			if (errno == EINTR)
				continue;
			return -1;
		}
		b += w;
		n -= (size_t)w;
	}
	return 0;
}

/* 1: full read, 0: EOF before any byte, -1: error or truncated */
static int read_all(int fd, void *p, size_t n, int started)
{
	unsigned char *b = p;
	size_t got = 0;
	while (got < n) {
		ssize_t r = read(fd, b + got, n - got);
		if (r < 0) {
			if (errno == EINTR)
				continue;
			return -1;
		}
		if (r == 0)
			return (got == 0 && !started) ? 0 : -1;
		got += (size_t)r;
	}
	return 1;
}

/* rows of `width` bytes into a buffer of stride `stride` */
static int read_plane(unsigned char *dst, unsigned width, unsigned rows, unsigned stride, int started)
{
	for (unsigned y = 0; y < rows; y++) {
		int r = read_all(STDIN_FILENO, dst + (size_t)y * stride, width, started || y > 0);
		if (r != 1)
			return r;
	}
	return 1;
}

static void usage(void)
{
	fprintf(stderr, "usage: " NAME " --width W --height H [--fps 25] [--qp 22] [--qp-p QP]\n"
			"        [--gop 25] [--vbv 16777216] [--pskip -1|0|1] [--product -1|N] < nv12 > h264\n");
}

static int parse(int argc, char **argv, Options *o)
{
	static const struct option lo[] = {
		{"width", 1, 0, 'w'}, {"height", 1, 0, 'h'}, {"fps", 1, 0, 'f'}, {"qp", 1, 0, 'q'},
		{"qp-p", 1, 0, 'p'},  {"gop", 1, 0, 'g'},    {"vbv", 1, 0, 'v'}, {"pskip", 1, 0, 's'},
		{"product", 1, 0, 'c'}, {0, 0, 0, 0}};
	*o = (Options){0, 0, 25, 25, 16u << 20, 22, -1, 0, -1};
	int c;
	while ((c = getopt_long(argc, argv, "", lo, NULL)) != -1) {
		long v = strtol(optarg, NULL, 10);
		switch (c) {
		case 'w': o->width = (unsigned)v; break;
		case 'h': o->height = (unsigned)v; break;
		case 'f': o->fps = (unsigned)v; break;
		case 'q': o->qp_i = (int)v; break;
		case 'p': o->qp_p = (int)v; break;
		case 'g': o->gop = (unsigned)v; break;
		case 'v': o->vbv = (unsigned)v; break;
		case 's': o->pskip = (int)v; break;
		case 'c': o->product = (int)v; break;
		default: return -1;
		}
	}
	if (o->qp_p < 0)
		o->qp_p = o->qp_i;
	if (o->width < 16 || o->height < 16 || (o->width & 1) || (o->height & 1) || o->fps == 0 ||
	    o->qp_i < 1 || o->qp_i > 51 || o->qp_p < 1 || o->qp_p > 51 || o->gop == 0)
		return -1;
	return 0;
}

int main(int argc, char **argv)
{
	Options o;
	if (parse(argc, argv, &o) != 0) {
		usage();
		return 2;
	}
	struct sigaction sa;
	memset(&sa, 0, sizeof sa);
	sa.sa_handler = on_signal;
	sigaction(SIGINT, &sa, NULL);
	sigaction(SIGTERM, &sa, NULL);
	signal(SIGPIPE, SIG_IGN);

	/* the bitstream keeps the caller's stdout; vendor logs go to stderr */
	int out = dup(STDOUT_FILENO);
	if (out < 0 || dup2(STDERR_FILENO, STDOUT_FILENO) < 0) {
		fprintf(stderr, NAME ": stdout: %s\n", strerror(errno));
		return 1;
	}
	setvbuf(stdout, NULL, _IONBF, 0);

	const unsigned sw = align16(o.width), sh = align16(o.height);
	int status = 1, mem_open = 0, bufs = 0;
	unsigned long long frames = 0;
	VideoEncoder *enc = NULL;
	struct ScMemOpsS *mem = MemAdapterGetOpsS();
	if (mem == NULL || CdcMemOpen(mem) != 0) {
		fprintf(stderr, NAME ": memory adapter\n");
		goto done;
	}
	mem_open = 1;
	enc = VideoEncCreate(VENC_CODEC_H264);
	if (enc == NULL) {
		fprintf(stderr, NAME ": VideoEncCreate failed (libcedarc 2.0.0? /dev/cedar_dev_ve2?)\n");
		goto done;
	}

	VencH264Param hp;
	memset(&hp, 0, sizeof hp);
	hp.sProfileLevel.nProfile = VENC_H264ProfileHigh;
	hp.sProfileLevel.nLevel = VENC_H264Level51;
	hp.bEntropyCodingCABAC = 1;
	hp.sQPRange.nMinqp = o.qp_i < o.qp_p ? o.qp_i : o.qp_p;
	hp.sQPRange.nMaxqp = o.qp_i > o.qp_p ? o.qp_i : o.qp_p;
	hp.sQPRange.nMinPqp = o.qp_p;
	hp.sQPRange.nMaxPqp = o.qp_p;
	hp.sQPRange.nQpInit = o.qp_i;
	hp.nFramerate = (int)o.fps;
	hp.nSrcFramerate = (int)o.fps;
	hp.nBitrate = 200 * 1000 * 1000;	/* unused in AW_FIXQP */
	hp.nMaxKeyInterval = (int)o.gop;
	hp.nCodingMode = VENC_FRAME_CODING;
	hp.sRcParam.eRcMode = AW_FIXQP;
	hp.sRcParam.sFixQp.bEnable = 1;
	hp.sRcParam.sFixQp.nIQp = o.qp_i;
	hp.sRcParam.sFixQp.nPQp = o.qp_p;
	VencFixQP fq = {1, o.qp_i, o.qp_p};
	int zero = 0;
	unsigned vbv = o.vbv;
	if (VideoEncSetParameter(enc, VENC_IndexParamH264Param, &hp) != 0 ||
	    VideoEncSetParameter(enc, VENC_IndexParamH264FixQP, &fq) != 0 ||
	    VideoEncSetParameter(enc, VENC_IndexParamIfilter, &zero) != 0 ||
	    VideoEncSetParameter(enc, VENC_IndexParamSetVbvSize, &vbv) != 0) {
		fprintf(stderr, NAME ": encoder parameters refused\n");
		goto done;
	}
	if (o.pskip >= 0) {
		unsigned ps = (unsigned)o.pskip;
		if (VideoEncSetParameter(enc, VENC_IndexParamSetPSkip, &ps) != 0)
			fprintf(stderr, NAME ": P-skip setting refused\n");
	}
	if (o.product >= 0) {
		VencProductModeInfo pm;
		memset(&pm, 0, sizeof pm);
		pm.eProductMode = (eVencProductMode)o.product;
		pm.nDstWidth = (int)o.width;
		pm.nDstHeight = (int)o.height;
		if (VideoEncSetParameter(enc, VENC_IndexParamProductCase, &pm) != 0)
			fprintf(stderr, NAME ": product case refused\n");
	}

	VencBaseConfig bc;
	memset(&bc, 0, sizeof bc);
	bc.nInputWidth = o.width;
	bc.nInputHeight = o.height;
	bc.nDstWidth = o.width;
	bc.nDstHeight = o.height;
	bc.nStride = sw;
	bc.eInputFormat = VENC_PIXEL_YUV420SP;
	bc.memops = mem;
	if (VideoEncInit(enc, &bc) != 0) {
		fprintf(stderr, NAME ": VideoEncInit failed\n");
		goto done;
	}
	VencAllocateBufferParam ab;
	memset(&ab, 0, sizeof ab);
	ab.nBufferNum = 1;
	ab.nSizeY = sw * sh;
	ab.nSizeC = ab.nSizeY / 2u;
	if (AllocInputBuffer(enc, &ab) != 0) {
		fprintf(stderr, NAME ": AllocInputBuffer failed\n");
		goto done;
	}
	bufs = 1;

	VencHeaderData hd;
	memset(&hd, 0, sizeof hd);
	if (VideoEncGetParameter(enc, VENC_IndexParamH264SPSPPS, &hd) != 0 || hd.pBuffer == NULL ||
	    write_all(out, hd.pBuffer, hd.nLength) != 0) {
		fprintf(stderr, NAME ": SPS/PPS\n");
		goto done;
	}
	fprintf(stderr, NAME ": %ux%u %u fps, QP I %d P %d, GOP %u, P-skip %d, product %d\n", o.width,
		o.height, o.fps, o.qp_i, o.qp_p, o.gop, o.pskip, o.product);

	for (;;) {
		if (g_stop)
			break;
		VencInputBuffer in, used;
		memset(&in, 0, sizeof in);
		memset(&used, 0, sizeof used);
		if (GetOneAllocInputBuffer(enc, &in) != 0) {
			fprintf(stderr, NAME ": GetOneAllocInputBuffer failed\n");
			goto done;
		}
		int r = read_plane(in.pAddrVirY, o.width, o.height, sw, 0);
		if (r == 0) {
			ReturnOneAllocInputBuffer(enc, &in);
			break;
		}
		if (r == 1)
			r = read_plane(in.pAddrVirC, o.width, o.height / 2u, sw, 1);
		if (r != 1) {
			fprintf(stderr, NAME ": truncated NV12 frame\n");
			ReturnOneAllocInputBuffer(enc, &in);
			goto done;
		}
		if (sh > o.height) {
			memset(in.pAddrVirY + (size_t)sw * o.height, 16, (size_t)sw * (sh - o.height));
			memset(in.pAddrVirC + (size_t)sw * (o.height / 2u), 128, (size_t)sw * ((sh - o.height) / 2u));
		}
		in.nPts = (long long)(frames * 1000000ull / o.fps);
		in.nWidth = (int)o.width;
		in.nHeight = (int)o.height;
		in.nAlign = 16;
		if (FlushCacheAllocInputBuffer(enc, &in) != 0 || AddOneInputBuffer(enc, &in) != 0) {
			fprintf(stderr, NAME ": input buffer\n");
			ReturnOneAllocInputBuffer(enc, &in);
			goto done;
		}
		int e = VideoEncodeOneFrame(enc);
		if (e != VENC_RESULT_OK) {
			fprintf(stderr, NAME ": VideoEncodeOneFrame %d at frame %llu\n", e, frames);
			goto done;
		}
		if (AlreadyUsedInputBuffer(enc, &used) != 0 || ReturnOneAllocInputBuffer(enc, &used) != 0) {
			fprintf(stderr, NAME ": returning the input buffer\n");
			goto done;
		}
		VencOutputBuffer ob;
		memset(&ob, 0, sizeof ob);
		if (ValidBitstreamFrameNum(enc) <= 0 || GetOneBitstreamFrame(enc, &ob) != 0) {
			fprintf(stderr, NAME ": no bitstream for frame %llu\n", frames);
			goto done;
		}
		int w = (ob.nSize0 > 0 && write_all(out, ob.pData0, ob.nSize0) != 0) ||
			(ob.nSize1 > 0 && write_all(out, ob.pData1, ob.nSize1) != 0) ||
			(ob.nSize2 > 0 && write_all(out, ob.pData2, ob.nSize2) != 0);
		FreeOneBitStreamFrame(enc, &ob);
		if (w) {
			fprintf(stderr, NAME ": writing the bitstream: %s\n", strerror(errno));
			goto done;
		}
		frames++;
	}
	status = 0;
done:
	if (bufs)
		ReleaseAllocInputBuffer(enc);
	if (enc != NULL)
		VideoEncDestroy(enc);
	if (mem_open)
		CdcMemClose(mem);
	close(out);
	fprintf(stderr, NAME ": %llu frame(s), %s\n", frames, status == 0 ? "ok" : "error");
	return status;
}
