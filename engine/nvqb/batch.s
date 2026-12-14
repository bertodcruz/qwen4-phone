nvq2_rows_batch:                        // @nvq2_rows_batch
	.cfi_startproc
// %bb.0:
	stp	d15, d14, [sp, #-160]!          // 16-byte Folded Spill
	.cfi_def_cfa_offset 160
	stp	d13, d12, [sp, #16]             // 16-byte Folded Spill
	stp	d11, d10, [sp, #32]             // 16-byte Folded Spill
	stp	d9, d8, [sp, #48]               // 16-byte Folded Spill
	stp	x29, x30, [sp, #64]             // 16-byte Folded Spill
	stp	x28, x27, [sp, #80]             // 16-byte Folded Spill
	stp	x26, x25, [sp, #96]             // 16-byte Folded Spill
	stp	x24, x23, [sp, #112]            // 16-byte Folded Spill
	stp	x22, x21, [sp, #128]            // 16-byte Folded Spill
	stp	x20, x19, [sp, #144]            // 16-byte Folded Spill
	add	x29, sp, #64
	.cfi_def_cfa w29, 96
	.cfi_offset w19, -8
	.cfi_offset w20, -16
	.cfi_offset w21, -24
	.cfi_offset w22, -32
	.cfi_offset w23, -40
	.cfi_offset w24, -48
	.cfi_offset w25, -56
	.cfi_offset w26, -64
	.cfi_offset w27, -72
	.cfi_offset w28, -80
	.cfi_offset w30, -88
	.cfi_offset w29, -96
	.cfi_offset b8, -104
	.cfi_offset b9, -112
	.cfi_offset b10, -120
	.cfi_offset b11, -128
	.cfi_offset b12, -136
	.cfi_offset b13, -144
	.cfi_offset b14, -152
	.cfi_offset b15, -160
	sub	sp, sp, #912
	mov	w20, w5
	mov	w27, w4
	mov	w21, w3
	mov	x24, x2
	mov	x22, x1
	tst	w4, #0x3
	mov	x25, x0
                                        // kill: def $s0 killed $s0 def $q0
	str	q0, [sp, #272]                  // 16-byte Folded Spill
	b.eq	.LBB0_3
// %bb.1:
	cmp	w20, w27
	b.le	.LBB0_36
.LBB0_2:                                // =>This Inner Loop Header: Depth=1
	mov	x0, x25
	mov	x1, x22
	mov	x2, x24
	mov	w3, w21
	mov	w4, w27
                                        // kill: def $s0 killed $s0 killed $q0
	bl	nvqb_row_scalar
	ldr	q0, [sp, #272]                  // 16-byte Folded Reload
	add	w27, w27, #1
	cmp	w20, w27
	b.ne	.LBB0_2
	b	.LBB0_36
.LBB0_3:
	adrp	x8, nvqb_lane_min
	ldr	w10, [x22, #8]
	mov	w9, #17                         // =0x11
	ldrb	w8, [x8, :lo12:nvqb_lane_min]
	sub	w19, w20, w27
	cmp	w8, #0
	mov	w8, #3                          // =0x3
	csel	w8, w9, w8, ne
	and	w9, w19, #0xfffffffc
	cmp	w10, w8
	add	w23, w9, w27
	b.ge	.LBB0_6
// %bb.4:
	cmp	w10, #1
	b.ne	.LBB0_8
// %bb.5:
	mov	x0, x25
	mov	x1, x22
	mov	x2, x24
	mov	w3, w27
	mov	w4, w23
                                        // kill: def $s0 killed $s0 killed $q0
	bl	nvqb_rq1
	b	.LBB0_7
.LBB0_6:
	mov	x0, x25
	mov	x1, x22
	mov	x2, x24
	mov	w3, w21
	mov	w4, w27
	mov	w5, w23
                                        // kill: def $s0 killed $s0 killed $q0
	bl	nvqb_lane
.LBB0_7:
	ldr	q0, [sp, #272]                  // 16-byte Folded Reload
	b	.LBB0_35
.LBB0_8:
	add	x0, sp, #360
	mov	x1, x22
	mov	w2, #544                        // =0x220
	stp	x23, x10, [sp, #136]            // 16-byte Folded Spill
	stp	x22, x21, [sp, #16]             // 16-byte Folded Spill
	str	w20, [sp, #12]                  // 4-byte Folded Spill
	bl	memcpy
	ldr	x11, [sp, #144]                 // 8-byte Folded Reload
	ldr	q0, [sp, #272]                  // 16-byte Folded Reload
	cmp	w11, #1
	b.lt	.LBB0_33
// %bb.9:
	ldr	x8, [sp, #24]                   // 8-byte Folded Reload
	cmp	w19, #3
	sxtw	x10, w8
	b.le	.LBB0_26
// %bb.10:
	ldr	x8, [sp, #16]                   // 8-byte Folded Reload
	sxtw	x9, w27
	movi	v5.16b, #15
	ldr	x28, [sp, #632]
	ldr	x20, [sp, #640]
	lsl	x23, x10, #2
	add	x13, x8, #144
	add	x14, x8, #272
	ldr	x8, [sp, #136]                  // 8-byte Folded Reload
	add	x16, x24, x9, lsl #2
	mov	x12, xzr
	stp	x25, x24, [sp, #120]            // 16-byte Folded Spill
	sxtw	x22, w8
	ldr	x8, [sp, #504]
	stp	x10, x27, [sp, #104]            // 16-byte Folded Spill
	str	x13, [sp, #96]                  // 8-byte Folded Spill
	stp	x9, x8, [sp, #64]               // 16-byte Folded Spill
	ldr	x8, [sp, #512]
	stp	x23, x22, [sp, #168]            // 16-byte Folded Spill
	str	x8, [sp, #56]                   // 8-byte Folded Spill
	lsl	x8, x10, #3
	stp	x8, x14, [sp, #80]              // 16-byte Folded Spill
	add	x8, x9, #1
	str	x8, [sp, #48]                   // 8-byte Folded Spill
	add	x8, x9, #2
	str	x8, [sp, #40]                   // 8-byte Folded Spill
	add	x8, x9, #3
	str	x8, [sp, #32]                   // 8-byte Folded Spill
	b	.LBB0_13
.LBB0_11:                               //   in Loop: Header=BB0_13 Depth=1
	add	x1, sp, #360
	mov	x0, x25
	mov	w3, w27
	ldr	x4, [sp, #136]                  // 8-byte Folded Reload
                                        // kill: def $s0 killed $s0 killed $q0
                                        // kill: def $w4 killed $w4 killed $x4
	bl	nvqb_rq1
	ldr	q0, [sp, #272]                  // 16-byte Folded Reload
	movi	v5.16b, #15
.LBB0_12:                               //   in Loop: Header=BB0_13 Depth=1
	ldp	x16, x12, [sp, #152]            // 16-byte Folded Reload
	ldr	x11, [sp, #144]                 // 8-byte Folded Reload
	ldp	x8, x14, [sp, #80]              // 16-byte Folded Reload
	ldr	x13, [sp, #96]                  // 8-byte Folded Reload
	ldp	x25, x24, [sp, #120]            // 16-byte Folded Reload
	add	x12, x12, #2
	ldp	x10, x27, [sp, #104]            // 16-byte Folded Reload
	cmp	w11, w12
	add	x16, x16, x8
	b.le	.LBB0_33
.LBB0_13:                               // =>This Loop Header: Depth=1
                                        //     Child Loop BB0_25 Depth 2
                                        //     Child Loop BB0_19 Depth 2
                                        //       Child Loop BB0_20 Depth 3
                                        //         Child Loop BB0_21 Depth 4
	subs	x8, x11, x12
	b.ls	.LBB0_16
// %bb.14:                              //   in Loop: Header=BB0_13 Depth=1
	ldr	x15, [x13, x12, lsl #3]
	ldr	x28, [x14, x12, lsl #3]
	orr	x9, x12, #0x1
	cmp	x9, x11
	str	x15, [sp, #72]                  // 8-byte Folded Spill
	str	x15, [sp, #504]
	str	x28, [sp, #632]
	b.hs	.LBB0_16
// %bb.15:                              //   in Loop: Header=BB0_13 Depth=1
	ldr	x11, [x13, x9, lsl #3]
	ldr	x20, [x14, x9, lsl #3]
	str	x11, [sp, #56]                  // 8-byte Folded Spill
	str	x11, [sp, #512]
	str	x20, [sp, #640]
.LBB0_16:                               //   in Loop: Header=BB0_13 Depth=1
	mul	x9, x12, x10
	cmp	w8, #2
	mov	w10, #2                         // =0x2
	csel	w10, w8, w10, lt
	cmp	x8, #1
	stp	x16, x12, [sp, #152]            // 16-byte Folded Spill
	str	w10, [sp, #368]
	add	x2, x24, x9, lsl #2
	b.le	.LBB0_11
// %bb.17:                              //   in Loop: Header=BB0_13 Depth=1
	ldr	w9, [x25, #8]
	ldp	x8, x17, [x25, #16]
	add	w10, w9, #63
	cmp	w9, #0
	csel	w10, w10, w9, lt
	cmp	w9, #63
	lsl	x9, x17, #2
	b.le	.LBB0_24
// %bb.18:                              //   in Loop: Header=BB0_13 Depth=1
	ldp	x12, x14, [sp, #40]             // 16-byte Folded Reload
	str	x2, [sp, #216]                  // 8-byte Folded Spill
	ldp	x16, x6, [sp, #56]              // 16-byte Folded Reload
	mul	x13, x14, x17
	add	x16, x16, #32
	mul	x14, x12, x17
	ldr	x12, [sp, #32]                  // 8-byte Folded Reload
	mul	x11, x6, x17
	mul	x15, x12, x17
	add	x12, x8, #512
	stp	x12, x17, [sp, #200]            // 16-byte Folded Spill
	sbfx	x12, x10, #6, #26
	add	x10, x8, #514
	add	x25, x10, x13
	add	x26, x10, x14
	add	x24, x10, x11
	add	x3, x10, x15
	add	x10, x10, x12
	add	x19, x10, x11
	ldr	x11, [sp, #72]                  // 8-byte Folded Reload
	add	x21, x10, x13
	add	x11, x11, #32
	stp	x11, x16, [sp, #184]            // 16-byte Folded Spill
	add	x16, x10, x15
	add	x11, x10, x14
.LBB0_19:                               //   Parent Loop BB0_13 Depth=1
                                        // =>  This Loop Header: Depth=2
                                        //       Child Loop BB0_20 Depth 3
                                        //         Child Loop BB0_21 Depth 4
	ldr	x10, [sp, #200]                 // 8-byte Folded Reload
	nop
	madd	x13, x6, x17, x10
	movi	v3.2d, #0000000000000000
	movi	v4.2d, #0000000000000000
	add	x10, x17, x17
	mov	x17, x3
	mov	x7, xzr
	mov	x5, x11
	mov	x4, x16
	mov	x1, x21
	mov	x0, x19
	mov	x15, x26
	mov	x14, x25
	stp	x26, x25, [sp, #248]            // 16-byte Folded Spill
	stp	x13, x3, [sp, #232]             // 16-byte Folded Spill
	ldp	x30, x3, [sp, #184]             // 16-byte Folded Reload
	add	x10, x13, x10
	mov	x13, x24
	str	x24, [sp, #264]                 // 8-byte Folded Spill
	str	x10, [sp, #224]                 // 8-byte Folded Spill
.LBB0_20:                               //   Parent Loop BB0_13 Depth=1
                                        //     Parent Loop BB0_19 Depth=2
                                        // =>    This Loop Header: Depth=3
                                        //         Child Loop BB0_21 Depth 4
	stp	q4, q3, [sp, #288]              // 32-byte Folded Spill
	movi	v6.2d, #0000000000000000
	movi	v3.2d, #0000000000000000
	mov	x2, xzr
	mov	x22, x30
	mov	x23, x3
.LBB0_21:                               //   Parent Loop BB0_13 Depth=1
                                        //     Parent Loop BB0_19 Depth=2
                                        //       Parent Loop BB0_20 Depth=3
                                        // =>      This Inner Loop Header: Depth=4
	ldrb	w27, [x13, x2]
	ldrb	w24, [x14, x2]
	lsl	x25, x2, #4
	ldrb	w10, [x15, x2]
	movi	v16.2d, #0000000000000000
	movi	v17.2d, #0000000000000000
	lsl	x26, x27, #1
	fmov	s4, w27
	lsl	x27, x24, #1
	ldr	q1, [x0, x25]
	ldr	q0, [x1, x25]
	ldr	q7, [x5, x25]
	and	x26, x26, #0x1e0
	ldr	q18, [x4, x25]
	ldrb	w25, [x17, x2]
	and	x27, x27, #0x1e0
	add	x26, x8, x26
	and	v27.16b, v1.16b, v5.16b
	add	x27, x8, x27
	ldp	q19, q20, [x26]
	lsl	x26, x10, #1
	ldp	q21, q22, [x27]
	lsl	x27, x25, #1
	and	v28.16b, v0.16b, v5.16b
	and	v30.16b, v7.16b, v5.16b
	and	x26, x26, #0x1e0
	and	v10.16b, v18.16b, v5.16b
	tbl	v12.16b, { v19.16b }, v27.16b
	and	x27, x27, #0x1e0
	add	x26, x8, x26
	movi	v24.2d, #0000000000000000
	add	x27, x8, x27
	ldp	q25, q31, [x26]
	ldp	q26, q23, [x27]
	tbl	v13.16b, { v21.16b }, v28.16b
	movi	v29.2d, #0000000000000000
	ldp	q9, q2, [x22, #-32]
	tbl	v14.16b, { v25.16b }, v30.16b
	stp	q1, q0, [sp, #320]              // 32-byte Folded Spill
	movi	v11.2d, #0000000000000000
	tbl	v15.16b, { v26.16b }, v10.16b
	movi	v0.2d, #0000000000000000
	movi	v1.2d, #0000000000000000
	movi	v8.2d, #0000000000000000
	sdot	v16.4s, v12.16b, v9.16b
	sdot	v17.4s, v13.16b, v9.16b
	tbl	v27.16b, { v20.16b }, v27.16b
	tbl	v28.16b, { v22.16b }, v28.16b
	tbl	v30.16b, { v31.16b }, v30.16b
	sdot	v24.4s, v14.16b, v9.16b
	ushr	v7.16b, v7.16b, #4
	ushr	v18.16b, v18.16b, #4
	sdot	v29.4s, v15.16b, v9.16b
	ldp	q5, q9, [x23, #-32]
	mov	v4.h[1], w24
	add	x2, x2, #1
	tbl	v25.16b, { v25.16b }, v7.16b
	tbl	v26.16b, { v26.16b }, v18.16b
	sdot	v16.4s, v27.16b, v2.16b
	sdot	v11.4s, v12.16b, v5.16b
	sdot	v0.4s, v13.16b, v5.16b
	sdot	v1.4s, v14.16b, v5.16b
	sdot	v8.4s, v15.16b, v5.16b
	ldp	q5, q12, [sp, #320]             // 32-byte Folded Reload
	sdot	v17.4s, v28.16b, v2.16b
	sdot	v24.4s, v30.16b, v2.16b
	mov	v4.h[2], w10
	tbl	v18.16b, { v23.16b }, v18.16b
	tbl	v7.16b, { v31.16b }, v7.16b
	cmp	x2, #4
	ushr	v5.16b, v5.16b, #4
	ushr	v12.16b, v12.16b, #4
	sdot	v11.4s, v27.16b, v9.16b
	sdot	v0.4s, v28.16b, v9.16b
	sdot	v1.4s, v30.16b, v9.16b
	movi	v27.4h, #15
	mov	v4.h[3], w25
	movi	v28.4h, #1
	tbl	v19.16b, { v19.16b }, v5.16b
	tbl	v5.16b, { v20.16b }, v5.16b
	tbl	v20.16b, { v23.16b }, v10.16b
	tbl	v21.16b, { v21.16b }, v12.16b
	tbl	v22.16b, { v22.16b }, v12.16b
	and	v4.8b, v4.8b, v27.8b
	sdot	v29.4s, v20.16b, v2.16b
	sdot	v8.4s, v20.16b, v9.16b
	ldp	q2, q20, [x22], #64
	sdot	v16.4s, v19.16b, v2.16b
	sdot	v17.4s, v21.16b, v2.16b
	sdot	v24.4s, v25.16b, v2.16b
	sdot	v29.4s, v26.16b, v2.16b
	ldp	q23, q2, [x23], #64
	sdot	v16.4s, v5.16b, v20.16b
	sdot	v17.4s, v22.16b, v20.16b
	sdot	v24.4s, v7.16b, v20.16b
	sdot	v11.4s, v19.16b, v23.16b
	sdot	v0.4s, v21.16b, v23.16b
	sdot	v1.4s, v25.16b, v23.16b
	sdot	v8.4s, v26.16b, v23.16b
	sdot	v29.4s, v18.16b, v20.16b
	sdot	v11.4s, v5.16b, v2.16b
	sdot	v0.4s, v22.16b, v2.16b
	sdot	v1.4s, v7.16b, v2.16b
	sdot	v8.4s, v18.16b, v2.16b
	add	v2.4h, v4.4h, v28.4h
	addp	v4.4s, v16.4s, v17.4s
	addp	v5.4s, v24.4s, v29.4s
	addp	v0.4s, v11.4s, v0.4s
	ushll	v2.4s, v2.4h, #0
	addp	v1.4s, v1.4s, v8.4s
	addp	v4.4s, v4.4s, v5.4s
	movi	v5.16b, #15
	addp	v0.4s, v0.4s, v1.4s
	mla	v3.4s, v4.4s, v2.4s
	mla	v6.4s, v0.4s, v2.4s
	b.ne	.LBB0_21
// %bb.22:                              //   in Loop: Header=BB0_20 Depth=3
	scvtf	v0.4s, v3.4s
	scvtf	v1.4s, v6.4s
	ldr	s2, [x28, x7]
	ldr	q4, [sp, #288]                  // 16-byte Folded Reload
	ldr	s3, [x20, x7]
	add	x7, x7, #4
	add	x13, x13, #4
	add	x14, x14, #4
	add	x15, x15, #4
	add	x3, x3, #256
	add	x17, x17, #4
	add	x0, x0, #64
	fmla	v4.4s, v0.4s, v2.s[0]
	ldr	q0, [sp, #304]                  // 16-byte Folded Reload
	add	x1, x1, #64
	cmp	x7, x12
	add	x30, x30, #256
	add	x4, x4, #64
	fmla	v0.4s, v1.4s, v3.s[0]
	add	x5, x5, #64
	mov	v3.16b, v0.16b
	b.lt	.LBB0_20
// %bb.23:                              //   in Loop: Header=BB0_19 Depth=2
	ldr	x10, [sp, #232]                 // 8-byte Folded Reload
	ldp	x17, x2, [sp, #208]             // 16-byte Folded Reload
	add	x19, x19, x9
	add	x21, x21, x9
	add	x16, x16, x9
	ldr	h0, [x10]
	add	x11, x11, x9
	add	x10, x10, x17
	ld1	{ v0.h }[1], [x10]
	ldr	x10, [sp, #224]                 // 8-byte Folded Reload
	ld1	{ v0.h }[2], [x10], x17
	ldp	x25, x24, [sp, #256]            // 16-byte Folded Reload
	ldp	x3, x26, [sp, #240]             // 16-byte Folded Reload
	ld1	{ v0.h }[3], [x10]
	ldp	x23, x22, [sp, #168]            // 16-byte Folded Reload
	add	x10, x2, x6, lsl #2
	add	x6, x6, #4
	add	x24, x24, x9
	add	x25, x25, x9
	add	x26, x26, x9
	add	x3, x3, x9
	fcvtl	v1.4s, v0.4h
	ldr	q0, [sp, #272]                  // 16-byte Folded Reload
	cmp	x6, x22
	fmul	v2.4s, v1.4s, v0.s[0]
	fmul	v1.4s, v4.4s, v2.4s
	fmul	v2.4s, v3.4s, v2.4s
	str	q1, [x10]
	str	q2, [x10, x23]
	b.lt	.LBB0_19
	b	.LBB0_12
.LBB0_24:                               //   in Loop: Header=BB0_13 Depth=1
	ldp	x12, x11, [sp, #40]             // 16-byte Folded Reload
	mov	x13, #512                       // =0x200
	ldr	x15, [sp, #64]                  // 8-byte Folded Reload
	ldr	x14, [sp, #32]                  // 8-byte Folded Reload
	nop
	madd	x10, x15, x17, x13
	madd	x11, x11, x17, x13
	madd	x12, x12, x17, x13
	madd	x13, x14, x17, x13
	mov	x14, x16
.LBB0_25:                               //   Parent Loop BB0_13 Depth=1
                                        // =>  This Inner Loop Header: Depth=2
	ldr	h1, [x8, x10]
	add	x16, x8, x11
	movi	v2.2d, #0000000000000000
	add	x15, x15, #4
	ld1	{ v1.h }[1], [x16]
	add	x16, x8, x12
	cmp	x15, x22
	ld1	{ v1.h }[2], [x16]
	add	x16, x8, x13
	add	x8, x8, x9
	ld1	{ v1.h }[3], [x16]
	fcvtl	v1.4s, v1.4h
	fmul	v1.4s, v1.4s, v0.s[0]
	fmul	v1.4s, v1.4s, v2.4s
	str	q1, [x14]
	str	q1, [x14, x23]
	add	x14, x14, #16
	b.lt	.LBB0_25
	b	.LBB0_12
.LBB0_26:
	ldr	x8, [sp, #16]                   // 8-byte Folded Reload
	lsl	x20, x10, #3
	mov	x19, xzr
	mov	w22, #2                         // =0x2
	mov	x23, x11
	mov	x26, x24
	add	x21, x8, #280
	b	.LBB0_28
.LBB0_27:                               //   in Loop: Header=BB0_28 Depth=1
	add	x19, x19, #2
	add	x26, x26, x20
	sub	x23, x23, #2
	cmp	w11, w19
	add	x21, x21, #16
	b.le	.LBB0_33
.LBB0_28:                               // =>This Inner Loop Header: Depth=1
	cmp	x19, x11
	b.hs	.LBB0_31
// %bb.29:                              //   in Loop: Header=BB0_28 Depth=1
	ldur	x8, [x21, #-136]
	ldur	x9, [x21, #-8]
	add	x10, x19, #1
	cmp	x10, x11
	str	x8, [sp, #504]
	str	x9, [sp, #632]
	b.hs	.LBB0_31
// %bb.30:                              //   in Loop: Header=BB0_28 Depth=1
	ldur	x8, [x21, #-128]
	ldr	x9, [x21]
	str	x8, [sp, #512]
	str	x9, [sp, #640]
.LBB0_31:                               //   in Loop: Header=BB0_28 Depth=1
	cmp	w23, #2
	csel	w8, w23, w22, lt
	cmp	x23, #1
	str	w8, [sp, #368]
	b.gt	.LBB0_27
// %bb.32:                              //   in Loop: Header=BB0_28 Depth=1
	add	x1, sp, #360
	mov	x0, x25
	mov	x2, x26
	mov	w3, w27
	ldr	x4, [sp, #136]                  // 8-byte Folded Reload
                                        // kill: def $s0 killed $s0 killed $q0
                                        // kill: def $w4 killed $w4 killed $x4
	bl	nvqb_rq1
	ldr	x11, [sp, #144]                 // 8-byte Folded Reload
	ldr	q0, [sp, #272]                  // 16-byte Folded Reload
	b	.LBB0_27
.LBB0_33:
	ldp	x22, x21, [sp, #16]             // 16-byte Folded Reload
	ldr	w20, [sp, #12]                  // 4-byte Folded Reload
	ldr	x23, [sp, #136]                 // 8-byte Folded Reload
	b	.LBB0_35
.LBB0_34:                               //   in Loop: Header=BB0_35 Depth=1
	mov	x0, x25
	mov	x1, x22
	mov	x2, x24
	mov	w3, w21
	mov	w4, w23
                                        // kill: def $s0 killed $s0 killed $q0
	bl	nvqb_row_scalar
	ldr	q0, [sp, #272]                  // 16-byte Folded Reload
	add	w23, w23, #1
.LBB0_35:                               // =>This Inner Loop Header: Depth=1
	cmp	w23, w20
	b.lt	.LBB0_34
.LBB0_36:
	add	sp, sp, #912
	.cfi_def_cfa wsp, 160
	ldp	x20, x19, [sp, #144]            // 16-byte Folded Reload
	ldp	x22, x21, [sp, #128]            // 16-byte Folded Reload
	ldp	x24, x23, [sp, #112]            // 16-byte Folded Reload
	ldp	x26, x25, [sp, #96]             // 16-byte Folded Reload
	ldp	x28, x27, [sp, #80]             // 16-byte Folded Reload
	ldp	x29, x30, [sp, #64]             // 16-byte Folded Reload
	ldp	d9, d8, [sp, #48]               // 16-byte Folded Reload
	ldp	d11, d10, [sp, #32]             // 16-byte Folded Reload
	ldp	d13, d12, [sp, #16]             // 16-byte Folded Reload
	ldp	d15, d14, [sp], #160            // 16-byte Folded Reload
	.cfi_def_cfa_offset 0
	.cfi_restore w19
	.cfi_restore w20
	.cfi_restore w21
	.cfi_restore w22
	.cfi_restore w23
	.cfi_restore w24
	.cfi_restore w25
	.cfi_restore w26
	.cfi_restore w27
	.cfi_restore w28
	.cfi_restore w30
	.cfi_restore w29
	.cfi_restore b8
	.cfi_restore b9
	.cfi_restore b10
	.cfi_restore b11
	.cfi_restore b12
	.cfi_restore b13
	.cfi_restore b14
	.cfi_restore b15
	ret
.Lfunc_end0:
	.size	nvq2_rows_batch, .Lfunc_end0-nvq2_rows_batch
	.cfi_endproc
                                        // -- End function
	.p2align	2                               // -- Begin function nvqb_row_scalar
	.type	nvqb_row_scalar,@function
nvqb_row_scalar:                        // @nvqb_row_scalar
