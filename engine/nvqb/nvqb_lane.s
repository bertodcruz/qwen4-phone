nvqb_lane:                              // @nvqb_lane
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
	sub	x9, sp, #480
	and	sp, x9, #0xffffffffffffffc0
	ldr	w13, [x1, #8]
	mov	x19, sp
	ldrsw	x16, [x0, #8]
	str	x2, [x19, #112]                 // 8-byte Folded Spill
	mov	x10, sp
                                        // kill: def $w5 killed $w5 def $x5
                                        // kill: def $w4 killed $w4 def $x4
                                        // kill: def $w3 killed $w3 def $x3
	adds	w8, w13, #3
	add	w9, w13, #6
	csel	w8, w9, w8, lt
	add	w9, w16, #63
	cmp	w16, #0
	asr	w2, w8, #2
	csel	w9, w9, w16, lt
	mul	w8, w16, w2
	lsl	w8, w8, #2
	add	x8, x8, #15
	and	x8, x8, #0x1fffffff0
	sub	x8, x10, x8
	and	x24, x8, #0xffffffffffffffc0
	mov	sp, x24
	add	w8, w16, #255
	csel	w8, w8, w16, lt
	asr	w8, w8, #8
	str	x8, [x19, #240]                 // 8-byte Folded Spill
	mul	w8, w8, w2
	lsl	w8, w8, #2
	sub	x8, sp, x8, lsl #2
	str	x8, [x19, #232]                 // 8-byte Folded Spill
	mov	sp, x8
	cmp	w13, #1
	b.lt	.LBB2_72
// %bb.1:
	ldp	x12, x7, [x0, #16]
	cmp	w16, #1
	add	x6, x12, #512
	b.lt	.LBB2_33
// %bb.2:
	mov	w14, w16
	lsl	x17, x16, #2
	add	x0, x1, #144
	cmp	w14, #255
	mov	x8, xzr
	str	x3, [x19, #352]                 // 8-byte Folded Spill
	str	w9, [x19, #368]                 // 4-byte Folded Spill
	str	x4, [x19, #384]                 // 8-byte Folded Spill
	str	x5, [x19, #400]                 // 8-byte Folded Spill
	stp	x6, x7, [x19, #96]              // 16-byte Folded Spill
	str	w2, [x19, #416]                 // 4-byte Folded Spill
	b.ls	.LBB2_35
// %bb.3:
	ldr	x11, [x19, #240]                // 8-byte Folded Reload
	lsr	x9, x14, #8
	cmp	w2, #1
	add	x10, x1, #272
	csinc	w2, w2, wzr, gt
	adrp	x3, nvqb_interleave.zero
	add	x3, x3, :lo12:nvqb_interleave.zero
	ubfiz	x11, x11, #4, #32
	str	x11, [x19, #432]                // 8-byte Folded Spill
	ldr	x11, [x19, #232]                // 8-byte Folded Reload
	add	x7, x11, #8
	b	.LBB2_5
.LBB2_4:                                //   in Loop: Header=BB2_5 Depth=1
	ldr	x11, [x19, #432]                // 8-byte Folded Reload
	add	x8, x8, #1
	cmp	x8, x2
	add	x7, x7, x11
	b.eq	.LBB2_48
.LBB2_5:                                // =>This Loop Header: Depth=1
                                        //     Child Loop BB2_15 Depth 2
                                        //     Child Loop BB2_27 Depth 2
                                        //     Child Loop BB2_19 Depth 2
	lsl	x25, x8, #2
	cmp	x25, x13
	b.hs	.LBB2_10
// %bb.6:                               //   in Loop: Header=BB2_5 Depth=1
	ldr	x26, [x0, x25, lsl #3]
	mov	w27, #16                        // =0x10
	orr	x21, x25, #0x1
	cmp	x21, x13
	b.lo	.LBB2_11
.LBB2_7:                                //   in Loop: Header=BB2_5 Depth=1
	mov	x30, xzr
	mov	x28, x3
	orr	x22, x25, #0x2
	cmp	x22, x13
	b.lo	.LBB2_12
.LBB2_8:                                //   in Loop: Header=BB2_5 Depth=1
	mov	x6, xzr
	mov	x20, x3
	orr	x23, x25, #0x3
	cmp	x23, x13
	b.lo	.LBB2_13
.LBB2_9:                                //   in Loop: Header=BB2_5 Depth=1
	mov	x5, xzr
	mov	x15, x3
	b	.LBB2_14
.LBB2_10:                               //   in Loop: Header=BB2_5 Depth=1
	mov	x27, xzr
	mov	x26, x3
	orr	x21, x25, #0x1
	cmp	x21, x13
	b.hs	.LBB2_7
.LBB2_11:                               //   in Loop: Header=BB2_5 Depth=1
	ldr	x28, [x0, x21, lsl #3]
	mov	w30, #16                        // =0x10
	orr	x22, x25, #0x2
	cmp	x22, x13
	b.hs	.LBB2_8
.LBB2_12:                               //   in Loop: Header=BB2_5 Depth=1
	ldr	x20, [x0, x22, lsl #3]
	mov	w6, #16                         // =0x10
	orr	x23, x25, #0x3
	cmp	x23, x13
	b.hs	.LBB2_9
.LBB2_13:                               //   in Loop: Header=BB2_5 Depth=1
	ldr	x15, [x0, x23, lsl #3]
	mov	w5, #16                         // =0x10
.LBB2_14:                               //   in Loop: Header=BB2_5 Depth=1
	madd	x4, x17, x8, x24
	mov	w11, wzr
.LBB2_15:                               //   Parent Loop BB2_5 Depth=1
                                        // =>  This Inner Loop Header: Depth=2
	ldr	q1, [x26]
	ldr	q2, [x28]
	add	w11, w11, #16
	ldr	q3, [x20]
	ldr	q4, [x15]
	add	x26, x26, x27
	trn1	v5.4s, v1.4s, v2.4s
	trn2	v1.4s, v1.4s, v2.4s
	add	x28, x28, x30
	trn1	v2.4s, v3.4s, v4.4s
	trn2	v3.4s, v3.4s, v4.4s
	add	x20, x20, x6
	cmp	w11, w14
	add	x15, x15, x5
	mov	v4.16b, v5.16b
	mov	v6.16b, v1.16b
	zip2	v1.2d, v1.2d, v3.2d
	mov	v4.d[1], v2.d[0]
	mov	v6.d[1], v3.d[0]
	zip2	v2.2d, v5.2d, v2.2d
	stp	q4, q6, [x4]
	stp	q2, q1, [x4, #32]
	add	x4, x4, #64
	b.lt	.LBB2_15
// %bb.16:                              //   in Loop: Header=BB2_5 Depth=1
	cmp	x25, x13
	b.hs	.LBB2_25
// %bb.17:                              //   in Loop: Header=BB2_5 Depth=1
	ldr	x15, [x10, x25, lsl #3]
	mov	x11, xzr
	mov	x4, x7
	b	.LBB2_19
.LBB2_18:                               //   in Loop: Header=BB2_19 Depth=2
	add	x11, x11, #1
	str	s2, [x4, #4]
	add	x4, x4, #16
	cmp	x9, x11
	b.eq	.LBB2_4
.LBB2_19:                               //   Parent Loop BB2_5 Depth=1
                                        // =>  This Inner Loop Header: Depth=2
	movi	d1, #0000000000000000
	movi	d2, #0000000000000000
	ldr	s3, [x15, x11, lsl #2]
	cmp	x21, x13
	stur	s3, [x4, #-8]
	b.lo	.LBB2_22
// %bb.20:                              //   in Loop: Header=BB2_19 Depth=2
	cmp	x22, x13
	stur	s2, [x4, #-4]
	b.lo	.LBB2_23
.LBB2_21:                               //   in Loop: Header=BB2_19 Depth=2
	movi	d2, #0000000000000000
	cmp	x23, x13
	str	s1, [x4]
	b.hs	.LBB2_18
	b	.LBB2_24
.LBB2_22:                               //   in Loop: Header=BB2_19 Depth=2
	ldr	x5, [x10, x21, lsl #3]
	ldr	s2, [x5, x11, lsl #2]
	cmp	x22, x13
	stur	s2, [x4, #-4]
	b.hs	.LBB2_21
.LBB2_23:                               //   in Loop: Header=BB2_19 Depth=2
	ldr	x5, [x10, x22, lsl #3]
	ldr	s1, [x5, x11, lsl #2]
	movi	d2, #0000000000000000
	cmp	x23, x13
	str	s1, [x4]
	b.hs	.LBB2_18
.LBB2_24:                               //   in Loop: Header=BB2_19 Depth=2
	ldr	x5, [x10, x23, lsl #3]
	ldr	s2, [x5, x11, lsl #2]
	b	.LBB2_18
.LBB2_25:                               //   in Loop: Header=BB2_5 Depth=1
	mov	x11, xzr
	mov	x15, x7
	b	.LBB2_27
.LBB2_26:                               //   in Loop: Header=BB2_27 Depth=2
	add	x11, x11, #1
	str	s2, [x15, #4]
	add	x15, x15, #16
	cmp	x9, x11
	b.eq	.LBB2_4
.LBB2_27:                               //   Parent Loop BB2_5 Depth=1
                                        // =>  This Inner Loop Header: Depth=2
	movi	d1, #0000000000000000
	movi	d2, #0000000000000000
	cmp	x21, x13
	stur	wzr, [x15, #-8]
	b.lo	.LBB2_30
// %bb.28:                              //   in Loop: Header=BB2_27 Depth=2
	cmp	x22, x13
	stur	s2, [x15, #-4]
	b.lo	.LBB2_31
.LBB2_29:                               //   in Loop: Header=BB2_27 Depth=2
	movi	d2, #0000000000000000
	cmp	x23, x13
	str	s1, [x15]
	b.hs	.LBB2_26
	b	.LBB2_32
.LBB2_30:                               //   in Loop: Header=BB2_27 Depth=2
	ldr	x4, [x10, x21, lsl #3]
	ldr	s2, [x4, x11, lsl #2]
	cmp	x22, x13
	stur	s2, [x15, #-4]
	b.hs	.LBB2_29
.LBB2_31:                               //   in Loop: Header=BB2_27 Depth=2
	ldr	x4, [x10, x22, lsl #3]
	ldr	s1, [x4, x11, lsl #2]
	movi	d2, #0000000000000000
	cmp	x23, x13
	str	s1, [x15]
	b.hs	.LBB2_26
.LBB2_32:                               //   in Loop: Header=BB2_27 Depth=2
	ldr	x4, [x10, x23, lsl #3]
	ldr	s2, [x4, x11, lsl #2]
	b	.LBB2_26
.LBB2_33:
	cmp	w4, w5
	b.ge	.LBB2_72
// %bb.34:
	mov	w8, w3
	sxtw	x13, w8
	b	.LBB2_63
.LBB2_35:
	cmp	w2, #1
	adrp	x10, nvqb_interleave.zero
	add	x10, x10, :lo12:nvqb_interleave.zero
	csinc	w9, w2, wzr, gt
.LBB2_36:                               // =>This Loop Header: Depth=1
                                        //     Child Loop BB2_46 Depth 2
	lsl	x3, x8, #2
	cmp	x3, x13
	b.hs	.LBB2_41
// %bb.37:                              //   in Loop: Header=BB2_36 Depth=1
	ldr	x11, [x0, x3, lsl #3]
	mov	w2, #16                         // =0x10
	orr	x15, x3, #0x1
	cmp	x15, x13
	b.lo	.LBB2_42
.LBB2_38:                               //   in Loop: Header=BB2_36 Depth=1
	mov	x20, xzr
	mov	x7, x10
	orr	x15, x3, #0x2
	cmp	x15, x13
	b.lo	.LBB2_43
.LBB2_39:                               //   in Loop: Header=BB2_36 Depth=1
	mov	x6, xzr
	mov	x15, x10
	orr	x3, x3, #0x3
	cmp	x3, x13
	b.lo	.LBB2_44
.LBB2_40:                               //   in Loop: Header=BB2_36 Depth=1
	mov	x5, xzr
	mov	x3, x10
	b	.LBB2_45
.LBB2_41:                               //   in Loop: Header=BB2_36 Depth=1
	mov	x2, xzr
	mov	x11, x10
	orr	x15, x3, #0x1
	cmp	x15, x13
	b.hs	.LBB2_38
.LBB2_42:                               //   in Loop: Header=BB2_36 Depth=1
	ldr	x7, [x0, x15, lsl #3]
	mov	w20, #16                        // =0x10
	orr	x15, x3, #0x2
	cmp	x15, x13
	b.hs	.LBB2_39
.LBB2_43:                               //   in Loop: Header=BB2_36 Depth=1
	ldr	x15, [x0, x15, lsl #3]
	mov	w6, #16                         // =0x10
	orr	x3, x3, #0x3
	cmp	x3, x13
	b.hs	.LBB2_40
.LBB2_44:                               //   in Loop: Header=BB2_36 Depth=1
	ldr	x3, [x0, x3, lsl #3]
	mov	w5, #16                         // =0x10
.LBB2_45:                               //   in Loop: Header=BB2_36 Depth=1
	madd	x4, x17, x8, x24
	mov	w21, wzr
.LBB2_46:                               //   Parent Loop BB2_36 Depth=1
                                        // =>  This Inner Loop Header: Depth=2
	ldr	q1, [x11]
	ldr	q2, [x7]
	add	w21, w21, #16
	ldr	q3, [x15]
	ldr	q4, [x3]
	add	x11, x11, x2
	trn1	v5.4s, v1.4s, v2.4s
	trn2	v1.4s, v1.4s, v2.4s
	add	x7, x7, x20
	trn1	v2.4s, v3.4s, v4.4s
	trn2	v3.4s, v3.4s, v4.4s
	add	x15, x15, x6
	cmp	w21, w16
	add	x3, x3, x5
	mov	v4.16b, v5.16b
	mov	v6.16b, v1.16b
	zip2	v1.2d, v1.2d, v3.2d
	mov	v4.d[1], v2.d[0]
	mov	v6.d[1], v3.d[0]
	zip2	v2.2d, v5.2d, v2.2d
	stp	q4, q6, [x4]
	stp	q2, q1, [x4, #32]
	add	x4, x4, #64
	b.lt	.LBB2_46
// %bb.47:                              //   in Loop: Header=BB2_36 Depth=1
	add	x8, x8, #1
	cmp	x8, x9
	b.ne	.LBB2_36
.LBB2_48:
	ldr	x5, [x19, #400]                 // 8-byte Folded Reload
	ldr	x4, [x19, #384]                 // 8-byte Folded Reload
	ldr	w2, [x19, #416]                 // 4-byte Folded Reload
	ldp	x6, x7, [x19, #96]              // 16-byte Folded Reload
	ldr	w11, [x19, #368]                // 4-byte Folded Reload
	cmp	w4, w5
	ldr	x8, [x19, #352]                 // 8-byte Folded Reload
	b.ge	.LBB2_72
// %bb.49:
	sxtw	x13, w8
	cmp	w14, #63
	b.le	.LBB2_63
// %bb.50:
	mov	w8, w4
	str	x13, [x19, #200]                // 8-byte Folded Spill
	asr	w15, w11, #6
	sxtw	x13, w8
	ubfiz	x11, x16, #2, #32
	movi	v1.16b, #15
	lsl	x14, x7, #2
	cmp	w2, #1
	str	s0, [x19, #92]                  // 4-byte Folded Spill
	nop
	madd	x8, x7, x13, x12
	add	x9, x13, #2
	add	x10, x13, #3
	str	x11, [x19, #224]                // 8-byte Folded Spill
	mov	w11, w5
	madd	x9, x7, x9, x12
	sxtw	x11, w11
	stp	x11, x14, [x19, #72]            // 16-byte Folded Spill
	csinc	w14, w2, wzr, gt
	madd	x10, x7, x10, x12
	add	x8, x8, #514
	str	x14, [x19, #216]                // 8-byte Folded Spill
	add	x11, x8, x15
	stp	x11, x8, [x19, #288]            // 16-byte Folded Spill
	add	x8, x8, x7
	add	x9, x9, #514
	stp	x9, x8, [x19, #272]             // 16-byte Folded Spill
	add	x8, x8, x15
	add	x10, x10, #514
	stp	x8, x10, [x19, #256]            // 16-byte Folded Spill
	add	x8, x9, x15
	add	x17, x10, x15
	str	x8, [x19, #248]                 // 8-byte Folded Spill
	add	x8, x24, #128
	str	x8, [x19, #64]                  // 8-byte Folded Spill
	b	.LBB2_52
.LBB2_51:                               //   in Loop: Header=BB2_52 Depth=1
	ldr	x8, [x19, #80]                  // 8-byte Folded Reload
	ldr	x9, [x19, #288]                 // 8-byte Folded Reload
	ldr	x13, [x19, #120]                // 8-byte Folded Reload
	ldp	x6, x7, [x19, #96]              // 16-byte Folded Reload
	ldr	s0, [x19, #92]                  // 4-byte Folded Reload
	add	x9, x9, x8
	add	x13, x13, #4
	add	x17, x17, x8
	str	x9, [x19, #288]                 // 8-byte Folded Spill
	ldr	x9, [x19, #256]                 // 8-byte Folded Reload
	add	x9, x9, x8
	str	x9, [x19, #256]                 // 8-byte Folded Spill
	ldr	x9, [x19, #248]                 // 8-byte Folded Reload
	add	x9, x9, x8
	str	x9, [x19, #248]                 // 8-byte Folded Spill
	ldr	x9, [x19, #296]                 // 8-byte Folded Reload
	add	x9, x9, x8
	str	x9, [x19, #296]                 // 8-byte Folded Spill
	ldr	x9, [x19, #72]                  // 8-byte Folded Reload
	cmp	x13, x9
	ldr	x9, [x19, #280]                 // 8-byte Folded Reload
	add	x9, x9, x8
	str	x9, [x19, #280]                 // 8-byte Folded Spill
	ldr	x9, [x19, #272]                 // 8-byte Folded Reload
	add	x9, x9, x8
	str	x9, [x19, #272]                 // 8-byte Folded Spill
	ldr	x9, [x19, #264]                 // 8-byte Folded Reload
	add	x9, x9, x8
	str	x9, [x19, #264]                 // 8-byte Folded Spill
	b.ge	.LBB2_72
.LBB2_52:                               // =>This Loop Header: Depth=1
                                        //     Child Loop BB2_54 Depth 2
                                        //       Child Loop BB2_55 Depth 3
                                        //         Child Loop BB2_56 Depth 4
	madd	x8, x7, x13, x6
	ldr	x0, [x19, #64]                  // 8-byte Folded Reload
	mov	x25, xzr
	str	x13, [x19, #120]                // 8-byte Folded Spill
	ldr	h2, [x8]
	add	x9, x8, x7
	ldr	h3, [x9]
	add	x8, x9, x7
	fcvt	s2, h2
	ldr	h4, [x8]
	ldr	h5, [x8, x7]
	fcvt	s3, h3
	ldr	x8, [x19, #112]                 // 8-byte Folded Reload
	fcvt	s4, h4
	fcvt	s5, h5
	add	x8, x8, x13, lsl #2
	fmul	s2, s0, s2
	str	x8, [x19, #208]                 // 8-byte Folded Spill
	str	q2, [x19, #176]                 // 16-byte Folded Spill
	fmul	s2, s0, s3
	str	q2, [x19, #160]                 // 16-byte Folded Spill
	fmul	s2, s0, s4
	fmul	s0, s0, s5
	stp	q0, q2, [x19, #128]             // 32-byte Folded Spill
	b	.LBB2_54
.LBB2_53:                               //   in Loop: Header=BB2_54 Depth=2
	ldp	x9, x8, [x19, #216]             // 16-byte Folded Reload
	add	x25, x25, #1
	cmp	x25, x9
	add	x0, x0, x8
	b.eq	.LBB2_51
.LBB2_54:                               //   Parent Loop BB2_52 Depth=1
                                        // =>  This Loop Header: Depth=2
                                        //       Child Loop BB2_55 Depth 3
                                        //         Child Loop BB2_56 Depth 4
	ldp	x9, x8, [x19, #232]             // 16-byte Folded Reload
	lsl	x28, x25, #2
	ldp	x20, x7, [x19, #264]            // 16-byte Folded Reload
	mov	x13, xzr
	ldp	x6, x5, [x19, #280]             // 16-byte Folded Reload
	movi	v2.2d, #0000000000000000
	mul	x8, x28, x8
	ldp	x22, x21, [x19, #248]           // 16-byte Folded Reload
	ldr	x3, [x19, #296]                 // 8-byte Folded Reload
	mov	x27, x0
	movi	v3.2d, #0000000000000000
	movi	v4.2d, #0000000000000000
	movi	v5.2d, #0000000000000000
	mov	x23, x17
	add	x24, x9, x8, lsl #2
.LBB2_55:                               //   Parent Loop BB2_52 Depth=1
                                        //     Parent Loop BB2_54 Depth=2
                                        // =>    This Loop Header: Depth=3
                                        //         Child Loop BB2_56 Depth 4
	stp	q5, q4, [x19, #304]             // 32-byte Folded Spill
	mov	x16, xzr
	movi	v17.2d, #0000000000000000
	stp	q3, q2, [x19, #336]             // 32-byte Folded Spill
	movi	v3.2d, #0000000000000000
	movi	v2.2d, #0000000000000000
	movi	v0.2d, #0000000000000000
	mov	x30, x27
.LBB2_56:                               //   Parent Loop BB2_52 Depth=1
                                        //     Parent Loop BB2_54 Depth=2
                                        //       Parent Loop BB2_55 Depth=3
                                        // =>      This Inner Loop Header: Depth=4
	ldrb	w26, [x3, x16]
	ldrb	w8, [x6, x16]
	lsl	x2, x16, #4
	ldrb	w11, [x7, x16]
	ldrb	w9, [x20, x16]
	movi	v26.2d, #0000000000000000
	lsl	w4, w26, #1
	lsl	w10, w8, #1
	ldr	q22, [x5, x2]
	lsl	w14, w11, #1
	ldr	q25, [x22, x2]
	ldr	q27, [x23, x2]
	and	x4, x4, #0x1e0
	and	x10, x10, #0x1e0
	and	v11.16b, v22.16b, v1.16b
	add	x4, x12, x4
	add	x10, x12, x10
	ushr	v12.16b, v22.16b, #4
	ldp	q23, q9, [x4]
	lsl	w4, w9, #1
	ldr	q22, [x21, x2]
	and	x14, x14, #0x1e0
	and	v5.16b, v25.16b, v1.16b
	ldp	q24, q8, [x10]
	and	x10, x4, #0x1e0
	add	x14, x12, x14
	add	x10, x12, x10
	and	v14.16b, v22.16b, v1.16b
	ushr	v30.16b, v22.16b, #4
	ldp	q28, q31, [x14]
	and	v10.16b, v27.16b, v1.16b
	stp	q17, q2, [x19, #384]            // 32-byte Folded Spill
	tbl	v13.16b, { v23.16b }, v11.16b
	stp	q0, q3, [x19, #416]             // 32-byte Folded Spill
	ldp	q29, q0, [x10]
	tbl	v4.16b, { v24.16b }, v14.16b
	tbl	v16.16b, { v24.16b }, v30.16b
	movi	v24.2d, #0000000000000000
	tbl	v15.16b, { v23.16b }, v12.16b
	movi	v22.2d, #0000000000000000
	movi	v23.2d, #0000000000000000
	str	q0, [x19, #368]                 // 16-byte Folded Spill
	ldp	q0, q3, [x30, #-128]
	ushr	v17.16b, v25.16b, #4
	tbl	v2.16b, { v28.16b }, v5.16b
	movi	v25.2d, #0000000000000000
	ushr	v18.16b, v27.16b, #4
	tbl	v19.16b, { v29.16b }, v10.16b
	movi	v27.2d, #0000000000000000
	ldp	q6, q7, [x30]
	sdot	v24.4s, v0.16b, v4.4b[0]
	sdot	v22.4s, v0.16b, v13.4b[0]
	tbl	v20.16b, { v28.16b }, v17.16b
	movi	v28.2d, #0000000000000000
	sdot	v25.4s, v0.16b, v2.4b[0]
	tbl	v21.16b, { v29.16b }, v18.16b
	movi	v29.2d, #0000000000000000
	sdot	v23.4s, v6.16b, v15.4b[0]
	sdot	v27.4s, v0.16b, v19.4b[0]
	sdot	v26.4s, v6.16b, v16.4b[0]
	sdot	v24.4s, v3.16b, v4.4b[1]
	tbl	v11.16b, { v9.16b }, v11.16b
	tbl	v9.16b, { v9.16b }, v12.16b
	sdot	v22.4s, v3.16b, v13.4b[1]
	sdot	v28.4s, v6.16b, v20.4b[0]
	and	w10, w26, #0xf
	sdot	v25.4s, v3.16b, v2.4b[1]
	sdot	v29.4s, v6.16b, v21.4b[0]
	add	w10, w10, #1
	sdot	v23.4s, v7.16b, v15.4b[1]
	sdot	v27.4s, v3.16b, v19.4b[1]
	sdot	v26.4s, v7.16b, v16.4b[1]
	ldp	q0, q3, [x30, #-96]
	and	w8, w8, #0xf
	ldp	q6, q1, [x30, #32]
	sdot	v28.4s, v7.16b, v20.4b[1]
	sdot	v29.4s, v7.16b, v21.4b[1]
	tbl	v7.16b, { v8.16b }, v30.16b
	add	w8, w8, #1
	sdot	v24.4s, v0.16b, v4.4b[2]
	sdot	v22.4s, v0.16b, v13.4b[2]
	sdot	v25.4s, v0.16b, v2.4b[2]
	sdot	v23.4s, v6.16b, v15.4b[2]
	sdot	v26.4s, v6.16b, v16.4b[2]
	sdot	v27.4s, v0.16b, v19.4b[2]
	sdot	v28.4s, v6.16b, v20.4b[2]
	tbl	v0.16b, { v8.16b }, v14.16b
	and	w9, w9, #0xf
	sdot	v29.4s, v6.16b, v21.4b[2]
	add	w9, w9, #1
	add	x16, x16, #1
	sdot	v24.4s, v3.16b, v4.4b[3]
	tbl	v4.16b, { v31.16b }, v5.16b
	tbl	v5.16b, { v31.16b }, v17.16b
	ldr	q17, [x19, #368]                // 16-byte Folded Reload
	sdot	v22.4s, v3.16b, v13.4b[3]
	sdot	v23.4s, v1.16b, v15.4b[3]
	sdot	v26.4s, v1.16b, v16.4b[3]
	sdot	v25.4s, v3.16b, v2.4b[3]
	sdot	v27.4s, v3.16b, v19.4b[3]
	ldp	q2, q3, [x30, #-64]
	tbl	v16.16b, { v17.16b }, v10.16b
	tbl	v17.16b, { v17.16b }, v18.16b
	ldp	q6, q18, [x30, #64]
	sdot	v28.4s, v1.16b, v20.4b[3]
	sdot	v29.4s, v1.16b, v21.4b[3]
	cmp	x16, #4
	sdot	v22.4s, v2.16b, v11.4b[0]
	sdot	v24.4s, v2.16b, v0.4b[0]
	sdot	v25.4s, v2.16b, v4.4b[0]
	sdot	v23.4s, v6.16b, v9.4b[0]
	sdot	v26.4s, v6.16b, v7.4b[0]
	sdot	v27.4s, v2.16b, v16.4b[0]
	ldp	q1, q2, [x30, #-32]
	sdot	v28.4s, v6.16b, v5.4b[0]
	sdot	v29.4s, v6.16b, v17.4b[0]
	sdot	v22.4s, v3.16b, v11.4b[1]
	ldp	q6, q19, [x30, #96]
	sdot	v23.4s, v18.16b, v9.4b[1]
	sdot	v24.4s, v3.16b, v0.4b[1]
	sdot	v26.4s, v18.16b, v7.4b[1]
	sdot	v25.4s, v3.16b, v4.4b[1]
	sdot	v27.4s, v3.16b, v16.4b[1]
	dup	v3.4s, w8
	sdot	v29.4s, v18.16b, v17.4b[1]
	sdot	v28.4s, v18.16b, v5.4b[1]
	and	w8, w11, #0xf
	sdot	v22.4s, v1.16b, v11.4b[2]
	add	w8, w8, #1
	add	x30, x30, #256
	sdot	v23.4s, v6.16b, v9.4b[2]
	sdot	v24.4s, v1.16b, v0.4b[2]
	sdot	v26.4s, v6.16b, v7.4b[2]
	sdot	v25.4s, v1.16b, v4.4b[2]
	sdot	v27.4s, v1.16b, v16.4b[2]
	sdot	v29.4s, v6.16b, v17.4b[2]
	sdot	v28.4s, v6.16b, v5.4b[2]
	sdot	v22.4s, v2.16b, v11.4b[3]
	sdot	v23.4s, v19.16b, v9.4b[3]
	sdot	v24.4s, v2.16b, v0.4b[3]
	sdot	v26.4s, v19.16b, v7.4b[3]
	dup	v0.4s, w10
	sdot	v25.4s, v2.16b, v4.4b[3]
	sdot	v27.4s, v2.16b, v16.4b[3]
	sdot	v29.4s, v19.16b, v17.4b[3]
	ldr	q17, [x19, #384]                // 16-byte Folded Reload
	sdot	v28.4s, v19.16b, v5.4b[3]
	dup	v5.4s, w8
	dup	v7.4s, w9
	add	v1.4s, v23.4s, v22.4s
	add	v2.4s, v26.4s, v24.4s
	add	v4.4s, v28.4s, v25.4s
	add	v6.4s, v29.4s, v27.4s
	mla	v17.4s, v1.4s, v0.4s
	ldp	q0, q16, [x19, #416]            // 32-byte Folded Reload
	movi	v1.16b, #15
	mla	v16.4s, v2.4s, v3.4s
	ldr	q2, [x19, #400]                 // 16-byte Folded Reload
	mla	v0.4s, v6.4s, v7.4s
	mla	v2.4s, v4.4s, v5.4s
	str	q16, [x19, #432]                // 16-byte Folded Spill
	ldr	q3, [x19, #432]                 // 16-byte Folded Reload
	b.ne	.LBB2_56
// %bb.57:                              //   in Loop: Header=BB2_55 Depth=3
	lsl	x8, x13, #2
	scvtf	v21.4s, v17.4s
	scvtf	v20.4s, v3.4s
	scvtf	v19.4s, v2.4s
	scvtf	v18.4s, v0.4s
	add	x13, x13, #4
	ldp	q3, q2, [x19, #336]             // 32-byte Folded Reload
	ldr	q22, [x24, x8]
	ldp	q5, q4, [x19, #304]             // 32-byte Folded Reload
	add	x5, x5, #64
	add	x21, x21, #64
	add	x22, x22, #64
	add	x23, x23, #64
	fmla	v2.4s, v22.4s, v21.4s
	fmla	v3.4s, v22.4s, v20.4s
	add	x3, x3, #4
	fmla	v4.4s, v22.4s, v19.4s
	fmla	v5.4s, v22.4s, v18.4s
	add	x6, x6, #4
	add	x7, x7, #4
	cmp	x13, x15
	add	x20, x20, #4
	add	x27, x27, #1024
	b.lo	.LBB2_55
// %bb.58:                              //   in Loop: Header=BB2_54 Depth=2
	ldrsw	x8, [x1, #8]
	cmp	x28, x8
	b.ge	.LBB2_53
// %bb.59:                              //   in Loop: Header=BB2_54 Depth=2
	ldp	q0, q6, [x19, #160]             // 32-byte Folded Reload
	ldp	x8, x9, [x19, #200]             // 16-byte Folded Reload
	fmul	v18.4s, v2.4s, v6.s[0]
	fmul	v19.4s, v3.4s, v0.s[0]
	ldp	q0, q2, [x19, #128]             // 32-byte Folded Reload
	mul	x8, x28, x8
	fmul	v20.4s, v4.4s, v2.s[0]
	fmul	v17.4s, v5.4s, v0.s[0]
	trn1	v6.4s, v18.4s, v19.4s
	lsl	x8, x8, #2
	trn1	v7.4s, v20.4s, v17.4s
	mov	v16.16b, v6.16b
	mov	v16.d[1], v7.d[0]
	str	q16, [x9, x8]
	orr	x8, x28, #0x1
	ldrsw	x9, [x1, #8]
	cmp	x8, x9
	b.ge	.LBB2_53
// %bb.60:                              //   in Loop: Header=BB2_54 Depth=2
	trn2	v16.4s, v18.4s, v19.4s
	ldp	x10, x9, [x19, #200]            // 16-byte Folded Reload
	trn2	v17.4s, v20.4s, v17.4s
	mul	x8, x8, x10
	mov	v18.16b, v16.16b
	mov	v18.d[1], v17.d[0]
	lsl	x8, x8, #2
	str	q18, [x9, x8]
	orr	x8, x28, #0x2
	ldrsw	x9, [x1, #8]
	cmp	x8, x9
	b.ge	.LBB2_53
// %bb.61:                              //   in Loop: Header=BB2_54 Depth=2
	ldp	x10, x9, [x19, #200]            // 16-byte Folded Reload
	zip2	v6.2d, v6.2d, v7.2d
	mul	x8, x8, x10
	lsl	x8, x8, #2
	str	q6, [x9, x8]
	orr	x8, x28, #0x3
	ldrsw	x9, [x1, #8]
	cmp	x8, x9
	b.ge	.LBB2_53
// %bb.62:                              //   in Loop: Header=BB2_54 Depth=2
	ldp	x10, x9, [x19, #200]            // 16-byte Folded Reload
	zip2	v6.2d, v16.2d, v17.2d
	mul	x8, x8, x10
	lsl	x8, x8, #2
	str	q6, [x9, x8]
	b	.LBB2_53
.LBB2_63:
	cmp	w2, #1
	add	x14, x13, x13, lsl #1
	movi	d1, #0000000000000000
	ldr	x11, [x19, #112]                // 8-byte Folded Reload
	csinc	w15, w2, wzr, gt
	sxtw	x8, w4
	sxtw	x9, w5
	lsl	x10, x13, #2
	lsl	x12, x13, #4
	add	x11, x11, w4, sxtw #2
	lsl	x13, x13, #3
	lsl	x14, x14, #2
	ubfiz	x15, x15, #2, #32
	b	.LBB2_65
.LBB2_64:                               //   in Loop: Header=BB2_65 Depth=1
	add	x8, x8, #4
	add	x11, x11, #16
	cmp	x8, x9
	b.ge	.LBB2_72
.LBB2_65:                               // =>This Loop Header: Depth=1
                                        //     Child Loop BB2_67 Depth 2
	madd	x17, x7, x8, x6
	mov	x16, xzr
	add	x0, x17, x7
	ldr	h5, [x17]
	ldr	h2, [x0]
	add	x17, x0, x7
	fcvt	s5, h5
	ldr	h3, [x17]
	ldr	h4, [x17, x7]
	fcvt	s2, h2
	mov	x17, x11
	fcvt	s3, h3
	fcvt	s4, h4
	fmul	s5, s0, s5
	fmul	s2, s0, s2
	fmul	s3, s0, s3
	fmul	s4, s0, s4
	fmul	s5, s5, s1
	fmul	s2, s2, s1
	fmul	s3, s3, s1
	fmul	s4, s4, s1
	dup	v6.4s, v5.s[0]
	dup	v2.4s, v2.s[0]
	dup	v3.4s, v3.s[0]
	dup	v4.4s, v4.s[0]
	trn1	v5.4s, v6.4s, v2.4s
	trn2	v16.4s, v6.4s, v2.4s
	trn1	v6.4s, v3.4s, v4.4s
	trn2	v7.4s, v3.4s, v4.4s
	mov	v3.16b, v5.16b
	mov	v4.16b, v16.16b
	zip2	v2.2d, v5.2d, v6.2d
	zip2	v5.2d, v16.2d, v7.2d
	mov	v3.d[1], v6.d[0]
	mov	v4.d[1], v7.d[0]
	b	.LBB2_67
.LBB2_66:                               //   in Loop: Header=BB2_67 Depth=2
	add	x16, x16, #4
	add	x17, x17, x12
	cmp	x15, x16
	b.eq	.LBB2_64
.LBB2_67:                               //   Parent Loop BB2_65 Depth=1
                                        // =>  This Inner Loop Header: Depth=2
	ldrsw	x0, [x1, #8]
	cmp	x16, x0
	b.ge	.LBB2_66
// %bb.68:                              //   in Loop: Header=BB2_67 Depth=2
	str	q3, [x17]
	add	x2, x16, #1
	ldrsw	x0, [x1, #8]
	cmp	x2, x0
	b.ge	.LBB2_66
// %bb.69:                              //   in Loop: Header=BB2_67 Depth=2
	str	q4, [x17, x10]
	add	x2, x16, #2
	ldrsw	x0, [x1, #8]
	cmp	x2, x0
	b.ge	.LBB2_66
// %bb.70:                              //   in Loop: Header=BB2_67 Depth=2
	str	q2, [x17, x13]
	add	x2, x16, #3
	ldrsw	x0, [x1, #8]
	cmp	x2, x0
	b.ge	.LBB2_66
// %bb.71:                              //   in Loop: Header=BB2_67 Depth=2
	str	q5, [x17, x14]
	b	.LBB2_66
.LBB2_72:
	sub	sp, x29, #64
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
.Lfunc_end2:
	.size	nvqb_lane, .Lfunc_end2-nvqb_lane
