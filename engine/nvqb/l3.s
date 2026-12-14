nvqb_lane3:                             // @nvqb_lane3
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
	sub	x9, sp, #288
	and	sp, x9, #0xffffffffffffffc0
	ldr	w8, [x1, #8]
	ldrsw	x6, [x0, #8]
	mov	x11, sp
	mov	x19, sp
                                        // kill: def $w5 killed $w5 def $x5
                                        // kill: def $w4 killed $w4 def $x4
                                        // kill: def $s0 killed $s0 def $q0
                                        // kill: def $w3 killed $w3 def $x3
	adds	w9, w8, #3
	add	w10, w8, #6
	str	x2, [x19, #56]                  // 8-byte Folded Spill
	csel	w9, w10, w9, lt
	add	w10, w6, #63
	cmp	w6, #0
	asr	w16, w9, #2
	csel	w10, w10, w6, lt
	mul	w9, w6, w16
	lsl	w9, w9, #2
	add	x9, x9, #15
	and	x9, x9, #0x1fffffff0
	sub	x9, x11, x9
	and	x24, x9, #0xffffffffffffffc0
	mov	sp, x24
	add	w9, w6, #255
	csel	w9, w9, w6, lt
	asr	w9, w9, #8
	str	x9, [x19, #136]                 // 8-byte Folded Spill
	mul	w9, w9, w16
	lsl	w9, w9, #2
	sub	x9, sp, x9, lsl #2
	str	x9, [x19, #128]                 // 8-byte Folded Spill
	mov	sp, x9
	cmp	w8, #1
	b.lt	.LBB2_72
// %bb.1:
	ldp	x13, x2, [x0, #16]
	cmp	w6, #1
	add	x9, x13, #512
	str	x9, [x19, #72]                  // 8-byte Folded Spill
	b.lt	.LBB2_33
// %bb.2:
	mov	w15, w6
	lsl	x14, x6, #2
	add	x0, x1, #144
	cmp	w15, #255
	mov	x9, xzr
	str	x3, [x19, #192]                 // 8-byte Folded Spill
	str	w10, [x19, #200]                // 4-byte Folded Spill
	str	x4, [x19, #208]                 // 8-byte Folded Spill
	str	x5, [x19, #224]                 // 8-byte Folded Spill
	str	x2, [x19, #48]                  // 8-byte Folded Spill
	str	w16, [x19, #240]                // 4-byte Folded Spill
	b.ls	.LBB2_35
// %bb.3:
	cmp	w16, #1
	add	x11, x1, #272
	csinc	w1, w16, wzr, gt
	ldp	x16, x12, [x19, #128]           // 16-byte Folded Reload
	lsr	x10, x15, #8
	ubfiz	x12, x12, #4, #32
	add	x2, x16, #8
	adrp	x16, nvqb_interleave.zero
	add	x16, x16, :lo12:nvqb_interleave.zero
	b	.LBB2_5
.LBB2_4:                                //   in Loop: Header=BB2_5 Depth=1
	add	x9, x9, #1
	add	x2, x2, x12
	cmp	x9, x1
	b.eq	.LBB2_48
.LBB2_5:                                // =>This Loop Header: Depth=1
                                        //     Child Loop BB2_15 Depth 2
                                        //     Child Loop BB2_27 Depth 2
                                        //     Child Loop BB2_19 Depth 2
	lsl	x23, x9, #2
	cmp	x23, x8
	b.hs	.LBB2_10
// %bb.6:                               //   in Loop: Header=BB2_5 Depth=1
	ldr	x25, [x0, x23, lsl #3]
	mov	w26, #16                        // =0x10
	orr	x20, x23, #0x1
	cmp	x20, x8
	b.lo	.LBB2_11
.LBB2_7:                                //   in Loop: Header=BB2_5 Depth=1
	mov	x28, xzr
	mov	x27, x16
	orr	x21, x23, #0x2
	cmp	x21, x8
	b.lo	.LBB2_12
.LBB2_8:                                //   in Loop: Header=BB2_5 Depth=1
	mov	x17, xzr
	mov	x30, x16
	orr	x22, x23, #0x3
	cmp	x22, x8
	b.lo	.LBB2_13
.LBB2_9:                                //   in Loop: Header=BB2_5 Depth=1
	mov	x3, xzr
	mov	x7, x16
	b	.LBB2_14
.LBB2_10:                               //   in Loop: Header=BB2_5 Depth=1
	mov	x26, xzr
	mov	x25, x16
	orr	x20, x23, #0x1
	cmp	x20, x8
	b.hs	.LBB2_7
.LBB2_11:                               //   in Loop: Header=BB2_5 Depth=1
	ldr	x27, [x0, x20, lsl #3]
	mov	w28, #16                        // =0x10
	orr	x21, x23, #0x2
	cmp	x21, x8
	b.hs	.LBB2_8
.LBB2_12:                               //   in Loop: Header=BB2_5 Depth=1
	ldr	x30, [x0, x21, lsl #3]
	mov	w17, #16                        // =0x10
	orr	x22, x23, #0x3
	cmp	x22, x8
	b.hs	.LBB2_9
.LBB2_13:                               //   in Loop: Header=BB2_5 Depth=1
	ldr	x7, [x0, x22, lsl #3]
	mov	w3, #16                         // =0x10
.LBB2_14:                               //   in Loop: Header=BB2_5 Depth=1
	madd	x5, x14, x9, x24
	mov	w4, wzr
.LBB2_15:                               //   Parent Loop BB2_5 Depth=1
                                        // =>  This Inner Loop Header: Depth=2
	ldr	q1, [x25]
	ldr	q2, [x27]
	add	w4, w4, #16
	ldr	q3, [x30]
	ldr	q4, [x7]
	add	x25, x25, x26
	trn1	v5.4s, v1.4s, v2.4s
	trn2	v1.4s, v1.4s, v2.4s
	add	x27, x27, x28
	trn1	v2.4s, v3.4s, v4.4s
	trn2	v3.4s, v3.4s, v4.4s
	add	x30, x30, x17
	cmp	w4, w15
	add	x7, x7, x3
	mov	v4.16b, v5.16b
	mov	v6.16b, v1.16b
	zip2	v1.2d, v1.2d, v3.2d
	mov	v4.d[1], v2.d[0]
	mov	v6.d[1], v3.d[0]
	zip2	v2.2d, v5.2d, v2.2d
	stp	q4, q6, [x5]
	stp	q2, q1, [x5, #32]
	add	x5, x5, #64
	b.lt	.LBB2_15
// %bb.16:                              //   in Loop: Header=BB2_5 Depth=1
	cmp	x23, x8
	b.hs	.LBB2_25
// %bb.17:                              //   in Loop: Header=BB2_5 Depth=1
	ldr	x3, [x11, x23, lsl #3]
	mov	x17, xzr
	mov	x4, x2
	b	.LBB2_19
.LBB2_18:                               //   in Loop: Header=BB2_19 Depth=2
	add	x17, x17, #1
	str	s2, [x4, #4]
	add	x4, x4, #16
	cmp	x10, x17
	b.eq	.LBB2_4
.LBB2_19:                               //   Parent Loop BB2_5 Depth=1
                                        // =>  This Inner Loop Header: Depth=2
	movi	d1, #0000000000000000
	movi	d2, #0000000000000000
	ldr	s3, [x3, x17, lsl #2]
	cmp	x20, x8
	stur	s3, [x4, #-8]
	b.lo	.LBB2_22
// %bb.20:                              //   in Loop: Header=BB2_19 Depth=2
	cmp	x21, x8
	stur	s2, [x4, #-4]
	b.lo	.LBB2_23
.LBB2_21:                               //   in Loop: Header=BB2_19 Depth=2
	movi	d2, #0000000000000000
	cmp	x22, x8
	str	s1, [x4]
	b.hs	.LBB2_18
	b	.LBB2_24
.LBB2_22:                               //   in Loop: Header=BB2_19 Depth=2
	ldr	x5, [x11, x20, lsl #3]
	ldr	s2, [x5, x17, lsl #2]
	cmp	x21, x8
	stur	s2, [x4, #-4]
	b.hs	.LBB2_21
.LBB2_23:                               //   in Loop: Header=BB2_19 Depth=2
	ldr	x5, [x11, x21, lsl #3]
	ldr	s1, [x5, x17, lsl #2]
	movi	d2, #0000000000000000
	cmp	x22, x8
	str	s1, [x4]
	b.hs	.LBB2_18
.LBB2_24:                               //   in Loop: Header=BB2_19 Depth=2
	ldr	x5, [x11, x22, lsl #3]
	ldr	s2, [x5, x17, lsl #2]
	b	.LBB2_18
.LBB2_25:                               //   in Loop: Header=BB2_5 Depth=1
	mov	x17, xzr
	mov	x3, x2
	b	.LBB2_27
.LBB2_26:                               //   in Loop: Header=BB2_27 Depth=2
	add	x17, x17, #1
	str	s2, [x3, #4]
	add	x3, x3, #16
	cmp	x10, x17
	b.eq	.LBB2_4
.LBB2_27:                               //   Parent Loop BB2_5 Depth=1
                                        // =>  This Inner Loop Header: Depth=2
	movi	d1, #0000000000000000
	movi	d2, #0000000000000000
	cmp	x20, x8
	stur	wzr, [x3, #-8]
	b.lo	.LBB2_30
// %bb.28:                              //   in Loop: Header=BB2_27 Depth=2
	cmp	x21, x8
	stur	s2, [x3, #-4]
	b.lo	.LBB2_31
.LBB2_29:                               //   in Loop: Header=BB2_27 Depth=2
	movi	d2, #0000000000000000
	cmp	x22, x8
	str	s1, [x3]
	b.hs	.LBB2_26
	b	.LBB2_32
.LBB2_30:                               //   in Loop: Header=BB2_27 Depth=2
	ldr	x4, [x11, x20, lsl #3]
	ldr	s2, [x4, x17, lsl #2]
	cmp	x21, x8
	stur	s2, [x3, #-4]
	b.hs	.LBB2_29
.LBB2_31:                               //   in Loop: Header=BB2_27 Depth=2
	ldr	x4, [x11, x21, lsl #3]
	ldr	s1, [x4, x17, lsl #2]
	movi	d2, #0000000000000000
	cmp	x22, x8
	str	s1, [x3]
	b.hs	.LBB2_26
.LBB2_32:                               //   in Loop: Header=BB2_27 Depth=2
	ldr	x4, [x11, x22, lsl #3]
	ldr	s2, [x4, x17, lsl #2]
	b	.LBB2_26
.LBB2_33:
	cmp	w4, w5
	b.ge	.LBB2_72
// %bb.34:
	mov	w9, w3
	sxtw	x14, w9
	b	.LBB2_63
.LBB2_35:
	cmp	w16, #1
	adrp	x11, nvqb_interleave.zero
	add	x11, x11, :lo12:nvqb_interleave.zero
	csinc	w10, w16, wzr, gt
.LBB2_36:                               // =>This Loop Header: Depth=1
                                        //     Child Loop BB2_46 Depth 2
	lsl	x16, x9, #2
	cmp	x16, x8
	b.hs	.LBB2_41
// %bb.37:                              //   in Loop: Header=BB2_36 Depth=1
	ldr	x12, [x0, x16, lsl #3]
	mov	w1, #16                         // =0x10
	orr	x17, x16, #0x1
	cmp	x17, x8
	b.lo	.LBB2_42
.LBB2_38:                               //   in Loop: Header=BB2_36 Depth=1
	mov	x7, xzr
	mov	x2, x11
	orr	x17, x16, #0x2
	cmp	x17, x8
	b.lo	.LBB2_43
.LBB2_39:                               //   in Loop: Header=BB2_36 Depth=1
	mov	x17, xzr
	mov	x20, x11
	orr	x16, x16, #0x3
	cmp	x16, x8
	b.lo	.LBB2_44
.LBB2_40:                               //   in Loop: Header=BB2_36 Depth=1
	mov	x3, xzr
	mov	x16, x11
	b	.LBB2_45
.LBB2_41:                               //   in Loop: Header=BB2_36 Depth=1
	mov	x1, xzr
	mov	x12, x11
	orr	x17, x16, #0x1
	cmp	x17, x8
	b.hs	.LBB2_38
.LBB2_42:                               //   in Loop: Header=BB2_36 Depth=1
	ldr	x2, [x0, x17, lsl #3]
	mov	w7, #16                         // =0x10
	orr	x17, x16, #0x2
	cmp	x17, x8
	b.hs	.LBB2_39
.LBB2_43:                               //   in Loop: Header=BB2_36 Depth=1
	ldr	x20, [x0, x17, lsl #3]
	mov	w17, #16                        // =0x10
	orr	x16, x16, #0x3
	cmp	x16, x8
	b.hs	.LBB2_40
.LBB2_44:                               //   in Loop: Header=BB2_36 Depth=1
	ldr	x16, [x0, x16, lsl #3]
	mov	w3, #16                         // =0x10
.LBB2_45:                               //   in Loop: Header=BB2_36 Depth=1
	madd	x5, x14, x9, x24
	mov	w4, wzr
.LBB2_46:                               //   Parent Loop BB2_36 Depth=1
                                        // =>  This Inner Loop Header: Depth=2
	ldr	q1, [x12]
	ldr	q2, [x2]
	add	w4, w4, #16
	ldr	q3, [x20]
	ldr	q4, [x16]
	add	x12, x12, x1
	trn1	v5.4s, v1.4s, v2.4s
	trn2	v1.4s, v1.4s, v2.4s
	add	x2, x2, x7
	trn1	v2.4s, v3.4s, v4.4s
	trn2	v3.4s, v3.4s, v4.4s
	add	x20, x20, x17
	cmp	w4, w6
	add	x16, x16, x3
	mov	v4.16b, v5.16b
	mov	v6.16b, v1.16b
	zip2	v1.2d, v1.2d, v3.2d
	mov	v4.d[1], v2.d[0]
	mov	v6.d[1], v3.d[0]
	zip2	v2.2d, v5.2d, v2.2d
	stp	q4, q6, [x5]
	stp	q2, q1, [x5, #32]
	add	x5, x5, #64
	b.lt	.LBB2_46
// %bb.47:                              //   in Loop: Header=BB2_36 Depth=1
	add	x9, x9, #1
	cmp	x9, x10
	b.ne	.LBB2_36
.LBB2_48:
	ldr	x5, [x19, #224]                 // 8-byte Folded Reload
	ldr	x4, [x19, #208]                 // 8-byte Folded Reload
	ldr	x2, [x19, #48]                  // 8-byte Folded Reload
	ldr	w16, [x19, #240]                // 4-byte Folded Reload
	ldr	w12, [x19, #200]                // 4-byte Folded Reload
	ldr	x9, [x19, #192]                 // 8-byte Folded Reload
	cmp	w4, w5
	b.ge	.LBB2_72
// %bb.49:
	sxtw	x14, w9
	cmp	w15, #63
	b.le	.LBB2_63
// %bb.50:
	mov	w9, w4
	str	x14, [x19, #80]                 // 8-byte Folded Spill
	asr	w17, w12, #6
	sxtw	x14, w9
	ubfiz	x12, x6, #2, #32
	lsl	x15, x2, #2
	cmp	w16, #1
	movi	v1.16b, #15
	str	q0, [x19, #32]                  // 16-byte Folded Spill
	nop
	madd	x9, x2, x14, x13
	add	x10, x14, #2
	add	x11, x14, #3
	str	x12, [x19, #120]                // 8-byte Folded Spill
	mov	w12, w5
	madd	x10, x2, x10, x13
	str	x15, [x19, #24]                 // 8-byte Folded Spill
	csinc	w15, w16, wzr, gt
	str	x15, [x19, #112]                // 8-byte Folded Spill
	sxtw	x15, w12
	madd	x11, x2, x11, x13
	add	x9, x9, #514
	add	x12, x9, x17
	stp	x12, x9, [x19, #192]            // 16-byte Folded Spill
	add	x9, x9, x2
	add	x10, x10, #514
	stp	x10, x9, [x19, #176]            // 16-byte Folded Spill
	add	x9, x9, x17
	add	x11, x11, #514
	stp	x9, x11, [x19, #160]            // 16-byte Folded Spill
	add	x9, x10, x17
	str	x9, [x19, #152]                 // 8-byte Folded Spill
	add	x9, x11, x17
	str	x9, [x19, #144]                 // 8-byte Folded Spill
	add	x9, x24, #128
	stp	x9, x15, [x19, #8]              // 16-byte Folded Spill
	b	.LBB2_52
.LBB2_51:                               //   in Loop: Header=BB2_52 Depth=1
	ldr	x9, [x19, #24]                  // 8-byte Folded Reload
	ldr	x10, [x19, #192]                // 8-byte Folded Reload
	ldr	x14, [x19, #64]                 // 8-byte Folded Reload
	ldr	q0, [x19, #32]                  // 16-byte Folded Reload
	ldr	x2, [x19, #48]                  // 8-byte Folded Reload
	add	x10, x10, x9
	add	x14, x14, #4
	str	x10, [x19, #192]                // 8-byte Folded Spill
	ldr	x10, [x19, #160]                // 8-byte Folded Reload
	add	x10, x10, x9
	str	x10, [x19, #160]                // 8-byte Folded Spill
	ldr	x10, [x19, #152]                // 8-byte Folded Reload
	add	x10, x10, x9
	str	x10, [x19, #152]                // 8-byte Folded Spill
	ldr	x10, [x19, #144]                // 8-byte Folded Reload
	add	x10, x10, x9
	str	x10, [x19, #144]                // 8-byte Folded Spill
	ldr	x10, [x19, #200]                // 8-byte Folded Reload
	add	x10, x10, x9
	str	x10, [x19, #200]                // 8-byte Folded Spill
	ldr	x10, [x19, #16]                 // 8-byte Folded Reload
	cmp	x14, x10
	ldr	x10, [x19, #184]                // 8-byte Folded Reload
	add	x10, x10, x9
	str	x10, [x19, #184]                // 8-byte Folded Spill
	ldr	x10, [x19, #176]                // 8-byte Folded Reload
	add	x10, x10, x9
	str	x10, [x19, #176]                // 8-byte Folded Spill
	ldr	x10, [x19, #168]                // 8-byte Folded Reload
	add	x10, x10, x9
	str	x10, [x19, #168]                // 8-byte Folded Spill
	b.ge	.LBB2_72
.LBB2_52:                               // =>This Loop Header: Depth=1
                                        //     Child Loop BB2_54 Depth 2
                                        //       Child Loop BB2_55 Depth 3
                                        //         Child Loop BB2_56 Depth 4
	ldr	x9, [x19, #72]                  // 8-byte Folded Reload
	mov	x25, xzr
	madd	x9, x2, x14, x9
	ldr	h2, [x9]
	add	x9, x9, x2
	ld1	{ v2.h }[1], [x9], x2
	ld1	{ v2.h }[2], [x9], x2
	ldr	x16, [x19, #8]                  // 8-byte Folded Reload
	str	x14, [x19, #64]                 // 8-byte Folded Spill
	ld1	{ v2.h }[3], [x9]
	ldr	x9, [x19, #56]                  // 8-byte Folded Reload
	add	x9, x9, x14, lsl #2
	fcvtl	v2.4s, v2.4h
	str	x9, [x19, #88]                  // 8-byte Folded Spill
	fmul	v0.4s, v2.4s, v0.s[0]
	str	q0, [x19, #96]                  // 16-byte Folded Spill
	b	.LBB2_54
.LBB2_53:                               //   in Loop: Header=BB2_54 Depth=2
	ldp	x10, x9, [x19, #112]            // 16-byte Folded Reload
	add	x25, x25, #1
	cmp	x25, x10
	add	x16, x16, x9
	b.eq	.LBB2_51
.LBB2_54:                               //   Parent Loop BB2_52 Depth=1
                                        // =>  This Loop Header: Depth=2
                                        //       Child Loop BB2_55 Depth 3
                                        //         Child Loop BB2_56 Depth 4
	ldp	x10, x9, [x19, #128]            // 16-byte Folded Reload
	lsl	x28, x25, #2
	ldp	x20, x7, [x19, #168]            // 16-byte Folded Reload
	mov	x14, xzr
	ldp	x6, x5, [x19, #184]             // 16-byte Folded Reload
	movi	v2.2d, #0000000000000000
	mul	x9, x28, x9
	ldp	x23, x22, [x19, #144]           // 16-byte Folded Reload
	ldr	x3, [x19, #200]                 // 8-byte Folded Reload
	ldr	x21, [x19, #160]                // 8-byte Folded Reload
	mov	x27, x16
	movi	v3.2d, #0000000000000000
	movi	v4.2d, #0000000000000000
	movi	v5.2d, #0000000000000000
	add	x24, x10, x9, lsl #2
.LBB2_55:                               //   Parent Loop BB2_52 Depth=1
                                        //     Parent Loop BB2_54 Depth=2
                                        // =>    This Loop Header: Depth=3
                                        //         Child Loop BB2_56 Depth 4
	stp	q4, q3, [x19, #208]             // 32-byte Folded Spill
	mov	x0, xzr
	movi	v18.2d, #0000000000000000
	str	q2, [x19, #240]                 // 16-byte Folded Spill
	movi	v17.2d, #0000000000000000
	movi	v16.2d, #0000000000000000
	movi	v7.2d, #0000000000000000
	mov	x30, x27
.LBB2_56:                               //   Parent Loop BB2_52 Depth=1
                                        //     Parent Loop BB2_54 Depth=2
                                        //       Parent Loop BB2_55 Depth=3
                                        // =>      This Inner Loop Header: Depth=4
	ldrb	w12, [x3, x0]
	ldrb	w26, [x6, x0]
	lsl	x2, x0, #4
	ldrb	w9, [x7, x0]
	ldrb	w10, [x20, x0]
	movi	v19.2d, #0000000000000000
	lsl	w4, w12, #1
	lsl	w11, w26, #1
	ldr	q27, [x5, x2]
	lsl	w15, w9, #1
	lsl	w1, w10, #1
	ldr	q28, [x21, x2]
	ldr	q30, [x22, x2]
	and	x4, x4, #0x1e0
	and	x11, x11, #0x1e0
	and	x15, x15, #0x1e0
	and	x1, x1, #0x1e0
	ldr	q8, [x23, x2]
	add	x4, x13, x4
	add	x11, x13, x11
	add	x15, x13, x15
	add	x1, x13, x1
	ldp	q29, q23, [x4]
	and	v11.16b, v27.16b, v1.16b
	and	v12.16b, v28.16b, v1.16b
	and	v13.16b, v30.16b, v1.16b
	ldp	q31, q24, [x11]
	and	v14.16b, v8.16b, v1.16b
	ldp	q9, q25, [x15]
	movi	v20.2d, #0000000000000000
	ldp	q10, q26, [x1]
	tbl	v15.16b, { v29.16b }, v11.16b
	tbl	v2.16b, { v31.16b }, v12.16b
	movi	v21.2d, #0000000000000000
	movi	v22.2d, #0000000000000000
	tbl	v0.16b, { v9.16b }, v13.16b
	ldp	q4, q6, [x30, #-128]
	tbl	v3.16b, { v10.16b }, v14.16b
	ushr	v27.16b, v27.16b, #4
	ushr	v28.16b, v28.16b, #4
	ushr	v30.16b, v30.16b, #4
	ushr	v8.16b, v8.16b, #4
	and	w11, w12, #0xf
	sdot	v19.4s, v4.16b, v15.4b[0]
	sdot	v20.4s, v4.16b, v2.4b[0]
	and	w12, w26, #0xf
	sdot	v21.4s, v4.16b, v0.4b[0]
	and	w9, w9, #0xf
	and	w10, w10, #0xf
	sdot	v22.4s, v4.16b, v3.4b[0]
	add	w11, w11, #1
	add	w12, w12, #1
	add	w9, w9, #1
	add	w10, w10, #1
	add	x0, x0, #1
	sdot	v19.4s, v6.16b, v15.4b[1]
	sdot	v20.4s, v6.16b, v2.4b[1]
	cmp	x0, #4
	sdot	v21.4s, v6.16b, v0.4b[1]
	sdot	v22.4s, v6.16b, v3.4b[1]
	ldp	q4, q6, [x30, #-96]
	sdot	v19.4s, v4.16b, v15.4b[2]
	sdot	v20.4s, v4.16b, v2.4b[2]
	sdot	v21.4s, v4.16b, v0.4b[2]
	sdot	v22.4s, v4.16b, v3.4b[2]
	tbl	v4.16b, { v23.16b }, v11.16b
	tbl	v11.16b, { v24.16b }, v12.16b
	tbl	v12.16b, { v25.16b }, v13.16b
	tbl	v13.16b, { v26.16b }, v14.16b
	tbl	v23.16b, { v23.16b }, v27.16b
	tbl	v24.16b, { v24.16b }, v28.16b
	tbl	v25.16b, { v25.16b }, v30.16b
	tbl	v26.16b, { v26.16b }, v8.16b
	sdot	v19.4s, v6.16b, v15.4b[3]
	sdot	v20.4s, v6.16b, v2.4b[3]
	sdot	v21.4s, v6.16b, v0.4b[3]
	sdot	v22.4s, v6.16b, v3.4b[3]
	ldp	q0, q2, [x30, #-64]
	tbl	v3.16b, { v31.16b }, v28.16b
	tbl	v6.16b, { v9.16b }, v30.16b
	sdot	v19.4s, v0.16b, v4.4b[0]
	sdot	v20.4s, v0.16b, v11.4b[0]
	sdot	v21.4s, v0.16b, v12.4b[0]
	sdot	v22.4s, v0.16b, v13.4b[0]
	sdot	v19.4s, v2.16b, v4.4b[1]
	sdot	v20.4s, v2.16b, v11.4b[1]
	sdot	v21.4s, v2.16b, v12.4b[1]
	sdot	v22.4s, v2.16b, v13.4b[1]
	ldp	q0, q2, [x30, #-32]
	sdot	v19.4s, v0.16b, v4.4b[2]
	sdot	v20.4s, v0.16b, v11.4b[2]
	sdot	v21.4s, v0.16b, v12.4b[2]
	sdot	v22.4s, v0.16b, v13.4b[2]
	tbl	v0.16b, { v29.16b }, v27.16b
	tbl	v29.16b, { v10.16b }, v8.16b
	sdot	v19.4s, v2.16b, v4.4b[3]
	sdot	v20.4s, v2.16b, v11.4b[3]
	sdot	v21.4s, v2.16b, v12.4b[3]
	sdot	v22.4s, v2.16b, v13.4b[3]
	ldp	q2, q4, [x30]
	sdot	v19.4s, v2.16b, v0.4b[0]
	sdot	v20.4s, v2.16b, v3.4b[0]
	sdot	v21.4s, v2.16b, v6.4b[0]
	sdot	v22.4s, v2.16b, v29.4b[0]
	sdot	v19.4s, v4.16b, v0.4b[1]
	sdot	v20.4s, v4.16b, v3.4b[1]
	sdot	v21.4s, v4.16b, v6.4b[1]
	sdot	v22.4s, v4.16b, v29.4b[1]
	ldp	q2, q4, [x30, #32]
	sdot	v19.4s, v2.16b, v0.4b[2]
	sdot	v20.4s, v2.16b, v3.4b[2]
	sdot	v21.4s, v2.16b, v6.4b[2]
	sdot	v22.4s, v2.16b, v29.4b[2]
	sdot	v19.4s, v4.16b, v0.4b[3]
	sdot	v20.4s, v4.16b, v3.4b[3]
	sdot	v21.4s, v4.16b, v6.4b[3]
	sdot	v22.4s, v4.16b, v29.4b[3]
	ldp	q0, q2, [x30, #64]
	dup	v3.4s, w9
	dup	v4.4s, w10
	sdot	v19.4s, v0.16b, v23.4b[0]
	sdot	v20.4s, v0.16b, v24.4b[0]
	sdot	v21.4s, v0.16b, v25.4b[0]
	sdot	v22.4s, v0.16b, v26.4b[0]
	sdot	v19.4s, v2.16b, v23.4b[1]
	sdot	v20.4s, v2.16b, v24.4b[1]
	sdot	v21.4s, v2.16b, v25.4b[1]
	sdot	v22.4s, v2.16b, v26.4b[1]
	ldp	q0, q2, [x30, #96]
	add	x30, x30, #256
	sdot	v19.4s, v0.16b, v23.4b[2]
	sdot	v20.4s, v0.16b, v24.4b[2]
	sdot	v21.4s, v0.16b, v25.4b[2]
	sdot	v22.4s, v0.16b, v26.4b[2]
	dup	v0.4s, w11
	sdot	v19.4s, v2.16b, v23.4b[3]
	sdot	v20.4s, v2.16b, v24.4b[3]
	sdot	v21.4s, v2.16b, v25.4b[3]
	sdot	v22.4s, v2.16b, v26.4b[3]
	dup	v2.4s, w12
	mla	v18.4s, v19.4s, v0.4s
	mla	v17.4s, v20.4s, v2.4s
	mla	v16.4s, v21.4s, v3.4s
	mla	v7.4s, v22.4s, v4.4s
	b.ne	.LBB2_56
// %bb.57:                              //   in Loop: Header=BB2_55 Depth=3
	lsl	x9, x14, #2
	scvtf	v18.4s, v18.4s
	scvtf	v17.4s, v17.4s
	scvtf	v16.4s, v16.4s
	scvtf	v7.4s, v7.4s
	ldr	q2, [x19, #240]                 // 16-byte Folded Reload
	ldp	q4, q3, [x19, #208]             // 32-byte Folded Reload
	ldr	q19, [x24, x9]
	add	x14, x14, #4
	add	x5, x5, #64
	add	x21, x21, #64
	fmla	v5.4s, v19.4s, v18.4s
	add	x22, x22, #64
	add	x23, x23, #64
	fmla	v4.4s, v19.4s, v17.4s
	fmla	v3.4s, v19.4s, v16.4s
	add	x3, x3, #4
	fmla	v2.4s, v19.4s, v7.4s
	add	x6, x6, #4
	add	x7, x7, #4
	cmp	x14, x17
	add	x20, x20, #4
	add	x27, x27, #1024
	b.lo	.LBB2_55
// %bb.58:                              //   in Loop: Header=BB2_54 Depth=2
	cmp	x28, x8
	b.hs	.LBB2_53
// %bb.59:                              //   in Loop: Header=BB2_54 Depth=2
	zip1	v7.4s, v5.4s, v4.4s
	ldp	x9, x11, [x19, #80]             // 16-byte Folded Reload
	ldr	q0, [x19, #96]                  // 16-byte Folded Reload
	mul	x9, x28, x9
	mov	v7.s[2], v3.s[0]
	mov	v7.s[3], v2.s[0]
	lsl	x10, x9, #2
	orr	x9, x28, #0x1
	cmp	x9, x8
	fmul	v7.4s, v0.4s, v7.4s
	str	q7, [x11, x10]
	b.hs	.LBB2_53
// %bb.60:                              //   in Loop: Header=BB2_54 Depth=2
	trn2	v7.4s, v5.4s, v4.4s
	ldp	x10, x11, [x19, #80]            // 16-byte Folded Reload
	ldr	q0, [x19, #96]                  // 16-byte Folded Reload
	mul	x9, x9, x10
	mov	v7.s[2], v3.s[1]
	mov	v7.s[3], v2.s[1]
	lsl	x10, x9, #2
	orr	x9, x28, #0x2
	cmp	x9, x8
	fmul	v7.4s, v0.4s, v7.4s
	str	q7, [x11, x10]
	b.hs	.LBB2_53
// %bb.61:                              //   in Loop: Header=BB2_54 Depth=2
	zip2	v7.4s, v5.4s, v4.4s
	ldp	x10, x11, [x19, #80]            // 16-byte Folded Reload
	ldr	q0, [x19, #96]                  // 16-byte Folded Reload
	mul	x9, x9, x10
	mov	v7.s[2], v3.s[2]
	mov	v7.s[3], v2.s[2]
	lsl	x10, x9, #2
	orr	x9, x28, #0x3
	cmp	x9, x8
	fmul	v7.4s, v0.4s, v7.4s
	str	q7, [x11, x10]
	b.hs	.LBB2_53
// %bb.62:                              //   in Loop: Header=BB2_54 Depth=2
	uzp2	v6.4s, v5.4s, v4.4s
	ldp	x11, x10, [x19, #80]            // 16-byte Folded Reload
	ldr	q0, [x19, #96]                  // 16-byte Folded Reload
	mul	x9, x9, x11
	uzp2	v5.4s, v6.4s, v5.4s
	mov	v5.s[2], v3.s[3]
	lsl	x9, x9, #2
	mov	v5.s[3], v2.s[3]
	fmul	v3.4s, v0.4s, v5.4s
	str	q3, [x10, x9]
	b	.LBB2_53
.LBB2_63:
	cmp	w16, #1
	add	x15, x14, x14, lsl #1
	movi	v1.2d, #0000000000000000
	ldr	x12, [x19, #56]                 // 8-byte Folded Reload
	csinc	w16, w16, wzr, gt
	sxtw	x9, w4
	sxtw	x10, w5
	lsl	x11, x14, #2
	lsl	x13, x14, #4
	add	x12, x12, w4, sxtw #2
	lsl	x14, x14, #3
	lsl	x15, x15, #2
	ubfiz	x16, x16, #2, #32
	b	.LBB2_65
.LBB2_64:                               //   in Loop: Header=BB2_65 Depth=1
	add	x9, x9, #4
	add	x12, x12, #16
	cmp	x9, x10
	b.ge	.LBB2_72
.LBB2_65:                               // =>This Loop Header: Depth=1
                                        //     Child Loop BB2_67 Depth 2
	ldr	x0, [x19, #72]                  // 8-byte Folded Reload
	mov	x17, xzr
	madd	x0, x2, x9, x0
	ldr	h2, [x0]
	add	x0, x0, x2
	ld1	{ v2.h }[1], [x0], x2
	ld1	{ v2.h }[2], [x0], x2
	ld1	{ v2.h }[3], [x0]
	mov	x0, x12
	fcvtl	v2.4s, v2.4h
	fmul	v2.4s, v2.4s, v0.s[0]
	fmul	v2.4s, v2.4s, v1.4s
	b	.LBB2_67
.LBB2_66:                               //   in Loop: Header=BB2_67 Depth=2
	add	x17, x17, #4
	add	x0, x0, x13
	cmp	x16, x17
	b.eq	.LBB2_64
.LBB2_67:                               //   Parent Loop BB2_65 Depth=1
                                        // =>  This Inner Loop Header: Depth=2
	cmp	x17, x8
	b.hs	.LBB2_66
// %bb.68:                              //   in Loop: Header=BB2_67 Depth=2
	add	x1, x17, #1
	str	q2, [x0]
	cmp	x1, x8
	b.hs	.LBB2_66
// %bb.69:                              //   in Loop: Header=BB2_67 Depth=2
	add	x1, x17, #2
	str	q2, [x0, x11]
	cmp	x1, x8
	b.hs	.LBB2_66
// %bb.70:                              //   in Loop: Header=BB2_67 Depth=2
	add	x1, x17, #3
	str	q2, [x0, x14]
	cmp	x1, x8
	b.hs	.LBB2_66
// %bb.71:                              //   in Loop: Header=BB2_67 Depth=2
	str	q2, [x0, x15]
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
	.size	nvqb_lane3, .Lfunc_end2-nvqb_lane3
