nvqb_rq1:                               // @nvqb_rq1
	.cfi_startproc
// %bb.0:
	sub	sp, sp, #224
	.cfi_def_cfa_offset 224
	stp	d15, d14, [sp, #64]             // 16-byte Folded Spill
	stp	d13, d12, [sp, #80]             // 16-byte Folded Spill
	stp	d11, d10, [sp, #96]             // 16-byte Folded Spill
	stp	d9, d8, [sp, #112]              // 16-byte Folded Spill
	stp	x29, x30, [sp, #128]            // 16-byte Folded Spill
	stp	x28, x27, [sp, #144]            // 16-byte Folded Spill
	stp	x26, x25, [sp, #160]            // 16-byte Folded Spill
	stp	x24, x23, [sp, #176]            // 16-byte Folded Spill
	stp	x22, x21, [sp, #192]            // 16-byte Folded Spill
	stp	x20, x19, [sp, #208]            // 16-byte Folded Spill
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
                                        // kill: def $w4 killed $w4 def $x4
                                        // kill: def $w3 killed $w3 def $x3
	cmp	w3, w4
                                        // kill: def $s0 killed $s0 def $q0
	stp	x1, x2, [sp, #24]               // 16-byte Folded Spill
	b.ge	.LBB3_10
// %bb.1:
	ldr	w10, [x0, #8]
	ldp	x12, x16, [x0, #16]
	sxtw	x1, w4
	add	w8, w10, #63
	cmp	w10, #0
	csel	w9, w8, w10, lt
	sxtw	x8, w3
	cmp	w10, #63
	add	x10, x12, #512
	b.le	.LBB3_8
// %bb.2:
	add	x11, x8, #3
	madd	x15, x16, x8, x12
	add	x13, x8, #2
	movi	v1.16b, #15
	movi	v2.4h, #15
	movi	v3.4h, #1
	madd	x11, x16, x11, x12
	lsl	x14, x16, #2
	stp	x16, x1, [sp, #8]               // 16-byte Folded Spill
	nop
	madd	x17, x16, x13, x12
	sbfx	x13, x9, #6, #26
	add	x15, x15, #514
	add	x3, x15, x16
	add	x0, x15, x13
	add	x30, x11, #514
	add	x4, x3, x13
	add	x6, x30, x13
	add	x17, x17, #514
	add	x5, x17, x13
.LBB3_3:                                // =>This Loop Header: Depth=1
                                        //     Child Loop BB3_4 Depth 2
                                        //       Child Loop BB3_5 Depth 3
	madd	x1, x16, x8, x10
	add	x9, x16, x16
	ldr	x16, [sp, #24]                  // 8-byte Folded Reload
	mov	x24, xzr
	mov	x20, x3
	movi	v4.2d, #0000000000000000
	ldr	x11, [x16, #144]
	ldr	x19, [x16, #272]
	mov	x22, x15
	mov	x23, x6
	mov	x25, x5
	mov	x26, x4
	add	x2, x11, #32
	mov	x28, x0
	mov	x29, x17
	add	x9, x1, x9
	str	x30, [sp, #56]                  // 8-byte Folded Spill
	stp	x9, x1, [sp, #40]               // 16-byte Folded Spill
.LBB3_4:                                //   Parent Loop BB3_3 Depth=1
                                        // =>  This Loop Header: Depth=2
                                        //       Child Loop BB3_5 Depth 3
	mov	x9, xzr
	movi	v5.2d, #0000000000000000
	mov	x27, x2
.LBB3_5:                                //   Parent Loop BB3_3 Depth=1
                                        //     Parent Loop BB3_4 Depth=2
                                        // =>    This Inner Loop Header: Depth=3
	ldrb	w1, [x22, x9]
	lsl	x7, x9, #4
	ldrb	w21, [x20, x9]
	ldrb	w11, [x29, x9]
	movi	v31.2d, #0000000000000000
	movi	v11.2d, #0000000000000000
	lsl	x16, x1, #1
	fmov	s6, w1
	ldr	q7, [x28, x7]
	ldrb	w1, [x30, x9]
	ldr	q16, [x26, x7]
	ldr	q18, [x25, x7]
	and	x16, x16, #0x1e0
	and	v19.16b, v7.16b, v1.16b
	ushr	v20.16b, v7.16b, #4
	mov	v6.h[1], w21
	lsl	x21, x21, #1
	add	x16, x12, x16
	ldp	q21, q22, [x16]
	ldr	q26, [x23, x7]
	and	x16, x21, #0x1e0
	lsl	x21, x11, #1
	and	v7.16b, v16.16b, v1.16b
	add	x16, x12, x16
	ushr	v17.16b, v16.16b, #4
	and	v16.16b, v18.16b, v1.16b
	tbl	v24.16b, { v21.16b }, v19.16b
	tbl	v19.16b, { v22.16b }, v19.16b
	tbl	v21.16b, { v21.16b }, v20.16b
	tbl	v20.16b, { v22.16b }, v20.16b
	ldp	q23, q22, [x16]
	and	x16, x21, #0x1e0
	lsl	x21, x1, #1
	and	v29.16b, v26.16b, v1.16b
	add	x16, x12, x16
	ushr	v30.16b, v26.16b, #4
	movi	v26.2d, #0000000000000000
	ldp	q27, q28, [x16]
	and	x16, x21, #0x1e0
	add	x16, x12, x16
	tbl	v25.16b, { v23.16b }, v7.16b
	movi	v13.2d, #0000000000000000
	ldp	q8, q10, [x16]
	ushr	v18.16b, v18.16b, #4
	tbl	v9.16b, { v27.16b }, v16.16b
	ldp	q14, q15, [x27, #-32]
	tbl	v23.16b, { v23.16b }, v17.16b
	tbl	v7.16b, { v22.16b }, v7.16b
	tbl	v17.16b, { v22.16b }, v17.16b
	tbl	v12.16b, { v8.16b }, v29.16b
	tbl	v27.16b, { v27.16b }, v18.16b
	tbl	v8.16b, { v8.16b }, v30.16b
	sdot	v26.4s, v24.16b, v14.16b
	movi	v24.2d, #0000000000000000
	sdot	v31.4s, v25.16b, v14.16b
	movi	v25.2d, #0000000000000000
	sdot	v11.4s, v9.16b, v14.16b
	movi	v9.2d, #0000000000000000
	mov	v6.h[2], w11
	tbl	v16.16b, { v28.16b }, v16.16b
	tbl	v18.16b, { v28.16b }, v18.16b
	sdot	v13.4s, v12.16b, v14.16b
	movi	v12.2d, #0000000000000000
	add	x9, x9, #1
	ldp	q14, q22, [x27], #64
	sdot	v26.4s, v19.16b, v15.16b
	sdot	v31.4s, v7.16b, v15.16b
	cmp	x9, #4
	mov	v6.h[3], w1
	sdot	v11.4s, v16.16b, v15.16b
	sdot	v24.4s, v21.16b, v14.16b
	sdot	v25.4s, v23.16b, v14.16b
	tbl	v21.16b, { v10.16b }, v29.16b
	tbl	v23.16b, { v10.16b }, v30.16b
	sdot	v9.4s, v27.16b, v14.16b
	sdot	v12.4s, v8.16b, v14.16b
	and	v6.8b, v6.8b, v2.8b
	sdot	v24.4s, v20.16b, v22.16b
	sdot	v25.4s, v17.16b, v22.16b
	sdot	v13.4s, v21.16b, v15.16b
	sdot	v9.4s, v18.16b, v22.16b
	sdot	v12.4s, v23.16b, v22.16b
	add	v6.4h, v6.4h, v3.4h
	add	v7.4s, v24.4s, v26.4s
	add	v16.4s, v25.4s, v31.4s
	add	v17.4s, v9.4s, v11.4s
	add	v18.4s, v12.4s, v13.4s
	ushll	v6.4s, v6.4h, #0
	addp	v7.4s, v7.4s, v16.4s
	addp	v16.4s, v17.4s, v18.4s
	addp	v7.4s, v7.4s, v16.4s
	mla	v5.4s, v7.4s, v6.4s
	b.ne	.LBB3_5
// %bb.6:                               //   in Loop: Header=BB3_4 Depth=2
	scvtf	v5.4s, v5.4s
	ldr	s6, [x19, x24]
	add	x24, x24, #4
	add	x30, x30, #4
	add	x29, x29, #4
	add	x2, x2, #256
	add	x28, x28, #64
	add	x26, x26, #64
	add	x25, x25, #64
	add	x23, x23, #64
	cmp	x24, x13
	add	x22, x22, #4
	fmla	v4.4s, v5.4s, v6.s[0]
	add	x20, x20, #4
	b.lt	.LBB3_4
// %bb.7:                               //   in Loop: Header=BB3_3 Depth=1
	ldp	x9, x30, [sp, #48]              // 16-byte Folded Reload
	add	x17, x17, x14
	ldp	x16, x1, [sp, #8]               // 16-byte Folded Reload
	add	x0, x0, x14
	add	x4, x4, x14
	add	x5, x5, x14
	add	x6, x6, x14
	ldr	h5, [x9]
	add	x30, x30, x14
	add	x15, x15, x14
	add	x9, x9, x16
	add	x3, x3, x14
	ld1	{ v5.h }[1], [x9]
	ldp	x11, x9, [sp, #32]              // 16-byte Folded Reload
	ld1	{ v5.h }[2], [x9], x16
	ld1	{ v5.h }[3], [x9]
	lsl	x9, x8, #2
	add	x8, x8, #4
	cmp	x8, x1
	fcvtl	v5.4s, v5.4h
	fmul	v5.4s, v5.4s, v0.s[0]
	fmul	v4.4s, v4.4s, v5.4s
	str	q4, [x11, x9]
	b.lt	.LBB3_3
	b	.LBB3_10
.LBB3_8:
	mul	x9, x16, x8
	add	x11, x8, #2
	add	x12, x8, #3
	movi	v1.2d, #0000000000000000
	ldr	x14, [sp, #32]                  // 8-byte Folded Reload
	lsl	x13, x16, #2
	mul	x11, x16, x11
	add	x14, x14, x8, lsl #2
	mul	x12, x16, x12
	add	x15, x16, x9
.LBB3_9:                                // =>This Inner Loop Header: Depth=1
	ldr	h2, [x10, x9]
	add	x16, x10, x15
	add	x8, x8, #4
	cmp	x8, x1
	ld1	{ v2.h }[1], [x16]
	add	x16, x10, x11
	ld1	{ v2.h }[2], [x16]
	add	x16, x10, x12
	add	x10, x10, x13
	ld1	{ v2.h }[3], [x16]
	fcvtl	v2.4s, v2.4h
	fmul	v2.4s, v2.4s, v0.s[0]
	fmul	v2.4s, v2.4s, v1.4s
	str	q2, [x14], #16
	b.lt	.LBB3_9
.LBB3_10:
	ldp	x20, x19, [sp, #208]            // 16-byte Folded Reload
	ldp	x22, x21, [sp, #192]            // 16-byte Folded Reload
	ldp	x24, x23, [sp, #176]            // 16-byte Folded Reload
	ldp	x26, x25, [sp, #160]            // 16-byte Folded Reload
	ldp	x28, x27, [sp, #144]            // 16-byte Folded Reload
	ldp	x29, x30, [sp, #128]            // 16-byte Folded Reload
	ldp	d9, d8, [sp, #112]              // 16-byte Folded Reload
	ldp	d11, d10, [sp, #96]             // 16-byte Folded Reload
	ldp	d13, d12, [sp, #80]             // 16-byte Folded Reload
	ldp	d15, d14, [sp, #64]             // 16-byte Folded Reload
	add	sp, sp, #224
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
.Lfunc_end3:
	.size	nvqb_rq1, .Lfunc_end3-nvqb_rq1
