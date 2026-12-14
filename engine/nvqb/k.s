	.file	"nvqb_check.c"
	.text
	.globl	nvq2_rows_batch                 // -- Begin function nvq2_rows_batch
	.p2align	2
	.type	nvq2_rows_batch,@function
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
	.cfi_remember_state
	sub	sp, sp, #368
	fmov	s12, s0
	mov	w19, w5
	mov	w25, w4
	mov	w20, w3
	mov	x21, x2
	mov	x22, x1
	tst	w4, #0x3
	mov	x23, x0
	stur	q12, [x29, #-160]               // 16-byte Folded Spill
	b.eq	.LBB0_3
// %bb.1:
	cmp	w19, w25
	b.le	.LBB0_39
.LBB0_2:                                // =>This Inner Loop Header: Depth=1
	fmov	s0, s12
	mov	x0, x23
	mov	x1, x22
	mov	x2, x21
	mov	w3, w20
	mov	w4, w25
	bl	nvqb_row_scalar
	ldur	q12, [x29, #-160]               // 16-byte Folded Reload
	add	w25, w25, #1
	cmp	w19, w25
	b.ne	.LBB0_2
	b	.LBB0_39
.LBB0_3:
	adrp	x8, .L_MergedGlobals
	ldr	w11, [x22, #8]
	sub	w9, w19, w25
	ldr	w8, [x8, :lo12:.L_MergedGlobals]
	str	w9, [sp, #116]                  // 4-byte Folded Spill
	and	w9, w9, #0xfffffffc
	add	w5, w9, w25
	stp	x22, x20, [sp, #24]             // 16-byte Folded Spill
	cmp	w11, w8
	str	x23, [sp, #128]                 // 8-byte Folded Spill
	str	w19, [sp, #12]                  // 4-byte Folded Spill
	str	x5, [sp, #16]                   // 8-byte Folded Spill
	b.ge	.LBB0_31
// %bb.4:
	cmp	w11, #1
	b.lt	.LBB0_37
// %bb.5:
	ldr	x10, [sp, #24]                  // 8-byte Folded Reload
	adrp	x8, nvqb_small
	sxtw	x12, w25
	ldr	w8, [x8, :lo12:nvqb_small]
	str	x21, [sp, #104]                 // 8-byte Folded Spill
	ldr	x9, [x10, #152]
	ldr	x14, [x10, #280]
	str	x12, [sp, #64]                  // 8-byte Folded Spill
	str	x9, [sp, #80]                   // 8-byte Folded Spill
	ldr	x9, [sp, #32]                   // 8-byte Folded Reload
	sxtw	x30, w9
	ldr	x9, [sp, #16]                   // 8-byte Folded Reload
	sxtw	x19, w9
	add	x9, x10, #144
	str	x30, [sp, #184]                 // 8-byte Folded Spill
	str	x9, [sp, #144]                  // 8-byte Folded Spill
	add	x9, x10, #272
	str	x9, [sp, #136]                  // 8-byte Folded Spill
	sub	x9, x11, #1
	stp	x9, x11, [sp, #88]              // 16-byte Folded Spill
	stur	x19, [x29, #-168]               // 8-byte Folded Spill
	cbz	w8, .LBB0_40
// %bb.6:
	lsl	x8, x12, #2
	movi	v13.16b, #15
	movi	v14.4h, #15
	movi	v15.4h, #1
	add	x10, x12, #1
	mov	x13, xzr
	add	x9, x8, x30, lsl #2
	add	x8, x21, x8
	str	x8, [sp, #176]                  // 8-byte Folded Spill
	lsl	x8, x30, #3
	str	x8, [sp, #72]                   // 8-byte Folded Spill
	add	x8, x12, #2
	stp	x8, x10, [sp, #48]              // 16-byte Folded Spill
	add	x8, x12, #3
	str	x8, [sp, #40]                   // 8-byte Folded Spill
	add	x8, x21, x9
	str	x8, [sp, #168]                  // 8-byte Folded Spill
	b	.LBB0_8
.LBB0_7:                                //   in Loop: Header=BB0_8 Depth=1
	ldp	x8, x30, [sp, #176]             // 16-byte Folded Reload
	ldr	x9, [sp, #72]                   // 8-byte Folded Reload
	ldr	x13, [sp, #120]                 // 8-byte Folded Reload
	ldp	x11, x21, [sp, #96]             // 16-byte Folded Reload
	add	x8, x8, x9
	add	x13, x13, #2
	str	x8, [sp, #176]                  // 8-byte Folded Spill
	ldr	x8, [sp, #168]                  // 8-byte Folded Reload
	cmp	x13, x11
	add	x8, x8, x9
	str	x8, [sp, #168]                  // 8-byte Folded Spill
	b.hs	.LBB0_37
.LBB0_8:                                // =>This Loop Header: Depth=1
                                        //     Child Loop BB0_30 Depth 2
                                        //     Child Loop BB0_22 Depth 2
                                        //       Child Loop BB0_23 Depth 3
                                        //         Child Loop BB0_24 Depth 4
                                        //     Child Loop BB0_28 Depth 2
                                        //     Child Loop BB0_14 Depth 2
                                        //       Child Loop BB0_15 Depth 3
                                        //         Child Loop BB0_16 Depth 4
	orr	x8, x13, #0x1
	cmp	x8, x11
	b.hs	.LBB0_10
// %bb.9:                               //   in Loop: Header=BB0_8 Depth=1
	ldr	x9, [sp, #144]                  // 8-byte Folded Reload
	ldr	x9, [x9, x8, lsl #3]
	str	x9, [sp, #80]                   // 8-byte Folded Spill
	ldr	x9, [sp, #136]                  // 8-byte Folded Reload
	ldr	x14, [x9, x8, lsl #3]
.LBB0_10:                               //   in Loop: Header=BB0_8 Depth=1
	mul	x8, x13, x30
	ldr	x9, [sp, #144]                  // 8-byte Folded Reload
	str	x13, [sp, #120]                 // 8-byte Folded Spill
	ldr	x10, [x9, x13, lsl #3]
	ldp	x11, x9, [sp, #128]             // 16-byte Folded Reload
	add	x8, x21, x8, lsl #2
	ldp	x7, x23, [x11, #16]
	ldr	x27, [x9, x13, lsl #3]
	stur	x8, [x29, #-192]                // 8-byte Folded Spill
	ldr	x8, [sp, #88]                   // 8-byte Folded Reload
	add	x5, x7, #512
	cmp	x13, x8
	stp	x23, x5, [x29, #-184]           // 16-byte Folded Spill
	b.ge	.LBB0_19
// %bb.11:                              //   in Loop: Header=BB0_8 Depth=1
	ldr	w8, [sp, #116]                  // 4-byte Folded Reload
	cmp	w8, #4
	b.lt	.LBB0_7
// %bb.12:                              //   in Loop: Header=BB0_8 Depth=1
	ldr	x8, [sp, #128]                  // 8-byte Folded Reload
	ldr	w9, [x8, #8]
	add	w8, w9, #63
	cmp	w9, #0
	csel	w8, w8, w9, lt
	cmp	w9, #63
	b.le	.LBB0_27
// %bb.13:                              //   in Loop: Header=BB0_8 Depth=1
	ldp	x11, x20, [sp, #56]             // 16-byte Folded Reload
	sbfx	x30, x8, #6, #26
	ldp	x13, x12, [sp, #40]             // 16-byte Folded Reload
	add	x15, x7, #514
	ldr	x8, [sp, #80]                   // 8-byte Folded Reload
	lsl	x4, x23, #2
	mul	x9, x20, x23
	add	x8, x8, #32
	mul	x11, x11, x23
	str	x8, [sp, #160]                  // 8-byte Folded Spill
	add	x8, x15, x30
	mul	x12, x12, x23
	add	x3, x15, x9
	add	x6, x8, x9
	add	x9, x10, #32
	mul	x13, x13, x23
	str	x9, [sp, #152]                  // 8-byte Folded Spill
	add	x16, x15, x11
	add	x17, x8, x11
	add	x0, x15, x12
	add	x10, x8, x12
	add	x1, x15, x13
	add	x21, x8, x13
.LBB0_14:                               //   Parent Loop BB0_8 Depth=1
                                        // =>  This Loop Header: Depth=2
                                        //       Child Loop BB0_15 Depth 3
                                        //         Child Loop BB0_16 Depth 4
	madd	x13, x20, x23, x5
	movi	v2.2d, #0000000000000000
	movi	v4.2d, #0000000000000000
	add	x12, x23, x23
	ldp	x19, x23, [sp, #152]            // 16-byte Folded Reload
	mov	x22, xzr
	mov	x2, x10
	mov	x8, x21
	mov	x15, x17
	mov	x9, x6
	mov	x11, x1
	mov	x5, x16
	str	x0, [sp, #216]                  // 8-byte Folded Spill
	add	x12, x13, x12
	stp	x13, x1, [sp, #200]             // 16-byte Folded Spill
	str	x12, [sp, #192]                 // 8-byte Folded Spill
	mov	x12, x0
	stp	x16, x3, [x29, #-208]           // 16-byte Folded Spill
.LBB0_15:                               //   Parent Loop BB0_8 Depth=1
                                        //     Parent Loop BB0_14 Depth=2
                                        // =>    This Loop Header: Depth=3
                                        //         Child Loop BB0_16 Depth 4
	movi	v18.2d, #0000000000000000
	movi	v7.2d, #0000000000000000
	mov	x26, xzr
	mov	x16, x19
	mov	x28, x23
	stp	q4, q2, [x29, #-144]            // 32-byte Folded Spill
.LBB0_16:                               //   Parent Loop BB0_8 Depth=1
                                        //     Parent Loop BB0_14 Depth=2
                                        //       Parent Loop BB0_15 Depth=3
                                        // =>      This Inner Loop Header: Depth=4
	ldrb	w24, [x3, x26]
	ldrb	w25, [x5, x26]
	lsl	x13, x26, #4
	ldrb	w0, [x12, x26]
	movi	v20.2d, #0000000000000000
	movi	v21.2d, #0000000000000000
	lsl	x1, x24, #1
	fmov	s16, w24
	lsl	x24, x25, #1
	ldr	q1, [x9, x13]
	ldr	q0, [x15, x13]
	ldr	q19, [x2, x13]
	and	x1, x1, #0x1e0
	ldr	q22, [x8, x13]
	ldrb	w13, [x11, x26]
	and	x24, x24, #0x1e0
	add	x1, x7, x1
	and	v31.16b, v1.16b, v13.16b
	add	x24, x7, x24
	ldp	q23, q24, [x1]
	lsl	x1, x0, #1
	ldp	q25, q26, [x24]
	lsl	x24, x13, #1
	and	v8.16b, v0.16b, v13.16b
	and	v10.16b, v19.16b, v13.16b
	and	x1, x1, #0x1e0
	and	v12.16b, v22.16b, v13.16b
	tbl	v14.16b, { v23.16b }, v31.16b
	and	x24, x24, #0x1e0
	add	x1, x7, x1
	movi	v28.2d, #0000000000000000
	add	x24, x7, x24
	ldp	q29, q11, [x1]
	ldp	q30, q27, [x24]
	tbl	v15.16b, { v25.16b }, v8.16b
	movi	v9.2d, #0000000000000000
	stp	q1, q0, [x29, #-112]            // 32-byte Folded Spill
	movi	v1.2d, #0000000000000000
	tbl	v3.16b, { v29.16b }, v10.16b
	ldp	q0, q6, [x16, #-32]
	tbl	v4.16b, { v30.16b }, v12.16b
	movi	v2.2d, #0000000000000000
	movi	v13.2d, #0000000000000000
	movi	v5.2d, #0000000000000000
	ushr	v22.16b, v22.16b, #4
	mov	v16.h[1], w25
	sdot	v20.4s, v14.16b, v0.16b
	sdot	v21.4s, v15.16b, v0.16b
	add	x26, x26, #1
	sdot	v28.4s, v3.16b, v0.16b
	cmp	x26, #4
	sdot	v9.4s, v4.16b, v0.16b
	ldp	q17, q0, [x28, #-32]
	mov	v16.h[2], w0
	sdot	v1.4s, v3.16b, v17.16b
	sdot	v2.4s, v4.16b, v17.16b
	sdot	v13.4s, v14.16b, v17.16b
	ldp	q3, q4, [x29, #-112]            // 32-byte Folded Reload
	sdot	v5.4s, v15.16b, v17.16b
	ushr	v17.16b, v19.16b, #4
	tbl	v19.16b, { v24.16b }, v31.16b
	tbl	v31.16b, { v26.16b }, v8.16b
	tbl	v8.16b, { v11.16b }, v10.16b
	movi	v14.4h, #15
	mov	v16.h[3], w13
	ushr	v3.16b, v3.16b, #4
	ushr	v4.16b, v4.16b, #4
	movi	v15.4h, #1
	sdot	v20.4s, v19.16b, v6.16b
	sdot	v21.4s, v31.16b, v6.16b
	sdot	v13.4s, v19.16b, v0.16b
	tbl	v23.16b, { v23.16b }, v3.16b
	tbl	v3.16b, { v24.16b }, v3.16b
	tbl	v24.16b, { v27.16b }, v12.16b
	tbl	v25.16b, { v25.16b }, v4.16b
	tbl	v4.16b, { v26.16b }, v4.16b
	tbl	v26.16b, { v29.16b }, v17.16b
	tbl	v29.16b, { v30.16b }, v22.16b
	sdot	v28.4s, v8.16b, v6.16b
	sdot	v5.4s, v31.16b, v0.16b
	sdot	v1.4s, v8.16b, v0.16b
	tbl	v17.16b, { v11.16b }, v17.16b
	and	v16.8b, v16.8b, v14.8b
	sdot	v9.4s, v24.16b, v6.16b
	sdot	v2.4s, v24.16b, v0.16b
	tbl	v6.16b, { v27.16b }, v22.16b
	ldp	q0, q19, [x16], #64
	sdot	v20.4s, v23.16b, v0.16b
	sdot	v21.4s, v25.16b, v0.16b
	sdot	v28.4s, v26.16b, v0.16b
	sdot	v9.4s, v29.16b, v0.16b
	ldp	q22, q0, [x28], #64
	sdot	v20.4s, v3.16b, v19.16b
	sdot	v21.4s, v4.16b, v19.16b
	sdot	v28.4s, v17.16b, v19.16b
	sdot	v13.4s, v23.16b, v22.16b
	sdot	v5.4s, v25.16b, v22.16b
	sdot	v1.4s, v26.16b, v22.16b
	sdot	v2.4s, v29.16b, v22.16b
	sdot	v9.4s, v6.16b, v19.16b
	sdot	v13.4s, v3.16b, v0.16b
	sdot	v5.4s, v4.16b, v0.16b
	sdot	v1.4s, v17.16b, v0.16b
	sdot	v2.4s, v6.16b, v0.16b
	add	v0.4h, v16.4h, v15.4h
	addp	v3.4s, v20.4s, v21.4s
	addp	v4.4s, v28.4s, v9.4s
	addp	v5.4s, v13.4s, v5.4s
	ushll	v0.4s, v0.4h, #0
	movi	v13.16b, #15
	addp	v1.4s, v1.4s, v2.4s
	addp	v2.4s, v3.4s, v4.4s
	addp	v1.4s, v5.4s, v1.4s
	mla	v7.4s, v2.4s, v0.4s
	mla	v18.4s, v1.4s, v0.4s
	b.ne	.LBB0_16
// %bb.17:                              //   in Loop: Header=BB0_15 Depth=3
	scvtf	v0.4s, v7.4s
	scvtf	v1.4s, v18.4s
	ldr	s2, [x27, x22]
	ldur	q4, [x29, #-144]                // 16-byte Folded Reload
	ldr	s3, [x14, x22]
	add	x22, x22, #4
	add	x3, x3, #4
	add	x5, x5, #4
	add	x12, x12, #4
	add	x23, x23, #256
	add	x11, x11, #4
	add	x9, x9, #64
	fmla	v4.4s, v0.4s, v2.s[0]
	ldur	q2, [x29, #-128]                // 16-byte Folded Reload
	add	x15, x15, #64
	cmp	x22, x30
	add	x19, x19, #256
	add	x8, x8, #64
	fmla	v2.4s, v1.4s, v3.s[0]
	add	x2, x2, #64
	b.lt	.LBB0_15
// %bb.18:                              //   in Loop: Header=BB0_14 Depth=2
	ldr	x8, [sp, #200]                  // 8-byte Folded Reload
	ldur	x23, [x29, #-184]               // 8-byte Folded Reload
	add	x6, x6, x4
	add	x17, x17, x4
	add	x21, x21, x4
	add	x10, x10, x4
	ldr	h0, [x8]
	add	x8, x8, x23
	ld1	{ v0.h }[1], [x8]
	ldp	x9, x8, [sp, #184]              // 16-byte Folded Reload
	ld1	{ v0.h }[2], [x8], x23
	ldur	q12, [x29, #-160]               // 16-byte Folded Reload
	ldp	x1, x0, [sp, #208]              // 16-byte Folded Reload
	ldur	x16, [x29, #-208]               // 8-byte Folded Reload
	ldp	x5, x19, [x29, #-176]           // 16-byte Folded Reload
	lsl	x9, x9, #2
	ld1	{ v0.h }[3], [x8]
	ldp	x3, x8, [x29, #-200]            // 16-byte Folded Reload
	add	x16, x16, x4
	add	x0, x0, x4
	add	x1, x1, x4
	fcvtl	v0.4s, v0.4h
	add	x8, x8, x20, lsl #2
	add	x20, x20, #4
	add	x3, x3, x4
	cmp	x20, x19
	fmul	v0.4s, v0.4s, v12.s[0]
	fmul	v1.4s, v4.4s, v0.4s
	fmul	v0.4s, v2.4s, v0.4s
	str	q1, [x8]
	str	q0, [x8, x9]
	b.lt	.LBB0_14
	b	.LBB0_7
.LBB0_19:                               //   in Loop: Header=BB0_8 Depth=1
	ldr	w8, [sp, #116]                  // 4-byte Folded Reload
	cmp	w8, #4
	b.lt	.LBB0_7
// %bb.20:                              //   in Loop: Header=BB0_8 Depth=1
	ldr	x8, [sp, #128]                  // 8-byte Folded Reload
	ldr	x15, [sp, #64]                  // 8-byte Folded Reload
	ldr	w8, [x8, #8]
	mul	x11, x15, x23
	add	w9, w8, #63
	cmp	w8, #0
	csel	w9, w9, w8, lt
	cmp	w8, #63
	lsl	x8, x23, #2
	b.le	.LBB0_29
// %bb.21:                              //   in Loop: Header=BB0_8 Depth=1
	ldp	x13, x12, [sp, #48]             // 16-byte Folded Reload
	sbfx	x9, x9, #6, #26
	ldr	x16, [sp, #40]                  // 8-byte Folded Reload
	add	x1, x7, #514
	add	x10, x10, #32
	str	x10, [sp, #216]                 // 8-byte Folded Spill
	add	x10, x1, x9
	add	x26, x1, x11
	mul	x12, x12, x23
	add	x3, x10, x11
	mul	x13, x13, x23
	mul	x0, x16, x23
	add	x24, x1, x12
	add	x2, x10, x12
	add	x16, x1, x13
	add	x17, x10, x13
	mov	x13, x15
	add	x21, x10, x0
	add	x4, x1, x0
.LBB0_22:                               //   Parent Loop BB0_8 Depth=1
                                        // =>  This Loop Header: Depth=2
                                        //       Child Loop BB0_23 Depth 3
                                        //         Child Loop BB0_24 Depth 4
	madd	x11, x13, x23, x5
	add	x10, x23, x23
	ldr	x12, [sp, #216]                 // 8-byte Folded Reload
	mov	x28, xzr
	movi	v4.2d, #0000000000000000
	mov	x5, x4
	mov	x6, x3
	mov	x19, x2
	mov	x20, x17
	stur	x21, [x29, #-144]               // 8-byte Folded Spill
	mov	x23, x16
	stur	x16, [x29, #-128]               // 8-byte Folded Spill
	add	x10, x11, x10
	stur	x24, [x29, #-112]               // 8-byte Folded Spill
	stp	x10, x11, [x29, #-208]          // 16-byte Folded Spill
	stur	x26, [x29, #-96]                // 8-byte Folded Spill
.LBB0_23:                               //   Parent Loop BB0_8 Depth=1
                                        //     Parent Loop BB0_22 Depth=2
                                        // =>    This Loop Header: Depth=3
                                        //         Child Loop BB0_24 Depth 4
	mov	x30, xzr
	movi	v5.2d, #0000000000000000
	mov	x22, x12
.LBB0_24:                               //   Parent Loop BB0_8 Depth=1
                                        //     Parent Loop BB0_22 Depth=2
                                        //       Parent Loop BB0_23 Depth=3
                                        // =>      This Inner Loop Header: Depth=4
	ldrb	w0, [x26, x30]
	lsl	x10, x30, #4
	ldrb	w1, [x24, x30]
	ldrb	w25, [x23, x30]
	ldrb	w11, [x5, x30]
	movi	v18.2d, #0000000000000000
	lsl	x15, x0, #1
	ldr	q6, [x6, x10]
	ldr	q7, [x19, x10]
	ldr	q16, [x20, x10]
	lsl	x16, x1, #1
	ldr	q17, [x21, x10]
	and	x15, x15, #0x1e0
	lsl	x10, x25, #1
	and	v0.16b, v6.16b, v13.16b
	add	x15, x7, x15
	and	x16, x16, #0x1e0
	and	v2.16b, v7.16b, v13.16b
	ldp	q1, q3, [x15]
	lsl	x15, x11, #1
	and	x10, x10, #0x1e0
	add	x16, x7, x16
	and	v22.16b, v16.16b, v13.16b
	and	x15, x15, #0x1e0
	add	x10, x7, x10
	and	v24.16b, v17.16b, v13.16b
	add	x15, x7, x15
	ldp	q23, q20, [x10]
	ldp	q25, q19, [x16]
	tbl	v27.16b, { v1.16b }, v0.16b
	ldp	q26, q21, [x15]
	movi	v31.2d, #0000000000000000
	ldp	q10, q11, [x22, #-32]
	tbl	v29.16b, { v23.16b }, v22.16b
	tbl	v28.16b, { v25.16b }, v2.16b
	movi	v8.2d, #0000000000000000
	movi	v9.2d, #0000000000000000
	tbl	v30.16b, { v26.16b }, v24.16b
	tbl	v0.16b, { v3.16b }, v0.16b
	tbl	v2.16b, { v19.16b }, v2.16b
	sdot	v18.4s, v27.16b, v10.16b
	fmov	s27, w0
	tbl	v22.16b, { v20.16b }, v22.16b
	tbl	v24.16b, { v21.16b }, v24.16b
	ushr	v6.16b, v6.16b, #4
	ushr	v7.16b, v7.16b, #4
	sdot	v31.4s, v28.16b, v10.16b
	sdot	v8.4s, v29.16b, v10.16b
	ushr	v16.16b, v16.16b, #4
	sdot	v9.4s, v30.16b, v10.16b
	ushr	v17.16b, v17.16b, #4
	mov	v27.h[1], w1
	tbl	v1.16b, { v1.16b }, v6.16b
	tbl	v25.16b, { v25.16b }, v7.16b
	sdot	v18.4s, v0.16b, v11.16b
	tbl	v23.16b, { v23.16b }, v16.16b
	add	x30, x30, #1
	tbl	v26.16b, { v26.16b }, v17.16b
	sdot	v31.4s, v2.16b, v11.16b
	sdot	v8.4s, v22.16b, v11.16b
	sdot	v9.4s, v24.16b, v11.16b
	mov	v27.h[2], w25
	tbl	v2.16b, { v3.16b }, v6.16b
	tbl	v6.16b, { v20.16b }, v16.16b
	tbl	v3.16b, { v19.16b }, v7.16b
	tbl	v7.16b, { v21.16b }, v17.16b
	ldp	q0, q16, [x22], #64
	cmp	x30, #4
	mov	v27.h[3], w11
	sdot	v18.4s, v1.16b, v0.16b
	sdot	v31.4s, v25.16b, v0.16b
	sdot	v8.4s, v23.16b, v0.16b
	sdot	v9.4s, v26.16b, v0.16b
	and	v0.8b, v27.8b, v14.8b
	sdot	v18.4s, v2.16b, v16.16b
	sdot	v31.4s, v3.16b, v16.16b
	sdot	v8.4s, v6.16b, v16.16b
	sdot	v9.4s, v7.16b, v16.16b
	add	v0.4h, v0.4h, v15.4h
	addp	v1.4s, v18.4s, v31.4s
	addp	v2.4s, v8.4s, v9.4s
	ushll	v0.4s, v0.4h, #0
	addp	v1.4s, v1.4s, v2.4s
	mla	v5.4s, v1.4s, v0.4s
	b.ne	.LBB0_24
// %bb.25:                              //   in Loop: Header=BB0_23 Depth=3
	scvtf	v0.4s, v5.4s
	ldr	s1, [x27, x28]
	add	x28, x28, #4
	add	x26, x26, #4
	add	x24, x24, #4
	add	x23, x23, #4
	add	x12, x12, #256
	add	x21, x21, #64
	add	x20, x20, #64
	add	x19, x19, #64
	cmp	x28, x9
	add	x6, x6, #64
	fmla	v4.4s, v0.4s, v1.s[0]
	add	x5, x5, #4
	b.lt	.LBB0_23
// %bb.26:                              //   in Loop: Header=BB0_22 Depth=2
	ldp	x10, x11, [x29, #-200]          // 16-byte Folded Reload
	ldur	x23, [x29, #-184]               // 8-byte Folded Reload
	add	x17, x17, x8
	add	x2, x2, x8
	add	x3, x3, x8
	add	x4, x4, x8
	ldr	h0, [x10]
	add	x10, x10, x23
	ld1	{ v0.h }[1], [x10]
	ldur	x10, [x29, #-208]               // 8-byte Folded Reload
	ld1	{ v0.h }[2], [x10], x23
	ldur	x26, [x29, #-96]                // 8-byte Folded Reload
	ldp	x5, x19, [x29, #-176]           // 16-byte Folded Reload
	ldur	x24, [x29, #-112]               // 8-byte Folded Reload
	ldur	x16, [x29, #-128]               // 8-byte Folded Reload
	ldur	x21, [x29, #-144]               // 8-byte Folded Reload
	ld1	{ v0.h }[3], [x10]
	lsl	x10, x13, #2
	add	x13, x13, #4
	add	x26, x26, x8
	add	x24, x24, x8
	add	x16, x16, x8
	add	x21, x21, x8
	cmp	x13, x19
	fcvtl	v0.4s, v0.4h
	fmul	v0.4s, v0.4s, v12.s[0]
	fmul	v0.4s, v4.4s, v0.4s
	str	q0, [x11, x10]
	b.lt	.LBB0_22
	b	.LBB0_7
.LBB0_27:                               //   in Loop: Header=BB0_8 Depth=1
	ldp	x10, x15, [sp, #56]             // 16-byte Folded Reload
	mov	x12, #512                       // =0x200
	ldp	x13, x11, [sp, #40]             // 16-byte Folded Reload
	mov	x8, xzr
	madd	x9, x15, x23, x12
	madd	x10, x10, x23, x12
	madd	x11, x11, x23, x12
	madd	x12, x13, x23, x12
	lsl	x13, x23, #2
.LBB0_28:                               //   Parent Loop BB0_8 Depth=1
                                        // =>  This Inner Loop Header: Depth=2
	ldr	h0, [x7, x9]
	add	x16, x7, x10
	movi	v1.2d, #0000000000000000
	add	x15, x15, #4
	ld1	{ v0.h }[1], [x16]
	add	x16, x7, x11
	cmp	x15, x19
	ld1	{ v0.h }[2], [x16]
	add	x16, x7, x12
	add	x7, x7, x13
	ld1	{ v0.h }[3], [x16]
	ldp	x16, x17, [sp, #168]            // 16-byte Folded Reload
	fcvtl	v0.4s, v0.4h
	fmul	v0.4s, v0.4s, v12.s[0]
	fmul	v0.4s, v0.4s, v1.4s
	str	q0, [x17, x8]
	str	q0, [x16, x8]
	add	x8, x8, #16
	b.lt	.LBB0_28
	b	.LBB0_7
.LBB0_29:                               //   in Loop: Header=BB0_8 Depth=1
	ldp	x10, x9, [sp, #48]              // 16-byte Folded Reload
	ldr	x12, [sp, #40]                  // 8-byte Folded Reload
	ldr	x13, [sp, #176]                 // 8-byte Folded Reload
	mul	x12, x12, x23
	mul	x9, x9, x23
	mul	x10, x10, x23
.LBB0_30:                               //   Parent Loop BB0_8 Depth=1
                                        // =>  This Inner Loop Header: Depth=2
	ldr	h0, [x5, x11]
	add	x16, x5, x9
	movi	v1.2d, #0000000000000000
	add	x15, x15, #4
	ld1	{ v0.h }[1], [x16]
	add	x16, x5, x10
	cmp	x15, x19
	ld1	{ v0.h }[2], [x16]
	add	x16, x5, x12
	add	x5, x5, x8
	ld1	{ v0.h }[3], [x16]
	fcvtl	v0.4s, v0.4h
	fmul	v0.4s, v0.4s, v12.s[0]
	fmul	v0.4s, v0.4s, v1.4s
	str	q0, [x13], #16
	b.lt	.LBB0_30
	b	.LBB0_7
.LBB0_31:
	adrp	x8, .L_MergedGlobals+4
	fmov	s0, s12
	mov	x0, x23
	ldr	w8, [x8, :lo12:.L_MergedGlobals+4]
	mov	x1, x22
	mov	x2, x21
	mov	w3, w20
	mov	w4, w25
                                        // kill: def $w5 killed $w5 killed $x5
	cmp	w8, #2
	b.eq	.LBB0_34
// %bb.32:
	cmp	w8, #3
	b.ne	.LBB0_35
// %bb.33:
	bl	nvqb_lane3
	b	.LBB0_36
.LBB0_34:
	bl	nvqb_lane2
	b	.LBB0_36
.LBB0_35:
	bl	nvqb_lane
.LBB0_36:
	ldur	q12, [x29, #-160]               // 16-byte Folded Reload
.LBB0_37:
	ldp	x24, x22, [sp, #16]             // 16-byte Folded Reload
	ldr	w19, [sp, #12]                  // 4-byte Folded Reload
	ldr	x20, [sp, #32]                  // 8-byte Folded Reload
	ldr	x23, [sp, #128]                 // 8-byte Folded Reload
	cmp	w24, w19
	b.ge	.LBB0_39
.LBB0_38:                               // =>This Inner Loop Header: Depth=1
	fmov	s0, s12
	mov	x0, x23
	mov	x1, x22
	mov	x2, x21
	mov	w3, w20
	mov	w4, w24
	bl	nvqb_row_scalar
	ldur	q12, [x29, #-160]               // 16-byte Folded Reload
	add	w24, w24, #1
	cmp	w24, w19
	b.lt	.LBB0_38
.LBB0_39:
	add	sp, sp, #368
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
.LBB0_40:
	.cfi_restore_state
	ldr	x8, [sp, #128]                  // 8-byte Folded Reload
	mov	x0, xzr
	movi	v0.16b, #15
	movi	d1, #0000000000000000
	sub	x3, x12, x19
	lsl	x5, x30, #3
	ldr	x1, [x8, #16]
	lsl	x8, x12, #2
	sub	x25, x19, x12
	add	x9, x8, x30, lsl #2
	add	x2, x1, #512
	add	x4, x21, x8
	add	x6, x1, #546
	add	x7, x1, #517
	add	x26, x21, x9
	b	.LBB0_42
.LBB0_41:                               //   in Loop: Header=BB0_42 Depth=1
	ldp	x11, x21, [sp, #96]             // 16-byte Folded Reload
	add	x0, x0, #2
	add	x4, x4, x5
	add	x26, x26, x5
	cmp	x0, x11
	b.hs	.LBB0_37
.LBB0_42:                               // =>This Loop Header: Depth=1
                                        //     Child Loop BB0_60 Depth 2
                                        //     Child Loop BB0_54 Depth 2
                                        //       Child Loop BB0_55 Depth 3
                                        //     Child Loop BB0_58 Depth 2
                                        //     Child Loop BB0_48 Depth 2
                                        //       Child Loop BB0_49 Depth 3
	orr	x8, x0, #0x1
	cmp	x8, x11
	b.hs	.LBB0_44
// %bb.43:                              //   in Loop: Header=BB0_42 Depth=1
	ldr	x9, [sp, #144]                  // 8-byte Folded Reload
	ldr	x9, [x9, x8, lsl #3]
	str	x9, [sp, #80]                   // 8-byte Folded Spill
	ldr	x9, [sp, #136]                  // 8-byte Folded Reload
	ldr	x14, [x9, x8, lsl #3]
.LBB0_44:                               //   in Loop: Header=BB0_42 Depth=1
	mul	x8, x0, x30
	ldp	x9, x10, [sp, #136]             // 16-byte Folded Reload
	ldr	x13, [x10, x0, lsl #3]
	ldr	x27, [x9, x0, lsl #3]
	add	x28, x21, x8, lsl #2
	ldr	x8, [sp, #88]                   // 8-byte Folded Reload
	cmp	x0, x8
	b.ge	.LBB0_51
// %bb.45:                              //   in Loop: Header=BB0_42 Depth=1
	ldr	w8, [sp, #116]                  // 4-byte Folded Reload
	cmp	w8, #4
	b.lt	.LBB0_41
// %bb.46:                              //   in Loop: Header=BB0_42 Depth=1
	ldr	x11, [sp, #128]                 // 8-byte Folded Reload
	ldr	w10, [x11, #8]
	add	w8, w10, #63
	cmp	w10, #0
	csel	w9, w8, w10, lt
	ldr	x8, [x11, #24]
	cmp	w10, #63
	b.le	.LBB0_57
// %bb.47:                              //   in Loop: Header=BB0_42 Depth=1
	ldr	x17, [sp, #64]                  // 8-byte Folded Reload
	sbfx	x9, x9, #6, #26
	ldr	x11, [sp, #80]                  // 8-byte Folded Reload
	add	x16, x13, #128
	mul	x10, x17, x8
	add	x12, x6, x9
	add	x11, x11, #128
	add	x12, x12, x10
	add	x15, x1, x10
.LBB0_48:                               //   Parent Loop BB0_42 Depth=1
                                        // =>  This Loop Header: Depth=2
                                        //       Child Loop BB0_49 Depth 3
	mul	x20, x17, x8
	movi	d2, #0000000000000000
	movi	d3, #0000000000000000
	mov	x19, xzr
	mov	x10, x16
	mov	x21, x11
	mov	x22, x12
.LBB0_49:                               //   Parent Loop BB0_42 Depth=1
                                        //     Parent Loop BB0_48 Depth=2
                                        // =>    This Inner Loop Header: Depth=3
	add	x13, x15, x19
	ldp	q4, q22, [x22, #-32]
	ldrb	w23, [x13, #514]
	movi	v7.2d, #0000000000000000
	movi	v17.2d, #0000000000000000
	movi	v19.2d, #0000000000000000
	ldp	q18, q21, [x10, #-96]
	lsl	w24, w23, #1
	and	v23.16b, v4.16b, v0.16b
	ushr	v24.16b, v4.16b, #4
	ldp	q25, q26, [x21, #-128]
	movi	v6.2d, #0000000000000000
	and	x24, x24, #0x1e0
	ldp	q27, q28, [x21, #-96]
	add	x30, x1, x24
	ldrb	w24, [x13, #515]
	and	v8.16b, v22.16b, v0.16b
	ldp	q4, q29, [x30]
	ushr	v22.16b, v22.16b, #4
	lsl	w30, w24, #1
	ldp	q16, q20, [x10, #-128]
	movi	v5.2d, #0000000000000000
	and	w23, w23, #0xf
	and	w24, w24, #0xf
	tbl	v30.16b, { v4.16b }, v23.16b
	tbl	v31.16b, { v4.16b }, v24.16b
	and	x30, x30, #0x1e0
	add	x30, x1, x30
	tbl	v23.16b, { v29.16b }, v23.16b
	tbl	v24.16b, { v29.16b }, v24.16b
	ldp	q29, q9, [x30]
	movi	v4.2d, #0000000000000000
	add	w30, w23, #1
	ldrb	w23, [x13, #516]
	ldrb	w13, [x13, #517]
	sdot	v7.4s, v31.16b, v18.16b
	sdot	v17.4s, v30.16b, v25.16b
	sdot	v19.4s, v31.16b, v27.16b
	sdot	v6.4s, v30.16b, v16.16b
	tbl	v25.16b, { v29.16b }, v8.16b
	tbl	v29.16b, { v29.16b }, v22.16b
	movi	v16.2d, #0000000000000000
	movi	v18.2d, #0000000000000000
	tbl	v27.16b, { v9.16b }, v8.16b
	tbl	v22.16b, { v9.16b }, v22.16b
	add	w24, w24, #1
	movi	v9.2d, #0000000000000000
	sdot	v7.4s, v24.16b, v21.16b
	sdot	v17.4s, v23.16b, v26.16b
	sdot	v19.4s, v24.16b, v28.16b
	ldp	q24, q26, [x10, #-32]
	sdot	v6.4s, v23.16b, v20.16b
	ldp	q20, q21, [x10, #-64]
	movi	v13.2d, #0000000000000000
	ldp	q11, q14, [x10, #64]
	sdot	v5.4s, v29.16b, v24.16b
	ldp	q23, q24, [x21, #-64]
	sdot	v4.4s, v25.16b, v20.16b
	add	v6.4s, v7.4s, v6.4s
	add	v19.4s, v19.4s, v17.4s
	dup	v17.4s, w24
	lsl	w24, w13, #1
	and	w13, w13, #0xf
	sdot	v16.4s, v25.16b, v23.16b
	ldp	q20, q23, [x21, #-32]
	sdot	v5.4s, v22.16b, v26.16b
	and	x24, x24, #0x1e0
	add	w13, w13, #1
	sdot	v4.4s, v27.16b, v21.16b
	add	x24, x1, x24
	sdot	v18.4s, v29.16b, v20.16b
	dup	v20.4s, w30
	lsl	w30, w23, #1
	sdot	v16.4s, v27.16b, v24.16b
	ldp	q27, q28, [x10, #32]
	and	x30, x30, #0x1e0
	ldp	q12, q15, [x21, #64]
	add	x30, x1, x30
	mul	v7.4s, v6.4s, v20.4s
	mul	v6.4s, v19.4s, v20.4s
	sdot	v18.4s, v22.16b, v23.16b
	ldp	q24, q19, [x30]
	ldp	q21, q23, [x22], #64
	add	v5.4s, v5.4s, v4.4s
	movi	v4.2d, #0000000000000000
	and	w23, w23, #0xf
	add	w23, w23, #1
	and	v22.16b, v21.16b, v0.16b
	ushr	v20.16b, v21.16b, #4
	add	v18.4s, v18.4s, v16.4s
	movi	v16.2d, #0000000000000000
	and	v29.16b, v23.16b, v0.16b
	ushr	v23.16b, v23.16b, #4
	mla	v7.4s, v5.4s, v17.4s
	dup	v5.4s, w23
	tbl	v25.16b, { v24.16b }, v22.16b
	tbl	v21.16b, { v19.16b }, v22.16b
	tbl	v24.16b, { v24.16b }, v20.16b
	tbl	v22.16b, { v19.16b }, v20.16b
	ldp	q19, q26, [x10]
	movi	v20.2d, #0000000000000000
	mla	v6.4s, v18.4s, v17.4s
	sdot	v4.4s, v25.16b, v19.16b
	movi	v19.2d, #0000000000000000
	sdot	v16.4s, v24.16b, v27.16b
	ldp	q30, q27, [x21]
	sdot	v19.4s, v25.16b, v30.16b
	ldp	q25, q10, [x21, #32]
	ldp	q31, q30, [x24]
	sdot	v4.4s, v21.16b, v26.16b
	sdot	v16.4s, v22.16b, v28.16b
	sdot	v20.4s, v24.16b, v25.16b
	movi	v24.2d, #0000000000000000
	tbl	v8.16b, { v31.16b }, v29.16b
	tbl	v25.16b, { v31.16b }, v23.16b
	movi	v31.2d, #0000000000000000
	tbl	v29.16b, { v30.16b }, v29.16b
	tbl	v23.16b, { v30.16b }, v23.16b
	sdot	v19.4s, v21.16b, v27.16b
	add	v4.4s, v16.4s, v4.4s
	sdot	v20.4s, v22.16b, v10.16b
	sdot	v9.4s, v8.16b, v11.16b
	sdot	v24.4s, v8.16b, v12.16b
	ldp	q11, q12, [x10, #96]
	mla	v7.4s, v4.4s, v5.4s
	dup	v4.4s, w13
	add	x10, x10, #256
	add	v16.4s, v20.4s, v19.4s
	sdot	v31.4s, v25.16b, v11.16b
	ldp	q8, q11, [x21, #96]
	sdot	v9.4s, v29.16b, v14.16b
	sdot	v24.4s, v29.16b, v15.16b
	add	x21, x21, #256
	mla	v6.4s, v16.4s, v5.4s
	sdot	v13.4s, v25.16b, v8.16b
	sdot	v31.4s, v23.16b, v12.16b
	sdot	v13.4s, v23.16b, v11.16b
	add	v5.4s, v31.4s, v9.4s
	add	v16.4s, v13.4s, v24.4s
	mla	v7.4s, v5.4s, v4.4s
	mla	v6.4s, v16.4s, v4.4s
	addv	s4, v7.4s
	ldr	s7, [x14, x19]
	addv	s5, v6.4s
	scvtf	s4, s4
	ldr	s6, [x27, x19]
	add	x19, x19, #4
	cmp	x19, x9
	scvtf	s5, s5
	fmadd	s2, s6, s4, s2
	fmadd	s3, s7, s5, s3
	b.lt	.LBB0_49
// %bb.50:                              //   in Loop: Header=BB0_48 Depth=2
	ldr	h4, [x2, x20]
	ldur	q12, [x29, #-160]               // 16-byte Folded Reload
	add	x10, x28, x17, lsl #2
	ldur	x13, [x29, #-168]               // 8-byte Folded Reload
	add	x17, x17, #1
	ldr	x30, [sp, #184]                 // 8-byte Folded Reload
	fcvt	s4, h4
	add	x12, x12, x8
	add	x15, x15, x8
	cmp	x17, x13
	fmul	s4, s12, s4
	fmul	s2, s2, s4
	fmul	s3, s3, s4
	str	s2, [x10]
	str	s3, [x10, x30, lsl #2]
	b.ne	.LBB0_48
	b	.LBB0_41
.LBB0_51:                               //   in Loop: Header=BB0_42 Depth=1
	ldr	w8, [sp, #116]                  // 4-byte Folded Reload
	cmp	w8, #4
	b.lt	.LBB0_41
// %bb.52:                              //   in Loop: Header=BB0_42 Depth=1
	ldr	x11, [sp, #128]                 // 8-byte Folded Reload
	ldr	w10, [x11, #8]
	add	w8, w10, #63
	cmp	w10, #0
	csel	w9, w8, w10, lt
	ldr	x8, [x11, #24]
	cmp	w10, #63
	b.le	.LBB0_59
// %bb.53:                              //   in Loop: Header=BB0_42 Depth=1
	ldr	x15, [sp, #64]                  // 8-byte Folded Reload
	sbfx	x9, x9, #6, #26
	add	x11, x13, #128
	mul	x12, x15, x8
	add	x10, x6, x9
	mov	x13, x15
	add	x10, x10, x12
	add	x12, x7, x12
.LBB0_54:                               //   Parent Loop BB0_42 Depth=1
                                        // =>  This Loop Header: Depth=2
                                        //       Child Loop BB0_55 Depth 3
	mul	x15, x13, x8
	movi	d2, #0000000000000000
	mov	x19, xzr
	mov	x16, x11
	mov	x17, x10
.LBB0_55:                               //   Parent Loop BB0_42 Depth=1
                                        //     Parent Loop BB0_54 Depth=2
                                        // =>    This Inner Loop Header: Depth=3
	add	x22, x12, x19
	ldp	q18, q19, [x17, #-32]
	ldurb	w20, [x22, #-3]
	ldurb	w21, [x22, #-2]
	movi	v3.2d, #0000000000000000
	ldp	q17, q7, [x16, #-128]
	movi	v4.2d, #0000000000000000
	lsl	w23, w20, #1
	lsl	w24, w21, #1
	and	v20.16b, v18.16b, v0.16b
	ushr	v18.16b, v18.16b, #4
	and	v25.16b, v19.16b, v0.16b
	movi	v5.2d, #0000000000000000
	and	x23, x23, #0x1e0
	and	x24, x24, #0x1e0
	ushr	v19.16b, v19.16b, #4
	add	x23, x1, x23
	add	x24, x1, x24
	movi	v6.2d, #0000000000000000
	ldp	q22, q23, [x23]
	ldurb	w23, [x22, #-1]
	ldp	q26, q27, [x24]
	ldrb	w22, [x22]
	ldp	q21, q16, [x16, #-96]
	lsl	w24, w23, #1
	tbl	v24.16b, { v22.16b }, v20.16b
	tbl	v20.16b, { v23.16b }, v20.16b
	tbl	v22.16b, { v22.16b }, v18.16b
	tbl	v18.16b, { v23.16b }, v18.16b
	tbl	v23.16b, { v26.16b }, v25.16b
	tbl	v26.16b, { v26.16b }, v19.16b
	and	x24, x24, #0x1e0
	tbl	v25.16b, { v27.16b }, v25.16b
	tbl	v19.16b, { v27.16b }, v19.16b
	add	x24, x1, x24
	and	w20, w20, #0xf
	movi	v27.2d, #0000000000000000
	sdot	v3.4s, v24.16b, v17.16b
	ldp	q17, q24, [x16, #-64]
	sdot	v4.4s, v22.16b, v21.16b
	add	w20, w20, #1
	sdot	v5.4s, v23.16b, v17.16b
	ldp	q22, q17, [x16, #-32]
	sdot	v3.4s, v20.16b, v7.16b
	sdot	v4.4s, v18.16b, v16.16b
	movi	v18.2d, #0000000000000000
	sdot	v6.4s, v26.16b, v22.16b
	ldp	q26, q7, [x24]
	ldp	q21, q22, [x17], #64
	sdot	v5.4s, v25.16b, v24.16b
	ldp	q20, q24, [x16]
	lsl	w24, w22, #1
	add	v3.4s, v4.4s, v3.4s
	and	v23.16b, v21.16b, v0.16b
	ushr	v21.16b, v21.16b, #4
	sdot	v6.4s, v19.16b, v17.16b
	and	x24, x24, #0x1e0
	add	x24, x1, x24
	tbl	v16.16b, { v26.16b }, v23.16b
	tbl	v17.16b, { v7.16b }, v23.16b
	tbl	v19.16b, { v26.16b }, v21.16b
	movi	v23.2d, #0000000000000000
	tbl	v7.16b, { v7.16b }, v21.16b
	add	v5.4s, v6.4s, v5.4s
	ldp	q25, q26, [x24]
	sdot	v18.4s, v16.16b, v20.16b
	ldp	q20, q21, [x16, #32]
	and	v16.16b, v22.16b, v0.16b
	ushr	v22.16b, v22.16b, #4
	sdot	v23.4s, v19.16b, v20.16b
	movi	v20.2d, #0000000000000000
	tbl	v19.16b, { v25.16b }, v16.16b
	sdot	v18.4s, v17.16b, v24.16b
	tbl	v25.16b, { v25.16b }, v22.16b
	dup	v24.4s, w20
	and	w20, w21, #0xf
	tbl	v6.16b, { v26.16b }, v22.16b
	add	w20, w20, #1
	sdot	v23.4s, v7.16b, v21.16b
	ldp	q17, q7, [x16, #64]
	mul	v3.4s, v3.4s, v24.4s
	sdot	v20.4s, v19.16b, v17.16b
	ldp	q4, q17, [x16, #96]
	add	x16, x16, #256
	sdot	v27.4s, v25.16b, v4.16b
	tbl	v4.16b, { v26.16b }, v16.16b
	dup	v16.4s, w20
	and	w20, w23, #0xf
	add	w20, w20, #1
	mla	v3.4s, v5.4s, v16.4s
	dup	v5.4s, w20
	and	w20, w22, #0xf
	sdot	v20.4s, v4.16b, v7.16b
	add	v4.4s, v23.4s, v18.4s
	sdot	v27.4s, v6.16b, v17.16b
	add	w20, w20, #1
	mla	v3.4s, v4.4s, v5.4s
	dup	v5.4s, w20
	add	v4.4s, v27.4s, v20.4s
	mla	v3.4s, v4.4s, v5.4s
	ldr	s4, [x27, x19]
	add	x19, x19, #4
	cmp	x19, x9
	addv	s3, v3.4s
	scvtf	s3, s3
	fmadd	s2, s4, s3, s2
	b.lt	.LBB0_55
// %bb.56:                              //   in Loop: Header=BB0_54 Depth=2
	ldr	h3, [x2, x15]
	ldur	x15, [x29, #-168]               // 8-byte Folded Reload
	add	x10, x10, x8
	add	x12, x12, x8
	fcvt	s3, h3
	fmul	s3, s12, s3
	fmul	s2, s2, s3
	str	s2, [x28, x13, lsl #2]
	add	x13, x13, #1
	cmp	x13, x15
	b.ne	.LBB0_54
	b	.LBB0_41
.LBB0_57:                               //   in Loop: Header=BB0_42 Depth=1
	ldr	x9, [sp, #64]                   // 8-byte Folded Reload
	mov	x10, xzr
	madd	x9, x9, x8, x2
.LBB0_58:                               //   Parent Loop BB0_42 Depth=1
                                        // =>  This Inner Loop Header: Depth=2
	ldr	h2, [x9]
	add	x9, x9, x8
	fcvt	s2, h2
	fmul	s2, s12, s2
	fmul	s2, s2, s1
	str	s2, [x4, x10, lsl #2]
	str	s2, [x26, x10, lsl #2]
	add	x10, x10, #1
	cmp	x25, x10
	b.ne	.LBB0_58
	b	.LBB0_41
.LBB0_59:                               //   in Loop: Header=BB0_42 Depth=1
	ldr	x9, [sp, #64]                   // 8-byte Folded Reload
	mov	x10, x4
	mov	x11, x3
	madd	x9, x9, x8, x2
.LBB0_60:                               //   Parent Loop BB0_42 Depth=1
                                        // =>  This Inner Loop Header: Depth=2
	ldr	h2, [x9]
	adds	x11, x11, #1
	add	x9, x9, x8
	fcvt	s2, h2
	fmul	s2, s12, s2
	fmul	s2, s2, s1
	str	s2, [x10], #4
	b.lo	.LBB0_60
	b	.LBB0_41
.Lfunc_end0:
	.size	nvq2_rows_batch, .Lfunc_end0-nvq2_rows_batch
	.cfi_endproc
                                        // -- End function
	.p2align	2                               // -- Begin function nvqb_row_scalar
	.type	nvqb_row_scalar,@function
nvqb_row_scalar:                        // @nvqb_row_scalar
	.cfi_startproc
// %bb.0:
	ldr	w9, [x0, #8]
	ldr	w16, [x1, #8]
                                        // kill: def $w4 killed $w4 def $x4
                                        // kill: def $s0 killed $s0 def $q0
                                        // kill: def $w3 killed $w3 def $x3
	add	w8, w9, #63
	cmp	w9, #0
	csel	w10, w8, w9, lt
	cmp	w16, #1
	b.lt	.LBB1_31
// %bb.1:
	sub	sp, sp, #176
	.cfi_def_cfa_offset 176
	stp	x29, x30, [sp, #80]             // 16-byte Folded Spill
	stp	x28, x27, [sp, #96]             // 16-byte Folded Spill
	stp	x26, x25, [sp, #112]            // 16-byte Folded Spill
	stp	x24, x23, [sp, #128]            // 16-byte Folded Spill
	stp	x22, x21, [sp, #144]            // 16-byte Folded Spill
	stp	x20, x19, [sp, #160]            // 16-byte Folded Spill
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
	ldp	x11, x8, [x0, #16]
	sxtw	x13, w4
	add	x15, x2, w4, sxtw #2
	sxtw	x14, w3
	cmp	w9, #64
	mul	x8, x8, x13
	stp	x15, x14, [sp, #64]             // 16-byte Folded Spill
	add	x12, x11, x8
	add	x9, x12, #512
	b.lt	.LBB1_14
// %bb.2:
	sbfx	x14, x10, #6, #26
	add	x15, x12, #514
	mov	x13, xzr
	str	x16, [sp, #56]                  // 8-byte Folded Spill
	add	x10, x15, x14
	add	x8, x8, x14
	stp	x10, x9, [sp, #40]              // 16-byte Folded Spill
	add	x9, x1, #144
	add	x10, x1, #272
	add	x8, x8, x11
	stp	x10, x9, [sp, #24]              // 16-byte Folded Spill
	add	x9, x8, #530
	add	x10, x8, #546
	add	x8, x8, #562
	stp	x10, x9, [sp, #8]               // 16-byte Folded Spill
	str	x8, [sp]                        // 8-byte Folded Spill
.LBB1_3:                                // =>This Loop Header: Depth=1
                                        //     Child Loop BB1_4 Depth 2
                                        //       Child Loop BB1_5 Depth 3
                                        //       Child Loop BB1_7 Depth 3
                                        //       Child Loop BB1_9 Depth 3
                                        //       Child Loop BB1_11 Depth 3
	ldp	x9, x8, [sp, #24]               // 16-byte Folded Reload
	mov	x24, xzr
	ldp	x20, x2, [sp]                   // 16-byte Folded Reload
	movi	d1, #0000000000000000
	ldr	x22, [sp, #16]                  // 8-byte Folded Reload
	ldr	x23, [sp, #40]                  // 8-byte Folded Reload
	ldr	x8, [x8, x13, lsl #3]
	ldr	x4, [x9, x13, lsl #3]
	add	x5, x8, #32
	add	x6, x8, #112
	add	x10, x8, #176
	add	x19, x8, #240
.LBB1_4:                                //   Parent Loop BB1_3 Depth=1
                                        // =>  This Loop Header: Depth=2
                                        //       Child Loop BB1_5 Depth 3
                                        //       Child Loop BB1_7 Depth 3
                                        //       Child Loop BB1_9 Depth 3
                                        //       Child Loop BB1_11 Depth 3
	ldrb	w8, [x15, x24]
	mov	w25, wzr
	mov	x27, x5
	mov	w7, #16                         // =0x10
	lsl	x9, x8, #1
	and	w28, w8, #0xff
	mov	x8, x23
	and	x9, x9, #0x1e0
	add	x26, x11, x9
.LBB1_5:                                //   Parent Loop BB1_3 Depth=1
                                        //     Parent Loop BB1_4 Depth=2
                                        // =>    This Inner Loop Header: Depth=3
	ldrb	w9, [x8], #1
	ldursb	w17, [x27, #-32]
	ldursb	w0, [x27, #-16]
	ldrsb	w3, [x27]
	subs	x7, x7, #1
	and	x12, x9, #0xf
	add	x9, x26, x9, lsr #4
	add	x12, x26, x12
	ldrsb	w16, [x12]
	ldrsb	w12, [x12, #16]
	ldrsb	w1, [x9]
	ldrsb	w9, [x9, #16]
	madd	w16, w17, w16, w25
	ldrsb	w17, [x27, #16]
	add	x27, x27, #1
	madd	w12, w0, w12, w16
	madd	w12, w3, w1, w12
	madd	w25, w17, w9, w12
	b.ne	.LBB1_5
// %bb.6:                               //   in Loop: Header=BB1_4 Depth=2
	add	x8, x15, x24
	mov	w26, wzr
	mov	x30, x6
	ldrb	w8, [x8, #1]
	lsl	x7, x8, #1
	and	w29, w8, #0xff
	mov	x8, x22
	and	x7, x7, #0x1e0
	add	x27, x11, x7
	mov	w7, #16                         // =0x10
.LBB1_7:                                //   Parent Loop BB1_3 Depth=1
                                        //     Parent Loop BB1_4 Depth=2
                                        // =>    This Inner Loop Header: Depth=3
	ldrb	w21, [x8], #1
	ldursb	w0, [x30, #-48]
	ldursb	w1, [x30, #-32]
	ldursb	w3, [x30, #-16]
	subs	x7, x7, #1
	and	x16, x21, #0xf
	add	x21, x27, x21, lsr #4
	add	x16, x27, x16
	ldrsb	w17, [x16]
	ldrsb	w16, [x16, #16]
	ldrsb	w12, [x21]
	madd	w17, w0, w17, w26
	ldrsb	w0, [x21, #16]
	ldrsb	w21, [x30]
	madd	w16, w1, w16, w17
	add	x30, x30, #1
	madd	w12, w3, w12, w16
	madd	w26, w21, w0, w12
	b.ne	.LBB1_7
// %bb.8:                               //   in Loop: Header=BB1_4 Depth=2
	add	x8, x15, x24
	and	w16, w28, #0xf
	mov	w27, wzr
	ldrb	w8, [x8, #2]
	madd	w28, w25, w16, w25
	mov	x7, x10
	mov	x21, x2
	lsl	x12, x8, #1
	and	w25, w8, #0xff
	mov	w8, #16                         // =0x10
	and	x12, x12, #0x1e0
	add	x30, x11, x12
.LBB1_9:                                //   Parent Loop BB1_3 Depth=1
                                        //     Parent Loop BB1_4 Depth=2
                                        // =>    This Inner Loop Header: Depth=3
	ldrb	w12, [x21], #1
	ldursb	w0, [x7, #-48]
	ldursb	w1, [x7, #-32]
	ldursb	w9, [x7, #-16]
	subs	x8, x8, #1
	and	x16, x12, #0xf
	add	x12, x30, x12, lsr #4
	add	x16, x30, x16
	ldrsb	w17, [x16]
	ldrsb	w16, [x16, #16]
	ldrsb	w3, [x12]
	ldrsb	w12, [x12, #16]
	madd	w17, w0, w17, w27
	ldrsb	w0, [x7]
	add	x7, x7, #1
	madd	w16, w1, w16, w17
	madd	w9, w9, w3, w16
	madd	w27, w0, w12, w9
	b.ne	.LBB1_9
// %bb.10:                              //   in Loop: Header=BB1_4 Depth=2
	add	x8, x15, x24
	and	w9, w29, #0xf
	mov	w30, wzr
	ldrb	w8, [x8, #3]
	madd	w9, w26, w9, w26
	mov	x7, x19
	mov	x21, x20
	lsl	x12, x8, #1
	and	w29, w8, #0xff
	mov	w8, #16                         // =0x10
	add	w26, w9, w28
	and	x12, x12, #0x1e0
	add	x28, x11, x12
.LBB1_11:                               //   Parent Loop BB1_3 Depth=1
                                        //     Parent Loop BB1_4 Depth=2
                                        // =>    This Inner Loop Header: Depth=3
	ldrb	w9, [x21], #1
	ldursb	w17, [x7, #-48]
	ldursb	w0, [x7, #-32]
	ldursb	w3, [x7, #-16]
	subs	x8, x8, #1
	and	x12, x9, #0xf
	add	x9, x28, x9, lsr #4
	add	x12, x28, x12
	ldrsb	w16, [x12]
	ldrsb	w12, [x12, #16]
	ldrsb	w1, [x9]
	ldrsb	w9, [x9, #16]
	madd	w16, w17, w16, w30
	ldrsb	w17, [x7]
	add	x7, x7, #1
	madd	w12, w0, w12, w16
	madd	w12, w3, w1, w12
	madd	w30, w17, w9, w12
	b.ne	.LBB1_11
// %bb.12:                              //   in Loop: Header=BB1_4 Depth=2
	and	w8, w25, #0xf
	and	w9, w29, #0xf
	ldr	s3, [x4, x24]
	madd	w8, w27, w8, w27
	add	x24, x24, #4
	add	x23, x23, #64
	madd	w9, w30, w9, w30
	add	x5, x5, #256
	add	x22, x22, #64
	add	x6, x6, #256
	add	x2, x2, #64
	add	x10, x10, #256
	add	w8, w8, w26
	cmp	x24, x14
	add	x20, x20, #64
	add	w8, w9, w8
	add	x19, x19, #256
	scvtf	s2, w8
	fmadd	s1, s3, s2, s1
	b.lt	.LBB1_4
// %bb.13:                              //   in Loop: Header=BB1_3 Depth=1
	ldp	x9, x16, [sp, #48]              // 16-byte Folded Reload
	ldp	x10, x8, [sp, #64]              // 16-byte Folded Reload
	ldr	h2, [x9]
	mul	x8, x13, x8
	add	x13, x13, #1
	fcvt	s2, h2
	cmp	x13, x16
	fmul	s2, s0, s2
	fmul	s1, s1, s2
	str	s1, [x10, x8, lsl #2]
	b.ne	.LBB1_3
	b	.LBB1_30
.LBB1_14:
	cmp	w16, #4
	mov	x14, xzr
	b.lo	.LBB1_28
// %bb.15:
	cmp	w3, #1
	b.ne	.LBB1_28
// %bb.16:
	add	x8, x11, x8
	ldr	x10, [sp, #64]                  // 8-byte Folded Reload
	add	x8, x8, #514
	cmp	x10, x8
	b.hs	.LBB1_19
// %bb.17:
	add	x8, x13, x16
	add	x8, x2, x8, lsl #2
	cmp	x9, x8
	b.hs	.LBB1_19
// %bb.18:
	mov	x14, xzr
	b	.LBB1_28
.LBB1_19:
	cmp	w16, #16
	b.hs	.LBB1_21
// %bb.20:
	mov	x14, xzr
	b	.LBB1_25
.LBB1_21:
	ld1r	{ v1.4h }, [x9]
	movi	v2.2d, #0000000000000000
	add	x8, x2, x13, lsl #2
	and	x14, x16, #0x7ffffff0
	add	x8, x8, #32
	mov	x10, x14
	fcvtl	v1.4s, v1.4h
	fmul	v1.4s, v1.4s, v0.s[0]
	fmul	v1.4s, v1.4s, v2.4s
.LBB1_22:                               // =>This Inner Loop Header: Depth=1
	subs	x10, x10, #16
	stp	q1, q1, [x8, #-32]
	stp	q1, q1, [x8], #64
	b.ne	.LBB1_22
// %bb.23:
	cmp	x14, x16
	b.eq	.LBB1_30
// %bb.24:
	tst	x16, #0xc
	b.eq	.LBB1_28
.LBB1_25:
	ld1r	{ v1.4h }, [x9]
	movi	v2.2d, #0000000000000000
	lsl	x10, x14, #2
	mov	x8, x14
	and	x14, x16, #0x7ffffffc
	add	x10, x10, x13, lsl #2
	sub	x8, x8, x14
	fcvtl	v1.4s, v1.4h
	add	x10, x2, x10
	fmul	v1.4s, v1.4s, v0.s[0]
	fmul	v1.4s, v1.4s, v2.4s
.LBB1_26:                               // =>This Inner Loop Header: Depth=1
	adds	x8, x8, #4
	str	q1, [x10], #16
	b.ne	.LBB1_26
// %bb.27:
	cmp	x14, x16
	b.eq	.LBB1_30
.LBB1_28:
	ldr	x11, [sp, #72]                  // 8-byte Folded Reload
	movi	d1, #0000000000000000
	smull	x8, w14, w11
	lsl	x8, x8, #2
	add	x10, x8, x13, lsl #2
	lsl	x8, x11, #2
	sub	x11, x16, x14
	add	x10, x2, x10
.LBB1_29:                               // =>This Inner Loop Header: Depth=1
	ldr	h2, [x9]
	subs	x11, x11, #1
	fcvt	s2, h2
	fmul	s2, s0, s2
	fmul	s2, s2, s1
	str	s2, [x10]
	add	x10, x10, x8
	b.ne	.LBB1_29
.LBB1_30:
	ldp	x20, x19, [sp, #160]            // 16-byte Folded Reload
	ldp	x22, x21, [sp, #144]            // 16-byte Folded Reload
	ldp	x24, x23, [sp, #128]            // 16-byte Folded Reload
	ldp	x26, x25, [sp, #112]            // 16-byte Folded Reload
	ldp	x28, x27, [sp, #96]             // 16-byte Folded Reload
	ldp	x29, x30, [sp, #80]             // 16-byte Folded Reload
	add	sp, sp, #176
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
.LBB1_31:
	ret
.Lfunc_end1:
	.size	nvqb_row_scalar, .Lfunc_end1-nvqb_row_scalar
	.cfi_endproc
                                        // -- End function
	.p2align	2                               // -- Begin function nvqb_lane3
	.type	nvqb_lane3,@function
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
	.cfi_endproc
                                        // -- End function
	.p2align	2                               // -- Begin function nvqb_lane2
	.type	nvqb_lane2,@function
nvqb_lane2:                             // @nvqb_lane2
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
	sub	x9, sp, #352
	and	sp, x9, #0xffffffffffffffc0
	ldr	w13, [x1, #8]
	mov	x19, sp
	ldrsw	x16, [x0, #8]
	str	x2, [x19, #64]                  // 8-byte Folded Spill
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
	str	x8, [x19, #200]                 // 8-byte Folded Spill
	mul	w8, w8, w2
	lsl	w8, w8, #2
	sub	x8, sp, x8, lsl #2
	str	x8, [x19, #192]                 // 8-byte Folded Spill
	mov	sp, x8
	cmp	w13, #1
	b.lt	.LBB3_72
// %bb.1:
	fmov	s17, s0
	ldp	x12, x7, [x0, #16]
	cmp	w16, #1
	add	x6, x12, #512
	b.lt	.LBB3_33
// %bb.2:
	mov	w14, w16
	lsl	x17, x16, #2
	add	x0, x1, #144
	cmp	w14, #255
	mov	x8, xzr
	str	x3, [x19, #256]                 // 8-byte Folded Spill
	str	w9, [x19, #264]                 // 4-byte Folded Spill
	str	x4, [x19, #272]                 // 8-byte Folded Spill
	str	x5, [x19, #288]                 // 8-byte Folded Spill
	stp	x6, x7, [x19, #48]              // 16-byte Folded Spill
	str	x1, [x19, #184]                 // 8-byte Folded Spill
	str	w2, [x19, #304]                 // 4-byte Folded Spill
	b.ls	.LBB3_35
// %bb.3:
	ldr	x11, [x19, #200]                // 8-byte Folded Reload
	add	x10, x1, #272
	lsr	x9, x14, #8
	cmp	w2, #1
	adrp	x3, nvqb_interleave.zero
	add	x3, x3, :lo12:nvqb_interleave.zero
	ubfiz	x1, x11, #4, #32
	ldr	x11, [x19, #192]                // 8-byte Folded Reload
	csinc	w2, w2, wzr, gt
	add	x7, x11, #8
	b	.LBB3_5
.LBB3_4:                                //   in Loop: Header=BB3_5 Depth=1
	add	x8, x8, #1
	add	x7, x7, x1
	cmp	x8, x2
	b.eq	.LBB3_48
.LBB3_5:                                // =>This Loop Header: Depth=1
                                        //     Child Loop BB3_15 Depth 2
                                        //     Child Loop BB3_27 Depth 2
                                        //     Child Loop BB3_19 Depth 2
	lsl	x25, x8, #2
	cmp	x25, x13
	b.hs	.LBB3_10
// %bb.6:                               //   in Loop: Header=BB3_5 Depth=1
	ldr	x26, [x0, x25, lsl #3]
	mov	w27, #16                        // =0x10
	orr	x21, x25, #0x1
	cmp	x21, x13
	b.lo	.LBB3_11
.LBB3_7:                                //   in Loop: Header=BB3_5 Depth=1
	mov	x30, xzr
	mov	x28, x3
	orr	x22, x25, #0x2
	cmp	x22, x13
	b.lo	.LBB3_12
.LBB3_8:                                //   in Loop: Header=BB3_5 Depth=1
	mov	x6, xzr
	mov	x20, x3
	orr	x23, x25, #0x3
	cmp	x23, x13
	b.lo	.LBB3_13
.LBB3_9:                                //   in Loop: Header=BB3_5 Depth=1
	mov	x5, xzr
	mov	x15, x3
	b	.LBB3_14
.LBB3_10:                               //   in Loop: Header=BB3_5 Depth=1
	mov	x27, xzr
	mov	x26, x3
	orr	x21, x25, #0x1
	cmp	x21, x13
	b.hs	.LBB3_7
.LBB3_11:                               //   in Loop: Header=BB3_5 Depth=1
	ldr	x28, [x0, x21, lsl #3]
	mov	w30, #16                        // =0x10
	orr	x22, x25, #0x2
	cmp	x22, x13
	b.hs	.LBB3_8
.LBB3_12:                               //   in Loop: Header=BB3_5 Depth=1
	ldr	x20, [x0, x22, lsl #3]
	mov	w6, #16                         // =0x10
	orr	x23, x25, #0x3
	cmp	x23, x13
	b.hs	.LBB3_9
.LBB3_13:                               //   in Loop: Header=BB3_5 Depth=1
	ldr	x15, [x0, x23, lsl #3]
	mov	w5, #16                         // =0x10
.LBB3_14:                               //   in Loop: Header=BB3_5 Depth=1
	madd	x4, x17, x8, x24
	mov	w11, wzr
.LBB3_15:                               //   Parent Loop BB3_5 Depth=1
                                        // =>  This Inner Loop Header: Depth=2
	ldr	q0, [x26]
	ldr	q1, [x28]
	add	w11, w11, #16
	ldr	q2, [x20]
	ldr	q3, [x15]
	add	x26, x26, x27
	trn1	v4.4s, v0.4s, v1.4s
	trn2	v0.4s, v0.4s, v1.4s
	add	x28, x28, x30
	trn1	v1.4s, v2.4s, v3.4s
	trn2	v2.4s, v2.4s, v3.4s
	add	x20, x20, x6
	cmp	w11, w14
	add	x15, x15, x5
	mov	v3.16b, v4.16b
	mov	v5.16b, v0.16b
	zip2	v0.2d, v0.2d, v2.2d
	mov	v3.d[1], v1.d[0]
	mov	v5.d[1], v2.d[0]
	zip2	v1.2d, v4.2d, v1.2d
	stp	q3, q5, [x4]
	stp	q1, q0, [x4, #32]
	add	x4, x4, #64
	b.lt	.LBB3_15
// %bb.16:                              //   in Loop: Header=BB3_5 Depth=1
	cmp	x25, x13
	b.hs	.LBB3_25
// %bb.17:                              //   in Loop: Header=BB3_5 Depth=1
	ldr	x15, [x10, x25, lsl #3]
	mov	x11, xzr
	mov	x4, x7
	b	.LBB3_19
.LBB3_18:                               //   in Loop: Header=BB3_19 Depth=2
	add	x11, x11, #1
	str	s1, [x4, #4]
	add	x4, x4, #16
	cmp	x9, x11
	b.eq	.LBB3_4
.LBB3_19:                               //   Parent Loop BB3_5 Depth=1
                                        // =>  This Inner Loop Header: Depth=2
	movi	d0, #0000000000000000
	movi	d1, #0000000000000000
	ldr	s2, [x15, x11, lsl #2]
	cmp	x21, x13
	stur	s2, [x4, #-8]
	b.lo	.LBB3_22
// %bb.20:                              //   in Loop: Header=BB3_19 Depth=2
	cmp	x22, x13
	stur	s1, [x4, #-4]
	b.lo	.LBB3_23
.LBB3_21:                               //   in Loop: Header=BB3_19 Depth=2
	movi	d1, #0000000000000000
	cmp	x23, x13
	str	s0, [x4]
	b.hs	.LBB3_18
	b	.LBB3_24
.LBB3_22:                               //   in Loop: Header=BB3_19 Depth=2
	ldr	x5, [x10, x21, lsl #3]
	ldr	s1, [x5, x11, lsl #2]
	cmp	x22, x13
	stur	s1, [x4, #-4]
	b.hs	.LBB3_21
.LBB3_23:                               //   in Loop: Header=BB3_19 Depth=2
	ldr	x5, [x10, x22, lsl #3]
	ldr	s0, [x5, x11, lsl #2]
	movi	d1, #0000000000000000
	cmp	x23, x13
	str	s0, [x4]
	b.hs	.LBB3_18
.LBB3_24:                               //   in Loop: Header=BB3_19 Depth=2
	ldr	x5, [x10, x23, lsl #3]
	ldr	s1, [x5, x11, lsl #2]
	b	.LBB3_18
.LBB3_25:                               //   in Loop: Header=BB3_5 Depth=1
	mov	x11, xzr
	mov	x15, x7
	b	.LBB3_27
.LBB3_26:                               //   in Loop: Header=BB3_27 Depth=2
	add	x11, x11, #1
	str	s1, [x15, #4]
	add	x15, x15, #16
	cmp	x9, x11
	b.eq	.LBB3_4
.LBB3_27:                               //   Parent Loop BB3_5 Depth=1
                                        // =>  This Inner Loop Header: Depth=2
	movi	d0, #0000000000000000
	movi	d1, #0000000000000000
	cmp	x21, x13
	stur	wzr, [x15, #-8]
	b.lo	.LBB3_30
// %bb.28:                              //   in Loop: Header=BB3_27 Depth=2
	cmp	x22, x13
	stur	s1, [x15, #-4]
	b.lo	.LBB3_31
.LBB3_29:                               //   in Loop: Header=BB3_27 Depth=2
	movi	d1, #0000000000000000
	cmp	x23, x13
	str	s0, [x15]
	b.hs	.LBB3_26
	b	.LBB3_32
.LBB3_30:                               //   in Loop: Header=BB3_27 Depth=2
	ldr	x4, [x10, x21, lsl #3]
	ldr	s1, [x4, x11, lsl #2]
	cmp	x22, x13
	stur	s1, [x15, #-4]
	b.hs	.LBB3_29
.LBB3_31:                               //   in Loop: Header=BB3_27 Depth=2
	ldr	x4, [x10, x22, lsl #3]
	ldr	s0, [x4, x11, lsl #2]
	movi	d1, #0000000000000000
	cmp	x23, x13
	str	s0, [x15]
	b.hs	.LBB3_26
.LBB3_32:                               //   in Loop: Header=BB3_27 Depth=2
	ldr	x4, [x10, x23, lsl #3]
	ldr	s1, [x4, x11, lsl #2]
	b	.LBB3_26
.LBB3_33:
	cmp	w4, w5
	b.ge	.LBB3_72
// %bb.34:
	mov	w8, w3
	sxtw	x13, w8
	b	.LBB3_63
.LBB3_35:
	cmp	w2, #1
	adrp	x10, nvqb_interleave.zero
	add	x10, x10, :lo12:nvqb_interleave.zero
	csinc	w9, w2, wzr, gt
.LBB3_36:                               // =>This Loop Header: Depth=1
                                        //     Child Loop BB3_46 Depth 2
	lsl	x3, x8, #2
	cmp	x3, x13
	b.hs	.LBB3_41
// %bb.37:                              //   in Loop: Header=BB3_36 Depth=1
	ldr	x11, [x0, x3, lsl #3]
	mov	w2, #16                         // =0x10
	orr	x15, x3, #0x1
	cmp	x15, x13
	b.lo	.LBB3_42
.LBB3_38:                               //   in Loop: Header=BB3_36 Depth=1
	mov	x20, xzr
	mov	x7, x10
	orr	x15, x3, #0x2
	cmp	x15, x13
	b.lo	.LBB3_43
.LBB3_39:                               //   in Loop: Header=BB3_36 Depth=1
	mov	x6, xzr
	mov	x15, x10
	orr	x3, x3, #0x3
	cmp	x3, x13
	b.lo	.LBB3_44
.LBB3_40:                               //   in Loop: Header=BB3_36 Depth=1
	mov	x5, xzr
	mov	x3, x10
	b	.LBB3_45
.LBB3_41:                               //   in Loop: Header=BB3_36 Depth=1
	mov	x2, xzr
	mov	x11, x10
	orr	x15, x3, #0x1
	cmp	x15, x13
	b.hs	.LBB3_38
.LBB3_42:                               //   in Loop: Header=BB3_36 Depth=1
	ldr	x7, [x0, x15, lsl #3]
	mov	w20, #16                        // =0x10
	orr	x15, x3, #0x2
	cmp	x15, x13
	b.hs	.LBB3_39
.LBB3_43:                               //   in Loop: Header=BB3_36 Depth=1
	ldr	x15, [x0, x15, lsl #3]
	mov	w6, #16                         // =0x10
	orr	x3, x3, #0x3
	cmp	x3, x13
	b.hs	.LBB3_40
.LBB3_44:                               //   in Loop: Header=BB3_36 Depth=1
	ldr	x3, [x0, x3, lsl #3]
	mov	w5, #16                         // =0x10
.LBB3_45:                               //   in Loop: Header=BB3_36 Depth=1
	madd	x4, x17, x8, x24
	mov	w21, wzr
.LBB3_46:                               //   Parent Loop BB3_36 Depth=1
                                        // =>  This Inner Loop Header: Depth=2
	ldr	q0, [x11]
	ldr	q1, [x7]
	add	w21, w21, #16
	ldr	q2, [x15]
	ldr	q3, [x3]
	add	x11, x11, x2
	trn1	v4.4s, v0.4s, v1.4s
	trn2	v0.4s, v0.4s, v1.4s
	add	x7, x7, x20
	trn1	v1.4s, v2.4s, v3.4s
	trn2	v2.4s, v2.4s, v3.4s
	add	x15, x15, x6
	cmp	w21, w16
	add	x3, x3, x5
	mov	v3.16b, v4.16b
	mov	v5.16b, v0.16b
	zip2	v0.2d, v0.2d, v2.2d
	mov	v3.d[1], v1.d[0]
	mov	v5.d[1], v2.d[0]
	zip2	v1.2d, v4.2d, v1.2d
	stp	q3, q5, [x4]
	stp	q1, q0, [x4, #32]
	add	x4, x4, #64
	b.lt	.LBB3_46
// %bb.47:                              //   in Loop: Header=BB3_36 Depth=1
	add	x8, x8, #1
	cmp	x8, x9
	b.ne	.LBB3_36
.LBB3_48:
	ldr	x5, [x19, #288]                 // 8-byte Folded Reload
	ldr	x4, [x19, #272]                 // 8-byte Folded Reload
	ldr	x1, [x19, #184]                 // 8-byte Folded Reload
	ldp	x6, x7, [x19, #48]              // 16-byte Folded Reload
	ldr	w2, [x19, #304]                 // 4-byte Folded Reload
	cmp	w4, w5
	ldr	w11, [x19, #264]                // 4-byte Folded Reload
	ldr	x8, [x19, #256]                 // 8-byte Folded Reload
	b.ge	.LBB3_72
// %bb.49:
	sxtw	x13, w8
	cmp	w14, #63
	b.le	.LBB3_63
// %bb.50:
	mov	w8, w4
	str	x13, [x19, #152]                // 8-byte Folded Spill
	asr	w15, w11, #6
	sxtw	x13, w8
	ubfiz	x11, x16, #2, #32
	movi	v1.16b, #15
	lsl	x14, x7, #2
	cmp	w2, #1
	str	s17, [x19, #44]                 // 4-byte Folded Spill
	nop
	madd	x8, x7, x13, x12
	add	x9, x13, #2
	add	x10, x13, #3
	str	x11, [x19, #176]                // 8-byte Folded Spill
	mov	w11, w5
	madd	x9, x7, x9, x12
	sxtw	x11, w11
	stp	x11, x14, [x19, #24]            // 16-byte Folded Spill
	csinc	w14, w2, wzr, gt
	madd	x10, x7, x10, x12
	add	x8, x8, #514
	str	x14, [x19, #168]                // 8-byte Folded Spill
	add	x11, x8, x15
	stp	x11, x8, [x19, #256]            // 16-byte Folded Spill
	add	x8, x8, x7
	add	x9, x9, #514
	stp	x9, x8, [x19, #240]             // 16-byte Folded Spill
	add	x8, x8, x15
	add	x10, x10, #514
	stp	x8, x10, [x19, #224]            // 16-byte Folded Spill
	add	x8, x9, x15
	str	x8, [x19, #216]                 // 8-byte Folded Spill
	add	x8, x10, x15
	str	x8, [x19, #208]                 // 8-byte Folded Spill
	add	x8, x24, #128
	str	x8, [x19, #16]                  // 8-byte Folded Spill
	b	.LBB3_52
.LBB3_51:                               //   in Loop: Header=BB3_52 Depth=1
	ldr	x8, [x19, #32]                  // 8-byte Folded Reload
	ldr	x9, [x19, #256]                 // 8-byte Folded Reload
	ldr	x13, [x19, #72]                 // 8-byte Folded Reload
	ldp	x6, x7, [x19, #48]              // 16-byte Folded Reload
	ldr	s17, [x19, #44]                 // 4-byte Folded Reload
	add	x9, x9, x8
	add	x13, x13, #4
	str	x9, [x19, #256]                 // 8-byte Folded Spill
	ldr	x9, [x19, #224]                 // 8-byte Folded Reload
	add	x9, x9, x8
	str	x9, [x19, #224]                 // 8-byte Folded Spill
	ldr	x9, [x19, #216]                 // 8-byte Folded Reload
	add	x9, x9, x8
	str	x9, [x19, #216]                 // 8-byte Folded Spill
	ldr	x9, [x19, #208]                 // 8-byte Folded Reload
	add	x9, x9, x8
	str	x9, [x19, #208]                 // 8-byte Folded Spill
	ldr	x9, [x19, #264]                 // 8-byte Folded Reload
	add	x9, x9, x8
	str	x9, [x19, #264]                 // 8-byte Folded Spill
	ldr	x9, [x19, #24]                  // 8-byte Folded Reload
	cmp	x13, x9
	ldr	x9, [x19, #248]                 // 8-byte Folded Reload
	add	x9, x9, x8
	str	x9, [x19, #248]                 // 8-byte Folded Spill
	ldr	x9, [x19, #240]                 // 8-byte Folded Reload
	add	x9, x9, x8
	str	x9, [x19, #240]                 // 8-byte Folded Spill
	ldr	x9, [x19, #232]                 // 8-byte Folded Reload
	add	x9, x9, x8
	str	x9, [x19, #232]                 // 8-byte Folded Spill
	b.ge	.LBB3_72
.LBB3_52:                               // =>This Loop Header: Depth=1
                                        //     Child Loop BB3_54 Depth 2
                                        //       Child Loop BB3_55 Depth 3
                                        //         Child Loop BB3_56 Depth 4
	madd	x8, x7, x13, x6
	ldr	x0, [x19, #16]                  // 8-byte Folded Reload
	mov	x25, xzr
	str	x13, [x19, #72]                 // 8-byte Folded Spill
	ldr	h0, [x8]
	add	x9, x8, x7
	ldr	h2, [x9]
	add	x8, x9, x7
	fcvt	s0, h0
	ldr	h3, [x8]
	ldr	h4, [x8, x7]
	fcvt	s2, h2
	ldr	x8, [x19, #64]                  // 8-byte Folded Reload
	fcvt	s5, h3
	fcvt	s6, h4
	add	x8, x8, x13, lsl #2
	fmul	s0, s17, s0
	str	x8, [x19, #160]                 // 8-byte Folded Spill
	str	q0, [x19, #128]                 // 16-byte Folded Spill
	fmul	s0, s17, s2
	str	q0, [x19, #112]                 // 16-byte Folded Spill
	fmul	s0, s17, s5
	str	q0, [x19, #96]                  // 16-byte Folded Spill
	fmul	s0, s17, s6
	str	q0, [x19, #80]                  // 16-byte Folded Spill
	b	.LBB3_54
.LBB3_53:                               //   in Loop: Header=BB3_54 Depth=2
	ldp	x9, x8, [x19, #168]             // 16-byte Folded Reload
	add	x25, x25, #1
	cmp	x25, x9
	add	x0, x0, x8
	b.eq	.LBB3_51
.LBB3_54:                               //   Parent Loop BB3_52 Depth=1
                                        // =>  This Loop Header: Depth=2
                                        //       Child Loop BB3_55 Depth 3
                                        //         Child Loop BB3_56 Depth 4
	ldp	x9, x8, [x19, #192]             // 16-byte Folded Reload
	lsl	x1, x25, #2
	ldp	x20, x7, [x19, #232]            // 16-byte Folded Reload
	mov	x13, xzr
	ldp	x6, x5, [x19, #248]             // 16-byte Folded Reload
	movi	v3.2d, #0000000000000000
	mul	x8, x1, x8
	ldp	x23, x22, [x19, #208]           // 16-byte Folded Reload
	ldr	x3, [x19, #264]                 // 8-byte Folded Reload
	ldr	x21, [x19, #224]                // 8-byte Folded Reload
	mov	x27, x0
	movi	v2.2d, #0000000000000000
	movi	v4.2d, #0000000000000000
	movi	v17.2d, #0000000000000000
	add	x24, x9, x8, lsl #2
.LBB3_55:                               //   Parent Loop BB3_52 Depth=1
                                        //     Parent Loop BB3_54 Depth=2
                                        // =>    This Loop Header: Depth=3
                                        //         Child Loop BB3_56 Depth 4
	stp	q4, q2, [x19, #272]             // 32-byte Folded Spill
	mov	x16, xzr
	movi	v21.2d, #0000000000000000
	str	q3, [x19, #304]                 // 16-byte Folded Spill
	movi	v20.2d, #0000000000000000
	movi	v19.2d, #0000000000000000
	movi	v18.2d, #0000000000000000
	mov	x30, x27
.LBB3_56:                               //   Parent Loop BB3_52 Depth=1
                                        //     Parent Loop BB3_54 Depth=2
                                        //       Parent Loop BB3_55 Depth=3
                                        // =>      This Inner Loop Header: Depth=4
	ldrb	w11, [x3, x16]
	ldrb	w26, [x6, x16]
	lsl	x14, x16, #4
	ldrb	w8, [x7, x16]
	ldrb	w9, [x20, x16]
	movi	v22.2d, #0000000000000000
	lsl	w10, w11, #1
	lsl	w2, w26, #1
	ldr	q26, [x5, x14]
	lsl	w4, w8, #1
	lsl	w17, w9, #1
	ldr	q27, [x21, x14]
	and	x10, x10, #0x1e0
	and	x2, x2, #0x1e0
	ldr	q29, [x22, x14]
	and	x4, x4, #0x1e0
	and	x17, x17, #0x1e0
	ldr	q30, [x23, x14]
	add	x28, x12, x10
	add	x10, x12, x2
	add	x4, x12, x4
	add	x2, x12, x17
	and	v13.16b, v26.16b, v1.16b
	and	v14.16b, v27.16b, v1.16b
	and	v15.16b, v29.16b, v1.16b
	ldp	q9, q31, [x10]
	ldp	q10, q28, [x28]
	and	v2.16b, v30.16b, v1.16b
	ldp	q11, q8, [x4]
	movi	v23.2d, #0000000000000000
	ldp	q0, q12, [x2]
	tbl	v4.16b, { v9.16b }, v14.16b
	tbl	v3.16b, { v10.16b }, v13.16b
	movi	v24.2d, #0000000000000000
	movi	v25.2d, #0000000000000000
	tbl	v5.16b, { v11.16b }, v15.16b
	ldp	q7, q16, [x30, #-128]
	tbl	v6.16b, { v0.16b }, v2.16b
	tbl	v2.16b, { v12.16b }, v2.16b
	and	w10, w11, #0xf
	and	w11, w26, #0xf
	and	w8, w8, #0xf
	and	w9, w9, #0xf
	sdot	v22.4s, v7.16b, v3.4b[0]
	sdot	v23.4s, v7.16b, v4.4b[0]
	add	w10, w10, #1
	sdot	v24.4s, v7.16b, v5.4b[0]
	add	w11, w11, #1
	add	w8, w8, #1
	sdot	v25.4s, v7.16b, v6.4b[0]
	add	w9, w9, #1
	add	x16, x16, #1
	cmp	x16, #4
	sdot	v22.4s, v16.16b, v3.4b[1]
	sdot	v23.4s, v16.16b, v4.4b[1]
	sdot	v24.4s, v16.16b, v5.4b[1]
	sdot	v25.4s, v16.16b, v6.4b[1]
	ldp	q7, q16, [x30, #-96]
	sdot	v22.4s, v7.16b, v3.4b[2]
	sdot	v23.4s, v7.16b, v4.4b[2]
	sdot	v24.4s, v7.16b, v5.4b[2]
	sdot	v25.4s, v7.16b, v6.4b[2]
	sdot	v22.4s, v16.16b, v3.4b[3]
	sdot	v23.4s, v16.16b, v4.4b[3]
	sdot	v24.4s, v16.16b, v5.4b[3]
	tbl	v3.16b, { v28.16b }, v13.16b
	tbl	v4.16b, { v31.16b }, v14.16b
	tbl	v5.16b, { v8.16b }, v15.16b
	sdot	v25.4s, v16.16b, v6.4b[3]
	ldp	q6, q7, [x30, #-64]
	ushr	v16.16b, v26.16b, #4
	ushr	v26.16b, v27.16b, #4
	ushr	v27.16b, v30.16b, #4
	sdot	v22.4s, v6.16b, v3.4b[0]
	sdot	v23.4s, v6.16b, v4.4b[0]
	sdot	v24.4s, v6.16b, v5.4b[0]
	sdot	v25.4s, v6.16b, v2.4b[0]
	tbl	v30.16b, { v9.16b }, v26.16b
	sdot	v22.4s, v7.16b, v3.4b[1]
	sdot	v23.4s, v7.16b, v4.4b[1]
	sdot	v24.4s, v7.16b, v5.4b[1]
	sdot	v25.4s, v7.16b, v2.4b[1]
	ldp	q6, q7, [x30, #-32]
	sdot	v22.4s, v6.16b, v3.4b[2]
	sdot	v23.4s, v6.16b, v4.4b[2]
	sdot	v24.4s, v6.16b, v5.4b[2]
	sdot	v25.4s, v6.16b, v2.4b[2]
	ushr	v6.16b, v29.16b, #4
	tbl	v29.16b, { v10.16b }, v16.16b
	tbl	v10.16b, { v0.16b }, v27.16b
	tbl	v27.16b, { v12.16b }, v27.16b
	tbl	v9.16b, { v11.16b }, v6.16b
	sdot	v22.4s, v7.16b, v3.4b[3]
	sdot	v23.4s, v7.16b, v4.4b[3]
	sdot	v24.4s, v7.16b, v5.4b[3]
	sdot	v25.4s, v7.16b, v2.4b[3]
	ldp	q0, q2, [x30]
	sdot	v22.4s, v0.16b, v29.4b[0]
	sdot	v23.4s, v0.16b, v30.4b[0]
	sdot	v24.4s, v0.16b, v9.4b[0]
	sdot	v25.4s, v0.16b, v10.4b[0]
	ldp	q0, q3, [x30, #32]
	sdot	v22.4s, v2.16b, v29.4b[1]
	sdot	v23.4s, v2.16b, v30.4b[1]
	sdot	v24.4s, v2.16b, v9.4b[1]
	sdot	v25.4s, v2.16b, v10.4b[1]
	tbl	v2.16b, { v31.16b }, v26.16b
	tbl	v26.16b, { v8.16b }, v6.16b
	sdot	v22.4s, v0.16b, v29.4b[2]
	sdot	v23.4s, v0.16b, v30.4b[2]
	sdot	v24.4s, v0.16b, v9.4b[2]
	sdot	v25.4s, v0.16b, v10.4b[2]
	tbl	v0.16b, { v28.16b }, v16.16b
	sdot	v22.4s, v3.16b, v29.4b[3]
	sdot	v23.4s, v3.16b, v30.4b[3]
	sdot	v24.4s, v3.16b, v9.4b[3]
	sdot	v25.4s, v3.16b, v10.4b[3]
	ldp	q3, q4, [x30, #64]
	sdot	v22.4s, v3.16b, v0.4b[0]
	sdot	v23.4s, v3.16b, v2.4b[0]
	sdot	v24.4s, v3.16b, v26.4b[0]
	sdot	v25.4s, v3.16b, v27.4b[0]
	sdot	v22.4s, v4.16b, v0.4b[1]
	sdot	v23.4s, v4.16b, v2.4b[1]
	sdot	v24.4s, v4.16b, v26.4b[1]
	sdot	v25.4s, v4.16b, v27.4b[1]
	ldp	q3, q4, [x30, #96]
	add	x30, x30, #256
	sdot	v22.4s, v3.16b, v0.4b[2]
	sdot	v23.4s, v3.16b, v2.4b[2]
	sdot	v24.4s, v3.16b, v26.4b[2]
	sdot	v25.4s, v3.16b, v27.4b[2]
	dup	v3.4s, w10
	sdot	v22.4s, v4.16b, v0.4b[3]
	sdot	v23.4s, v4.16b, v2.4b[3]
	sdot	v24.4s, v4.16b, v26.4b[3]
	sdot	v25.4s, v4.16b, v27.4b[3]
	dup	v0.4s, w11
	dup	v2.4s, w8
	dup	v4.4s, w9
	mla	v21.4s, v22.4s, v3.4s
	mla	v20.4s, v23.4s, v0.4s
	mla	v19.4s, v24.4s, v2.4s
	mla	v18.4s, v25.4s, v4.4s
	b.ne	.LBB3_56
// %bb.57:                              //   in Loop: Header=BB3_55 Depth=3
	lsl	x8, x13, #2
	scvtf	v0.4s, v21.4s
	scvtf	v2.4s, v20.4s
	ldr	q3, [x19, #304]                 // 16-byte Folded Reload
	scvtf	v19.4s, v19.4s
	scvtf	v18.4s, v18.4s
	ldr	q20, [x24, x8]
	add	x13, x13, #4
	add	x5, x5, #64
	add	x21, x21, #64
	add	x22, x22, #64
	add	x23, x23, #64
	fmla	v3.4s, v20.4s, v0.4s
	ldp	q4, q0, [x19, #272]             // 32-byte Folded Reload
	fmla	v17.4s, v20.4s, v18.4s
	add	x3, x3, #4
	add	x6, x6, #4
	add	x7, x7, #4
	cmp	x13, x15
	add	x20, x20, #4
	fmla	v0.4s, v20.4s, v2.4s
	fmla	v4.4s, v20.4s, v19.4s
	add	x27, x27, #1024
	mov	v2.16b, v0.16b
	b.lo	.LBB3_55
// %bb.58:                              //   in Loop: Header=BB3_54 Depth=2
	ldr	x10, [x19, #184]                // 8-byte Folded Reload
	ldrsw	x8, [x10, #8]
	cmp	x1, x8
	b.ge	.LBB3_53
// %bb.59:                              //   in Loop: Header=BB3_54 Depth=2
	ldp	q0, q5, [x19, #112]             // 32-byte Folded Reload
	ldp	x8, x9, [x19, #152]             // 16-byte Folded Reload
	fmul	v6.4s, v3.4s, v5.s[0]
	fmul	v7.4s, v2.4s, v0.s[0]
	ldp	q0, q2, [x19, #80]              // 32-byte Folded Reload
	mul	x8, x1, x8
	fmul	v16.4s, v4.4s, v2.s[0]
	fmul	v17.4s, v17.4s, v0.s[0]
	trn1	v0.4s, v6.4s, v7.4s
	lsl	x8, x8, #2
	trn1	v2.4s, v16.4s, v17.4s
	mov	v18.16b, v0.16b
	mov	v18.d[1], v2.d[0]
	str	q18, [x9, x8]
	orr	x8, x1, #0x1
	ldrsw	x9, [x10, #8]
	cmp	x8, x9
	b.ge	.LBB3_53
// %bb.60:                              //   in Loop: Header=BB3_54 Depth=2
	trn2	v6.4s, v6.4s, v7.4s
	ldp	x11, x9, [x19, #152]            // 16-byte Folded Reload
	trn2	v7.4s, v16.4s, v17.4s
	mul	x8, x8, x11
	mov	v16.16b, v6.16b
	mov	v16.d[1], v7.d[0]
	lsl	x8, x8, #2
	str	q16, [x9, x8]
	orr	x8, x1, #0x2
	ldrsw	x9, [x10, #8]
	cmp	x8, x9
	b.ge	.LBB3_53
// %bb.61:                              //   in Loop: Header=BB3_54 Depth=2
	ldp	x11, x9, [x19, #152]            // 16-byte Folded Reload
	zip2	v0.2d, v0.2d, v2.2d
	mul	x8, x8, x11
	lsl	x8, x8, #2
	str	q0, [x9, x8]
	orr	x8, x1, #0x3
	ldrsw	x9, [x10, #8]
	cmp	x8, x9
	b.ge	.LBB3_53
// %bb.62:                              //   in Loop: Header=BB3_54 Depth=2
	ldp	x10, x9, [x19, #152]            // 16-byte Folded Reload
	zip2	v0.2d, v6.2d, v7.2d
	mul	x8, x8, x10
	lsl	x8, x8, #2
	str	q0, [x9, x8]
	b	.LBB3_53
.LBB3_63:
	cmp	w2, #1
	add	x14, x13, x13, lsl #1
	movi	d1, #0000000000000000
	ldr	x11, [x19, #64]                 // 8-byte Folded Reload
	csinc	w15, w2, wzr, gt
	sxtw	x8, w4
	sxtw	x9, w5
	lsl	x10, x13, #2
	lsl	x12, x13, #4
	add	x11, x11, w4, sxtw #2
	lsl	x13, x13, #3
	lsl	x14, x14, #2
	ubfiz	x15, x15, #2, #32
	b	.LBB3_65
.LBB3_64:                               //   in Loop: Header=BB3_65 Depth=1
	add	x8, x8, #4
	add	x11, x11, #16
	cmp	x8, x9
	b.ge	.LBB3_72
.LBB3_65:                               // =>This Loop Header: Depth=1
                                        //     Child Loop BB3_67 Depth 2
	madd	x17, x7, x8, x6
	mov	x16, xzr
	add	x0, x17, x7
	ldr	h0, [x17]
	ldr	h2, [x0]
	add	x17, x0, x7
	fcvt	s0, h0
	ldr	h3, [x17]
	ldr	h4, [x17, x7]
	fcvt	s2, h2
	mov	x17, x11
	fcvt	s3, h3
	fcvt	s4, h4
	fmul	s0, s17, s0
	fmul	s2, s17, s2
	fmul	s3, s17, s3
	fmul	s4, s17, s4
	fmul	s0, s0, s1
	fmul	s2, s2, s1
	fmul	s3, s3, s1
	fmul	s4, s4, s1
	dup	v0.4s, v0.s[0]
	dup	v2.4s, v2.s[0]
	dup	v3.4s, v3.s[0]
	dup	v4.4s, v4.s[0]
	trn1	v5.4s, v0.4s, v2.4s
	trn2	v6.4s, v0.4s, v2.4s
	trn1	v7.4s, v3.4s, v4.4s
	trn2	v16.4s, v3.4s, v4.4s
	mov	v2.16b, v5.16b
	mov	v3.16b, v6.16b
	zip2	v0.2d, v5.2d, v7.2d
	zip2	v4.2d, v6.2d, v16.2d
	mov	v2.d[1], v7.d[0]
	mov	v3.d[1], v16.d[0]
	b	.LBB3_67
.LBB3_66:                               //   in Loop: Header=BB3_67 Depth=2
	add	x16, x16, #4
	add	x17, x17, x12
	cmp	x15, x16
	b.eq	.LBB3_64
.LBB3_67:                               //   Parent Loop BB3_65 Depth=1
                                        // =>  This Inner Loop Header: Depth=2
	ldrsw	x0, [x1, #8]
	cmp	x16, x0
	b.ge	.LBB3_66
// %bb.68:                              //   in Loop: Header=BB3_67 Depth=2
	str	q2, [x17]
	add	x2, x16, #1
	ldrsw	x0, [x1, #8]
	cmp	x2, x0
	b.ge	.LBB3_66
// %bb.69:                              //   in Loop: Header=BB3_67 Depth=2
	str	q3, [x17, x10]
	add	x2, x16, #2
	ldrsw	x0, [x1, #8]
	cmp	x2, x0
	b.ge	.LBB3_66
// %bb.70:                              //   in Loop: Header=BB3_67 Depth=2
	str	q0, [x17, x13]
	add	x2, x16, #3
	ldrsw	x0, [x1, #8]
	cmp	x2, x0
	b.ge	.LBB3_66
// %bb.71:                              //   in Loop: Header=BB3_67 Depth=2
	str	q4, [x17, x14]
	b	.LBB3_66
.LBB3_72:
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
.Lfunc_end3:
	.size	nvqb_lane2, .Lfunc_end3-nvqb_lane2
	.cfi_endproc
                                        // -- End function
	.p2align	2                               // -- Begin function nvqb_lane
	.type	nvqb_lane,@function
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
	b.lt	.LBB4_72
// %bb.1:
	ldp	x12, x7, [x0, #16]
	cmp	w16, #1
	add	x6, x12, #512
	b.lt	.LBB4_33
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
	b.ls	.LBB4_35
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
	b	.LBB4_5
.LBB4_4:                                //   in Loop: Header=BB4_5 Depth=1
	ldr	x11, [x19, #432]                // 8-byte Folded Reload
	add	x8, x8, #1
	cmp	x8, x2
	add	x7, x7, x11
	b.eq	.LBB4_48
.LBB4_5:                                // =>This Loop Header: Depth=1
                                        //     Child Loop BB4_15 Depth 2
                                        //     Child Loop BB4_27 Depth 2
                                        //     Child Loop BB4_19 Depth 2
	lsl	x25, x8, #2
	cmp	x25, x13
	b.hs	.LBB4_10
// %bb.6:                               //   in Loop: Header=BB4_5 Depth=1
	ldr	x26, [x0, x25, lsl #3]
	mov	w27, #16                        // =0x10
	orr	x21, x25, #0x1
	cmp	x21, x13
	b.lo	.LBB4_11
.LBB4_7:                                //   in Loop: Header=BB4_5 Depth=1
	mov	x30, xzr
	mov	x28, x3
	orr	x22, x25, #0x2
	cmp	x22, x13
	b.lo	.LBB4_12
.LBB4_8:                                //   in Loop: Header=BB4_5 Depth=1
	mov	x6, xzr
	mov	x20, x3
	orr	x23, x25, #0x3
	cmp	x23, x13
	b.lo	.LBB4_13
.LBB4_9:                                //   in Loop: Header=BB4_5 Depth=1
	mov	x5, xzr
	mov	x15, x3
	b	.LBB4_14
.LBB4_10:                               //   in Loop: Header=BB4_5 Depth=1
	mov	x27, xzr
	mov	x26, x3
	orr	x21, x25, #0x1
	cmp	x21, x13
	b.hs	.LBB4_7
.LBB4_11:                               //   in Loop: Header=BB4_5 Depth=1
	ldr	x28, [x0, x21, lsl #3]
	mov	w30, #16                        // =0x10
	orr	x22, x25, #0x2
	cmp	x22, x13
	b.hs	.LBB4_8
.LBB4_12:                               //   in Loop: Header=BB4_5 Depth=1
	ldr	x20, [x0, x22, lsl #3]
	mov	w6, #16                         // =0x10
	orr	x23, x25, #0x3
	cmp	x23, x13
	b.hs	.LBB4_9
.LBB4_13:                               //   in Loop: Header=BB4_5 Depth=1
	ldr	x15, [x0, x23, lsl #3]
	mov	w5, #16                         // =0x10
.LBB4_14:                               //   in Loop: Header=BB4_5 Depth=1
	madd	x4, x17, x8, x24
	mov	w11, wzr
.LBB4_15:                               //   Parent Loop BB4_5 Depth=1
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
	b.lt	.LBB4_15
// %bb.16:                              //   in Loop: Header=BB4_5 Depth=1
	cmp	x25, x13
	b.hs	.LBB4_25
// %bb.17:                              //   in Loop: Header=BB4_5 Depth=1
	ldr	x15, [x10, x25, lsl #3]
	mov	x11, xzr
	mov	x4, x7
	b	.LBB4_19
.LBB4_18:                               //   in Loop: Header=BB4_19 Depth=2
	add	x11, x11, #1
	str	s2, [x4, #4]
	add	x4, x4, #16
	cmp	x9, x11
	b.eq	.LBB4_4
.LBB4_19:                               //   Parent Loop BB4_5 Depth=1
                                        // =>  This Inner Loop Header: Depth=2
	movi	d1, #0000000000000000
	movi	d2, #0000000000000000
	ldr	s3, [x15, x11, lsl #2]
	cmp	x21, x13
	stur	s3, [x4, #-8]
	b.lo	.LBB4_22
// %bb.20:                              //   in Loop: Header=BB4_19 Depth=2
	cmp	x22, x13
	stur	s2, [x4, #-4]
	b.lo	.LBB4_23
.LBB4_21:                               //   in Loop: Header=BB4_19 Depth=2
	movi	d2, #0000000000000000
	cmp	x23, x13
	str	s1, [x4]
	b.hs	.LBB4_18
	b	.LBB4_24
.LBB4_22:                               //   in Loop: Header=BB4_19 Depth=2
	ldr	x5, [x10, x21, lsl #3]
	ldr	s2, [x5, x11, lsl #2]
	cmp	x22, x13
	stur	s2, [x4, #-4]
	b.hs	.LBB4_21
.LBB4_23:                               //   in Loop: Header=BB4_19 Depth=2
	ldr	x5, [x10, x22, lsl #3]
	ldr	s1, [x5, x11, lsl #2]
	movi	d2, #0000000000000000
	cmp	x23, x13
	str	s1, [x4]
	b.hs	.LBB4_18
.LBB4_24:                               //   in Loop: Header=BB4_19 Depth=2
	ldr	x5, [x10, x23, lsl #3]
	ldr	s2, [x5, x11, lsl #2]
	b	.LBB4_18
.LBB4_25:                               //   in Loop: Header=BB4_5 Depth=1
	mov	x11, xzr
	mov	x15, x7
	b	.LBB4_27
.LBB4_26:                               //   in Loop: Header=BB4_27 Depth=2
	add	x11, x11, #1
	str	s2, [x15, #4]
	add	x15, x15, #16
	cmp	x9, x11
	b.eq	.LBB4_4
.LBB4_27:                               //   Parent Loop BB4_5 Depth=1
                                        // =>  This Inner Loop Header: Depth=2
	movi	d1, #0000000000000000
	movi	d2, #0000000000000000
	cmp	x21, x13
	stur	wzr, [x15, #-8]
	b.lo	.LBB4_30
// %bb.28:                              //   in Loop: Header=BB4_27 Depth=2
	cmp	x22, x13
	stur	s2, [x15, #-4]
	b.lo	.LBB4_31
.LBB4_29:                               //   in Loop: Header=BB4_27 Depth=2
	movi	d2, #0000000000000000
	cmp	x23, x13
	str	s1, [x15]
	b.hs	.LBB4_26
	b	.LBB4_32
.LBB4_30:                               //   in Loop: Header=BB4_27 Depth=2
	ldr	x4, [x10, x21, lsl #3]
	ldr	s2, [x4, x11, lsl #2]
	cmp	x22, x13
	stur	s2, [x15, #-4]
	b.hs	.LBB4_29
.LBB4_31:                               //   in Loop: Header=BB4_27 Depth=2
	ldr	x4, [x10, x22, lsl #3]
	ldr	s1, [x4, x11, lsl #2]
	movi	d2, #0000000000000000
	cmp	x23, x13
	str	s1, [x15]
	b.hs	.LBB4_26
.LBB4_32:                               //   in Loop: Header=BB4_27 Depth=2
	ldr	x4, [x10, x23, lsl #3]
	ldr	s2, [x4, x11, lsl #2]
	b	.LBB4_26
.LBB4_33:
	cmp	w4, w5
	b.ge	.LBB4_72
// %bb.34:
	mov	w8, w3
	sxtw	x13, w8
	b	.LBB4_63
.LBB4_35:
	cmp	w2, #1
	adrp	x10, nvqb_interleave.zero
	add	x10, x10, :lo12:nvqb_interleave.zero
	csinc	w9, w2, wzr, gt
.LBB4_36:                               // =>This Loop Header: Depth=1
                                        //     Child Loop BB4_46 Depth 2
	lsl	x3, x8, #2
	cmp	x3, x13
	b.hs	.LBB4_41
// %bb.37:                              //   in Loop: Header=BB4_36 Depth=1
	ldr	x11, [x0, x3, lsl #3]
	mov	w2, #16                         // =0x10
	orr	x15, x3, #0x1
	cmp	x15, x13
	b.lo	.LBB4_42
.LBB4_38:                               //   in Loop: Header=BB4_36 Depth=1
	mov	x20, xzr
	mov	x7, x10
	orr	x15, x3, #0x2
	cmp	x15, x13
	b.lo	.LBB4_43
.LBB4_39:                               //   in Loop: Header=BB4_36 Depth=1
	mov	x6, xzr
	mov	x15, x10
	orr	x3, x3, #0x3
	cmp	x3, x13
	b.lo	.LBB4_44
.LBB4_40:                               //   in Loop: Header=BB4_36 Depth=1
	mov	x5, xzr
	mov	x3, x10
	b	.LBB4_45
.LBB4_41:                               //   in Loop: Header=BB4_36 Depth=1
	mov	x2, xzr
	mov	x11, x10
	orr	x15, x3, #0x1
	cmp	x15, x13
	b.hs	.LBB4_38
.LBB4_42:                               //   in Loop: Header=BB4_36 Depth=1
	ldr	x7, [x0, x15, lsl #3]
	mov	w20, #16                        // =0x10
	orr	x15, x3, #0x2
	cmp	x15, x13
	b.hs	.LBB4_39
.LBB4_43:                               //   in Loop: Header=BB4_36 Depth=1
	ldr	x15, [x0, x15, lsl #3]
	mov	w6, #16                         // =0x10
	orr	x3, x3, #0x3
	cmp	x3, x13
	b.hs	.LBB4_40
.LBB4_44:                               //   in Loop: Header=BB4_36 Depth=1
	ldr	x3, [x0, x3, lsl #3]
	mov	w5, #16                         // =0x10
.LBB4_45:                               //   in Loop: Header=BB4_36 Depth=1
	madd	x4, x17, x8, x24
	mov	w21, wzr
.LBB4_46:                               //   Parent Loop BB4_36 Depth=1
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
	b.lt	.LBB4_46
// %bb.47:                              //   in Loop: Header=BB4_36 Depth=1
	add	x8, x8, #1
	cmp	x8, x9
	b.ne	.LBB4_36
.LBB4_48:
	ldr	x5, [x19, #400]                 // 8-byte Folded Reload
	ldr	x4, [x19, #384]                 // 8-byte Folded Reload
	ldr	w2, [x19, #416]                 // 4-byte Folded Reload
	ldp	x6, x7, [x19, #96]              // 16-byte Folded Reload
	ldr	w11, [x19, #368]                // 4-byte Folded Reload
	cmp	w4, w5
	ldr	x8, [x19, #352]                 // 8-byte Folded Reload
	b.ge	.LBB4_72
// %bb.49:
	sxtw	x13, w8
	cmp	w14, #63
	b.le	.LBB4_63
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
	b	.LBB4_52
.LBB4_51:                               //   in Loop: Header=BB4_52 Depth=1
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
	b.ge	.LBB4_72
.LBB4_52:                               // =>This Loop Header: Depth=1
                                        //     Child Loop BB4_54 Depth 2
                                        //       Child Loop BB4_55 Depth 3
                                        //         Child Loop BB4_56 Depth 4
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
	b	.LBB4_54
.LBB4_53:                               //   in Loop: Header=BB4_54 Depth=2
	ldp	x9, x8, [x19, #216]             // 16-byte Folded Reload
	add	x25, x25, #1
	cmp	x25, x9
	add	x0, x0, x8
	b.eq	.LBB4_51
.LBB4_54:                               //   Parent Loop BB4_52 Depth=1
                                        // =>  This Loop Header: Depth=2
                                        //       Child Loop BB4_55 Depth 3
                                        //         Child Loop BB4_56 Depth 4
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
.LBB4_55:                               //   Parent Loop BB4_52 Depth=1
                                        //     Parent Loop BB4_54 Depth=2
                                        // =>    This Loop Header: Depth=3
                                        //         Child Loop BB4_56 Depth 4
	stp	q5, q4, [x19, #304]             // 32-byte Folded Spill
	mov	x16, xzr
	movi	v17.2d, #0000000000000000
	stp	q3, q2, [x19, #336]             // 32-byte Folded Spill
	movi	v3.2d, #0000000000000000
	movi	v2.2d, #0000000000000000
	movi	v0.2d, #0000000000000000
	mov	x30, x27
.LBB4_56:                               //   Parent Loop BB4_52 Depth=1
                                        //     Parent Loop BB4_54 Depth=2
                                        //       Parent Loop BB4_55 Depth=3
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
	b.ne	.LBB4_56
// %bb.57:                              //   in Loop: Header=BB4_55 Depth=3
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
	b.lo	.LBB4_55
// %bb.58:                              //   in Loop: Header=BB4_54 Depth=2
	ldrsw	x8, [x1, #8]
	cmp	x28, x8
	b.ge	.LBB4_53
// %bb.59:                              //   in Loop: Header=BB4_54 Depth=2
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
	b.ge	.LBB4_53
// %bb.60:                              //   in Loop: Header=BB4_54 Depth=2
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
	b.ge	.LBB4_53
// %bb.61:                              //   in Loop: Header=BB4_54 Depth=2
	ldp	x10, x9, [x19, #200]            // 16-byte Folded Reload
	zip2	v6.2d, v6.2d, v7.2d
	mul	x8, x8, x10
	lsl	x8, x8, #2
	str	q6, [x9, x8]
	orr	x8, x28, #0x3
	ldrsw	x9, [x1, #8]
	cmp	x8, x9
	b.ge	.LBB4_53
// %bb.62:                              //   in Loop: Header=BB4_54 Depth=2
	ldp	x10, x9, [x19, #200]            // 16-byte Folded Reload
	zip2	v6.2d, v16.2d, v17.2d
	mul	x8, x8, x10
	lsl	x8, x8, #2
	str	q6, [x9, x8]
	b	.LBB4_53
.LBB4_63:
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
	b	.LBB4_65
.LBB4_64:                               //   in Loop: Header=BB4_65 Depth=1
	add	x8, x8, #4
	add	x11, x11, #16
	cmp	x8, x9
	b.ge	.LBB4_72
.LBB4_65:                               // =>This Loop Header: Depth=1
                                        //     Child Loop BB4_67 Depth 2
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
	b	.LBB4_67
.LBB4_66:                               //   in Loop: Header=BB4_67 Depth=2
	add	x16, x16, #4
	add	x17, x17, x12
	cmp	x15, x16
	b.eq	.LBB4_64
.LBB4_67:                               //   Parent Loop BB4_65 Depth=1
                                        // =>  This Inner Loop Header: Depth=2
	ldrsw	x0, [x1, #8]
	cmp	x16, x0
	b.ge	.LBB4_66
// %bb.68:                              //   in Loop: Header=BB4_67 Depth=2
	str	q3, [x17]
	add	x2, x16, #1
	ldrsw	x0, [x1, #8]
	cmp	x2, x0
	b.ge	.LBB4_66
// %bb.69:                              //   in Loop: Header=BB4_67 Depth=2
	str	q4, [x17, x10]
	add	x2, x16, #2
	ldrsw	x0, [x1, #8]
	cmp	x2, x0
	b.ge	.LBB4_66
// %bb.70:                              //   in Loop: Header=BB4_67 Depth=2
	str	q2, [x17, x13]
	add	x2, x16, #3
	ldrsw	x0, [x1, #8]
	cmp	x2, x0
	b.ge	.LBB4_66
// %bb.71:                              //   in Loop: Header=BB4_67 Depth=2
	str	q5, [x17, x14]
	b	.LBB4_66
.LBB4_72:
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
.Lfunc_end4:
	.size	nvqb_lane, .Lfunc_end4-nvqb_lane
	.cfi_endproc
                                        // -- End function
	.section	.rodata.cst8,"aM",@progbits,8
	.p2align	3, 0x0                          // -- Begin function main
.LCPI5_0:
	.xword	0x3ee4f8b588e368f1              // double 1.0000000000000001E-5
	.text
	.globl	main
	.p2align	2
	.type	main,@function
main:                                   // @main
	.cfi_startproc
// %bb.0:
	str	d8, [sp, #-112]!                // 8-byte Folded Spill
	.cfi_def_cfa_offset 112
	stp	x29, x30, [sp, #16]             // 16-byte Folded Spill
	stp	x28, x27, [sp, #32]             // 16-byte Folded Spill
	stp	x26, x25, [sp, #48]             // 16-byte Folded Spill
	stp	x24, x23, [sp, #64]             // 16-byte Folded Spill
	stp	x22, x21, [sp, #80]             // 16-byte Folded Spill
	stp	x20, x19, [sp, #96]             // 16-byte Folded Spill
	add	x29, sp, #16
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
	.cfi_offset b8, -112
	sub	sp, sp, #688
	ldr	x0, [x1, #8]
	adrp	x1, .L.str
	add	x1, x1, :lo12:.L.str
	bl	fopen
	mov	x21, x0
	sub	x0, x29, #4
	mov	w1, #4                          // =0x4
	mov	w2, #1                          // =0x1
	mov	x3, x21
	mov	w28, #1                         // =0x1
	bl	fread
	cmp	x0, #1
                                        // kill: def $w28 killed $w28 killed $x28 def $x28
	b.ne	.LBB5_35
// %bb.1:
	sub	x0, x29, #8
	mov	w1, #4                          // =0x4
	mov	w2, #1                          // =0x1
	mov	x3, x21
	mov	w28, #1                         // =0x1
	bl	fread
	cmp	x0, #1
	b.ne	.LBB5_35
// %bb.2:
	sub	x0, x29, #28
	mov	w1, #4                          // =0x4
	mov	w2, #1                          // =0x1
	mov	x3, x21
	mov	w28, #1                         // =0x1
	bl	fread
	cmp	x0, #1
                                        // kill: def $w28 killed $w28 killed $x28 def $x28
	b.ne	.LBB5_35
// %bb.3:
	ldp	w19, w20, [x29, #-8]
	mov	w0, #64                         // =0x40
	lsr	w8, w19, #6
	add	w8, w8, w19, lsr #2
	add	w23, w8, #2
	umull	x8, w23, w20
	add	x22, x8, #512
	add	x8, x8, #575
	and	x1, x8, #0x7fffffffffffffc0
	bl	aligned_alloc
	mov	w1, #1                          // =0x1
	mov	x2, x22
	mov	x3, x21
	str	x0, [sp, #80]                   // 8-byte Folded Spill
	mov	w28, #1                         // =0x1
	bl	fread
	cmp	x0, x22
                                        // kill: def $w28 killed $w28 killed $x28 def $x28
	b.ne	.LBB5_35
// %bb.4:
	ldur	w22, [x29, #-28]
	umull	x28, w22, w19
	mov	x0, x28
	bl	malloc
	lsr	x8, x19, #8
	mov	x24, x0
	umull	x27, w22, w8
	str	x8, [sp, #24]                   // 8-byte Folded Spill
	lsl	x8, x27, #2
	mov	x0, x8
	bl	malloc
	umull	x8, w22, w20
	mov	x26, x0
	stp	x22, x8, [sp, #64]              // 16-byte Folded Spill
	lsl	x22, x8, #2
	mov	x0, x22
	bl	malloc
	str	x0, [sp, #88]                   // 8-byte Folded Spill
	mov	x0, x22
	str	x22, [sp, #56]                  // 8-byte Folded Spill
	bl	malloc
	mov	x25, x0
	mov	x0, x24
	mov	w1, #1                          // =0x1
	mov	x2, x28
	mov	x3, x21
	str	x24, [sp, #40]                  // 8-byte Folded Spill
	mov	w22, #1                         // =0x1
	bl	fread
	cmp	x0, x28
	mov	w28, w22
	b.ne	.LBB5_35
// %bb.5:
	mov	x0, x26
	mov	w1, #4                          // =0x4
	mov	x2, x27
	mov	x3, x21
	bl	fread
	cmp	x0, x27
	b.ne	.LBB5_32
// %bb.6:
	ldr	x22, [sp, #72]                  // 8-byte Folded Reload
	ldr	x0, [sp, #88]                   // 8-byte Folded Reload
	mov	w1, #4                          // =0x4
	mov	x3, x21
	mov	x2, x22
	bl	fread
	cmp	x0, x22
	b.ne	.LBB5_32
// %bb.7:
	mov	w8, #12                         // =0xc
	stp	w19, wzr, [x29, #-56]
	stp	w8, w20, [x29, #-64]
	ldr	x8, [sp, #80]                   // 8-byte Folded Reload
	stp	x8, x23, [x29, #-48]
	ldr	x8, [sp, #64]                   // 8-byte Folded Reload
	cbz	w8, .LBB5_33
// %bb.8:
	sub	w10, w20, #4
	sub	w8, w20, #1
	movi	d8, #0000000000000000
	stp	w8, w10, [sp, #48]              // 8-byte Folded Spill
	ldr	x10, [sp, #24]                  // 8-byte Folded Reload
	add	x8, sp, #96
	lsl	x22, x19, #1
	mov	w9, wzr
	lsl	x21, x10, #2
	lsl	x24, x10, #3
	add	x10, x8, #280
	add	x8, x8, #272
	stp	x8, x26, [sp, #24]              // 16-byte Folded Spill
	ldr	x8, [sp, #88]                   // 8-byte Folded Reload
	add	x8, x8, #16
	stp	x8, x10, [sp, #8]               // 16-byte Folded Spill
	add	x8, x25, #16
	str	x8, [sp]                        // 8-byte Folded Spill
	b	.LBB5_10
.LBB5_9:                                //   in Loop: Header=BB5_10 Depth=1
	ldr	w9, [sp, #80]                   // 4-byte Folded Reload
	add	w9, w9, #1
	cmp	w9, #5
	b.eq	.LBB5_34
.LBB5_10:                               // =>This Loop Header: Depth=1
                                        //     Child Loop BB5_15 Depth 2
                                        //       Child Loop BB5_19 Depth 3
                                        //       Child Loop BB5_22 Depth 3
                                        //       Child Loop BB5_27 Depth 3
                                        //       Child Loop BB5_30 Depth 3
	cmp	w9, #2
	mov	w8, #17                         // =0x11
	mov	w10, #3                         // =0x3
	csel	w11, w10, w8, lo
	cmp	w9, #4
	mov	w8, #2                          // =0x2
	cinc	w8, w8, eq
	cmp	w9, #1
	adrp	x10, .L_MergedGlobals
	add	x10, x10, :lo12:.L_MergedGlobals
	csinc	w8, w8, wzr, ne
	cmp	w9, #4
	str	w11, [sp, #72]                  // 4-byte Folded Spill
	stp	w11, w8, [x10]
	b.ne	.LBB5_12
// %bb.11:                              //   in Loop: Header=BB5_10 Depth=1
	mov	w11, #3                         // =0x3
	adrp	x8, .L_MergedGlobals
	mov	w10, #3                         // =0x3
	str	w10, [sp, #72]                  // 4-byte Folded Spill
	str	w11, [x8, :lo12:.L_MergedGlobals]
.LBB5_12:                               //   in Loop: Header=BB5_10 Depth=1
	cmp	w9, #3
	mov	w26, wzr
	str	w9, [sp, #80]                   // 4-byte Folded Spill
	cset	w8, eq
	adrp	x9, nvqb_small
	mov	w28, #1                         // =0x1
	mov	w27, w20
	str	w8, [x9, :lo12:nvqb_small]
	b	.LBB5_15
.LBB5_13:                               //   in Loop: Header=BB5_15 Depth=2
	mov	x8, #9221120237041090560        // =0x7ff8000000000000
	ldr	w1, [sp, #80]                   // 4-byte Folded Reload
	fmov	d0, x8
.LBB5_14:                               //   in Loop: Header=BB5_15 Depth=2
	fsqrt	d0, d0
	sub	w8, w23, #1
	ldr	x9, [sp, #88]                   // 8-byte Folded Reload
	mul	w8, w8, w20
	ldr	w2, [sp, #72]                   // 4-byte Folded Reload
	adrp	x0, .L.str.1
	add	x0, x0, :lo12:.L.str.1
	mov	w3, w23
	mov	w4, w20
	mov	w5, w19
	ldr	s1, [x25, w8, uxtw #2]
	ldr	s2, [x9, w8, uxtw #2]
	fcvt	d1, s1
	fcvt	d2, s2
	fcmp	d0, d8
	fcsel	d8, d0, d8, gt
	bl	printf
	ldr	x8, [sp, #64]                   // 8-byte Folded Reload
	add	w28, w23, #1
	add	w26, w26, #1
	add	w27, w27, w20
	cmp	w28, w8
	b.hi	.LBB5_9
.LBB5_15:                               //   Parent Loop BB5_10 Depth=1
                                        // =>  This Loop Header: Depth=2
                                        //       Child Loop BB5_19 Depth 3
                                        //       Child Loop BB5_22 Depth 3
                                        //       Child Loop BB5_27 Depth 3
                                        //       Child Loop BB5_30 Depth 3
	add	x8, sp, #96
	mov	w1, wzr
	mov	w2, #536                        // =0x218
	add	x0, x8, #8
	mov	w23, w28
	bl	memset
	mov	w8, #2                          // =0x2
	str	w28, [sp, #104]
	stp	w8, w19, [sp, #96]
	cbz	w28, .LBB5_23
// %bb.16:                              //   in Loop: Header=BB5_15 Depth=2
	cmp	w23, #1
	b.ne	.LBB5_18
// %bb.17:                              //   in Loop: Header=BB5_15 Depth=2
	mov	x8, xzr
	b	.LBB5_21
.LBB5_18:                               //   in Loop: Header=BB5_15 Depth=2
	ldp	x11, x12, [sp, #32]             // 16-byte Folded Reload
	and	x9, x23, #0xfffffffe
	ldr	x10, [sp, #16]                  // 8-byte Folded Reload
	and	x8, x23, #0xfffffffe
.LBB5_19:                               //   Parent Loop BB5_10 Depth=1
                                        //     Parent Loop BB5_15 Depth=2
                                        // =>    This Inner Loop Header: Depth=3
	add	x13, x12, x19
	add	x14, x11, x21
	subs	x9, x9, #2
	stp	x12, x13, [x10, #-136]
	add	x12, x12, x22
	stp	x11, x14, [x10, #-8]
	add	x11, x11, x24
	add	x10, x10, #16
	b.ne	.LBB5_19
// %bb.20:                              //   in Loop: Header=BB5_15 Depth=2
	cmp	x8, x23
	b.eq	.LBB5_23
.LBB5_21:                               //   in Loop: Header=BB5_15 Depth=2
	ldp	x10, x9, [sp, #32]              // 16-byte Folded Reload
	ldr	x11, [sp, #24]                  // 8-byte Folded Reload
	nop
	umaddl	x9, w19, w8, x9
	umaddl	x10, w21, w8, x10
	add	x11, x11, x8, lsl #3
	sub	x8, x23, x8
.LBB5_22:                               //   Parent Loop BB5_10 Depth=1
                                        //     Parent Loop BB5_15 Depth=2
                                        // =>    This Inner Loop Header: Depth=3
	stur	x9, [x11, #-128]
	add	x9, x9, x19
	subs	x8, x8, #1
	str	x10, [x11], #8
	add	x10, x10, x21
	b.ne	.LBB5_22
.LBB5_23:                               //   in Loop: Header=BB5_15 Depth=2
	ldr	x2, [sp, #56]                   // 8-byte Folded Reload
	mov	x0, x25
	mov	w1, wzr
	mov	w27, w27
	bl	memset
	fmov	s0, #1.00000000
	sub	x0, x29, #64
	add	x1, sp, #96
	mov	x2, x25
	mov	w3, w20
	mov	w4, wzr
	mov	w5, #8                          // =0x8
	bl	nvq2_rows_batch
	fmov	s0, #1.00000000
	ldr	w28, [sp, #52]                  // 4-byte Folded Reload
	sub	x0, x29, #64
	add	x1, sp, #96
	mov	x2, x25
	mov	w3, w20
	mov	w4, #8                          // =0x8
	mov	w5, w28
	bl	nvq2_rows_batch
	fmov	s0, #1.00000000
	mov	w4, w28
	ldr	w28, [sp, #48]                  // 4-byte Folded Reload
	sub	x0, x29, #64
	add	x1, sp, #96
	mov	x2, x25
	mov	w3, w20
	mov	w5, w28
	bl	nvq2_rows_batch
	fmov	s0, #1.00000000
	sub	x0, x29, #64
	add	x1, sp, #96
	mov	x2, x25
	mov	w3, w20
	mov	w4, w28
	mov	w5, w20
	bl	nvq2_rows_batch
	mul	w8, w23, w20
	cmp	w8, #1
	b.lt	.LBB5_13
// %bb.24:                              //   in Loop: Header=BB5_15 Depth=2
	madd	w8, w20, w26, w20
	movi	d0, #0000000000000000
	movi	d1, #0000000000000000
	ldr	w1, [sp, #80]                   // 4-byte Folded Reload
	cmp	w8, #8
	b.hs	.LBB5_26
// %bb.25:                              //   in Loop: Header=BB5_15 Depth=2
	mov	x9, xzr
	b	.LBB5_29
.LBB5_26:                               //   in Loop: Header=BB5_15 Depth=2
	ldp	x11, x12, [sp]                  // 16-byte Folded Reload
	and	x10, x27, #0xfffffff8
	and	x9, x8, #0xfffffff8
.LBB5_27:                               //   Parent Loop BB5_10 Depth=1
                                        //     Parent Loop BB5_15 Depth=2
                                        // =>    This Inner Loop Header: Depth=3
	ldp	q3, q2, [x12, #-16]
	subs	x10, x10, #8
	ldp	q4, q5, [x11, #-16]
	add	x12, x12, #32
	add	x11, x11, #32
	fcvtl	v7.2d, v3.2s
	fsub	v4.4s, v4.4s, v3.4s
	fcvtl2	v3.2d, v3.4s
	fsub	v5.4s, v5.4s, v2.4s
	fmul	v7.2d, v7.2d, v7.2d
	fcvtl	v6.2d, v4.2s
	fcvtl2	v4.2d, v4.4s
	fmul	v3.2d, v3.2d, v3.2d
	mov	d17, v7.d[1]
	fadd	d0, d0, d7
	fmul	v6.2d, v6.2d, v6.2d
	fmul	v4.2d, v4.2d, v4.2d
	fadd	d0, d0, d17
	mov	d17, v3.d[1]
	mov	d16, v6.d[1]
	fadd	d1, d1, d6
	fcvtl	v6.2d, v5.2s
	mov	d7, v4.d[1]
	fcvtl2	v5.2d, v5.4s
	fadd	d0, d0, d3
	fadd	d1, d1, d16
	fcvtl	v16.2d, v2.2s
	fmul	v3.2d, v6.2d, v6.2d
	fcvtl2	v2.2d, v2.4s
	fadd	d0, d0, d17
	fadd	d1, d1, d4
	fmul	v4.2d, v16.2d, v16.2d
	mov	d6, v3.d[1]
	fmul	v2.2d, v2.2d, v2.2d
	fadd	d1, d1, d7
	mov	d7, v4.d[1]
	fadd	d0, d0, d4
	fadd	d1, d1, d3
	fmul	v3.2d, v5.2d, v5.2d
	fadd	d0, d0, d7
	mov	d5, v2.d[1]
	fadd	d1, d1, d6
	mov	d4, v3.d[1]
	fadd	d0, d0, d2
	fadd	d1, d1, d3
	fadd	d0, d0, d5
	fadd	d1, d1, d4
	b.ne	.LBB5_27
// %bb.28:                              //   in Loop: Header=BB5_15 Depth=2
	cmp	x9, x8
	b.eq	.LBB5_31
.LBB5_29:                               //   in Loop: Header=BB5_15 Depth=2
	lsl	x10, x9, #2
	sub	x8, x27, x9
	ldr	x9, [sp, #88]                   // 8-byte Folded Reload
	add	x9, x9, x10
	add	x10, x25, x10
.LBB5_30:                               //   Parent Loop BB5_10 Depth=1
                                        //     Parent Loop BB5_15 Depth=2
                                        // =>    This Inner Loop Header: Depth=3
	ldr	s2, [x10], #4
	subs	x8, x8, #1
	ldr	s3, [x9], #4
	fsub	s2, s2, s3
	fcvt	d3, s3
	fcvt	d2, s2
	fmadd	d0, d3, d3, d0
	fmadd	d1, d2, d2, d1
	b.ne	.LBB5_30
.LBB5_31:                               //   in Loop: Header=BB5_15 Depth=2
	fdiv	d0, d1, d0
	b	.LBB5_14
.LBB5_32:
	mov	w28, #1                         // =0x1
	b	.LBB5_35
.LBB5_33:
	movi	d8, #0000000000000000
	adrp	x8, .L_MergedGlobals
	add	x8, x8, :lo12:.L_MergedGlobals
	mov	x9, #12884901891                // =0x300000003
	str	x9, [x8]
	adrp	x8, nvqb_small
	str	wzr, [x8, :lo12:nvqb_small]
.LBB5_34:
	adrp	x8, .LCPI5_0
	adrp	x9, .L.str.4
	add	x9, x9, :lo12:.L.str.4
	ldr	d0, [x8, :lo12:.LCPI5_0]
	adrp	x8, .L.str.3
	add	x8, x8, :lo12:.L.str.3
	adrp	x0, .L.str.2
	add	x0, x0, :lo12:.L.str.2
	fcmp	d8, d0
	fmov	d0, d8
	csel	x1, x9, x8, pl
	cset	w28, pl
	bl	printf
.LBB5_35:
	mov	w0, w28
	add	sp, sp, #688
	.cfi_def_cfa wsp, 112
	ldp	x20, x19, [sp, #96]             // 16-byte Folded Reload
	ldp	x22, x21, [sp, #80]             // 16-byte Folded Reload
	ldp	x24, x23, [sp, #64]             // 16-byte Folded Reload
	ldp	x26, x25, [sp, #48]             // 16-byte Folded Reload
	ldp	x28, x27, [sp, #32]             // 16-byte Folded Reload
	ldp	x29, x30, [sp, #16]             // 16-byte Folded Reload
	ldr	d8, [sp], #112                  // 8-byte Folded Reload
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
	ret
.Lfunc_end5:
	.size	main, .Lfunc_end5-main
	.cfi_endproc
                                        // -- End function
	.type	nvqb_small,@object              // @nvqb_small
	.local	nvqb_small
	.comm	nvqb_small,4,4
	.type	.L.str,@object                  // @.str
	.section	.rodata.str1.1,"aMS",@progbits,1
.L.str:
	.asciz	"rb"
	.size	.L.str, 3

	.type	.L.str.1,@object                // @.str.1
.L.str.1:
	.asciz	"v%d lane_min=%2d N=%2u M=%u K=%u  rel L2 err %.2e   y[n-1][0] %f vs %f\n"
	.size	.L.str.1, 72

	.type	.L.str.2,@object                // @.str.2
.L.str.2:
	.asciz	"WORST %.2e %s\n"
	.size	.L.str.2, 15

	.type	.L.str.3,@object                // @.str.3
.L.str.3:
	.asciz	"PASS"
	.size	.L.str.3, 5

	.type	.L.str.4,@object                // @.str.4
.L.str.4:
	.asciz	"FAIL"
	.size	.L.str.4, 5

	.type	nvqb_interleave.zero,@object    // @nvqb_interleave.zero
	.section	.rodata,"a",@progbits
	.p2align	4, 0x0
nvqb_interleave.zero:
	.zero	64
	.size	nvqb_interleave.zero, 64

	.type	.L_MergedGlobals,@object        // @_MergedGlobals
	.data
	.p2align	2, 0x0
.L_MergedGlobals:
	.word	3                               // 0x3
	.word	3                               // 0x3
	.size	.L_MergedGlobals, 8

.set nvqb_lane_min, .L_MergedGlobals
	.size	nvqb_lane_min, 4
.set nvqb_lanev, .L_MergedGlobals+4
	.size	nvqb_lanev, 4
	.ident	"Android (16134705, +pgo, +bolt, +lto, +mlgo, based on r574158c) clang version 21.0.0 (https://android.googlesource.com/toolchain/llvm-project 9f872551d3c681d06fd303b36f16ed5c274735eb)"
	.section	".note.GNU-stack","",@progbits
