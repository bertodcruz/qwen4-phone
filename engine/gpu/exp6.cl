// Batched GEMV (weights x N vectors) for Adreno 6xx. One work-item owns one output row and walks all of K.
// Weights are stored K-major ("interleaved"): chunk c of row r lives at W[c*M + r], so a wave's loads are contiguous
// and the activation chunk is the same address for the whole wave (broadcast).
// Defines: N (vectors), K (row length), M (rows), FMT: 0=f16 1=i8 2=q4 3=q2, DOT: 1 use qcom_dot8_acc, 0 fp16 ALU.
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#if DOT
#pragma OPENCL EXTENSION cl_qcom_dot_product8 : enable
#endif

__kernel void empty(__global float* y){ }

#if FMT==0
// W: half8 chunks [K/8][M]; X: half8 [N][K/8]; Y: float [N][M]
__kernel void gemm(__global const half8* restrict W, __global const half8* restrict X, __global float* restrict Y){
  const int r = get_global_id(0);
  float acc[N];
  for(int n=0;n<N;n++) acc[n]=0.f;
  for(int c0=0;c0<K/8;c0+=32){             // fold fp16 partials into fp32 every 256 elements
    half8 a[N];
    for(int n=0;n<N;n++) a[n]=(half8)0;
    #pragma unroll 4
    for(int c=c0;c<c0+32;c++){
      half8 w = W[(size_t)c*M + r];
      for(int n=0;n<N;n++) a[n] = mad(w, X[n*(K/8)+c], a[n]);
    }
    for(int n=0;n<N;n++){ half4 s=a[n].lo+a[n].hi; half2 t=s.lo+s.hi; acc[n]+=(float)t.x+(float)t.y; }
  }
  for(int n=0;n<N;n++) Y[n*M+r]=acc[n];
}
#endif

#if FMT==1
// int8 weights, per-row float scale. W: uint4 (16 x s8) [K/16][M]; X: uint4 (16 x u8, x+128) [N][K/16]
// y = sw[r]*xs[n]*(sum w*(x+128) - 128*sum w)   (sum w precomputed per row -> wsum)
__kernel void gemm(__global const uint4* restrict W, __global const uint4* restrict X, __global const float2* restrict SW,
                   __global float* restrict Y, __global const float* restrict XS){
  const int r = get_global_id(0);
  int acc[N];
  for(int n=0;n<N;n++) acc[n]=0;
  #pragma unroll 4
  for(int c=0;c<K/16;c++){
    uint4 w = W[(size_t)c*M + r];
#if DOT
    for(int n=0;n<N;n++){ uint4 x=X[n*(K/16)+c];
      acc[n]=qcom_dot8_acc(w.x,x.x,acc[n]); acc[n]=qcom_dot8_acc(w.y,x.y,acc[n]);
      acc[n]=qcom_dot8_acc(w.z,x.z,acc[n]); acc[n]=qcom_dot8_acc(w.w,x.w,acc[n]); }
#else
    char16 wc = as_char16(w);
    for(int n=0;n<N;n++){ uchar16 xc=as_uchar16(X[n*(K/16)+c]);
      short16 p = convert_short16(wc)*convert_short16(xc);   // |p| < 2^15
      int8 q = convert_int8(p.lo)+convert_int8(p.hi); int4 s=q.lo+q.hi; acc[n]+=s.x+s.y+s.z+s.w; }
#endif
  }
  float2 sw = SW[r];
  for(int n=0;n<N;n++) Y[n*M+r] = sw.x*XS[n]*(float)(acc[n] - 128*(int)sw.y);
}
#endif

#if FMT==2 || FMT==3
// Low-bit, blocks of 64 weights per row: FMT 2 = 32 B of nibbles (2 x uint4), FMT 3 = 16 B of crumbs (1 x uint4).
// Per row per block: half2 (d, m) -> value = d*q + m. W: [K/64][M] blocks, DM: half2 [K/64][M].
// X: s8 activations, 64 per block = 4 x uint4, stored in the order the unpack produces; XD: float2 (xd, xsum) [N][K/64].
// y = sum_b d_b*xd_b*(q.xq)_b + m_b*xsum_b
#if FMT==2
#define WPB 2
#else
#define WPB 1
#endif
__kernel void gemm(__global const uint4* restrict W, __global const uint4* restrict X, __global const half2* restrict DM,
                   __global float* restrict Y, __global const float2* restrict XD){
  const int r = get_global_id(0);
  float acc[N];
  for(int n=0;n<N;n++) acc[n]=0.f;
  #pragma unroll 2
  for(int b=0;b<K/64;b++){
    uint4 v0 = W[((size_t)b*M + r)*WPB];
#if FMT==2
    uint4 v1 = W[((size_t)b*M + r)*WPB + 1];
#endif
    float2 dm = convert_float2(DM[(size_t)b*M + r]);
#if DOT
    // unsigned weight bytes, signed activations: qcom_dot8_acc(signed, unsigned, acc)
#if FMT==2
    const uint4 m4 = (uint4)0x0F0F0F0Fu;
    uint4 q0 = v0 & m4, q1 = (v0>>4) & m4, q2 = v1 & m4, q3 = (v1>>4) & m4;
#else
    const uint4 m2 = (uint4)0x03030303u;
    uint4 q0 = v0 & m2, q1 = (v0>>2) & m2, q2 = (v0>>4) & m2, q3 = (v0>>6) & m2;
#endif
    for(int n=0;n<N;n++){
      __global const uint4* x = X + (n*(K/64)+b)*4;
      uint4 x0=(uint4)(b),x1=x0+1u,x2=x0+2u,x3=x0+3u;
      int t0=0,t1=0,t2=0,t3=0;
      t0=qcom_dot8_acc(x0.x,q0.x,t0); t1=qcom_dot8_acc(x0.y,q0.y,t1); t2=qcom_dot8_acc(x0.z,q0.z,t2); t3=qcom_dot8_acc(x0.w,q0.w,t3);
      t0=qcom_dot8_acc(x1.x,q1.x,t0); t1=qcom_dot8_acc(x1.y,q1.y,t1); t2=qcom_dot8_acc(x1.z,q1.z,t2); t3=qcom_dot8_acc(x1.w,q1.w,t3);
      t0=qcom_dot8_acc(x2.x,q2.x,t0); t1=qcom_dot8_acc(x2.y,q2.y,t1); t2=qcom_dot8_acc(x2.z,q2.z,t2); t3=qcom_dot8_acc(x2.w,q2.w,t3);
      t0=qcom_dot8_acc(x3.x,q3.x,t0); t1=qcom_dot8_acc(x3.y,q3.y,t1); t2=qcom_dot8_acc(x3.z,q3.z,t2); t3=qcom_dot8_acc(x3.w,q3.w,t3);
      int t=(t0+t1)+(t2+t3);
      float2 xd = XD[n*(K/64)+b];
      acc[n] = fma(dm.x*xd.x, (float)t, fma(dm.y, xd.y, acc[n]));
    }
#else
    // fp16 path: activations are half here (X reinterpreted as half8: 64 halves = 8 x half8 per block)
    // dequant with the 0x6400 trick: half(1024+q) - 1024
    const uint4 mk = (uint4)0x000F000Fu, mg=(uint4)0x64006400u;
    half8 wq[8];
#if FMT==2
    wq[0]=as_half8(( v0     &mk)|mg); wq[1]=as_half8(((v0>>4) &mk)|mg); wq[2]=as_half8(((v0>>8) &mk)|mg); wq[3]=as_half8(((v0>>12)&mk)|mg);
    wq[4]=as_half8(( v1     &mk)|mg); wq[5]=as_half8(((v1>>4) &mk)|mg); wq[6]=as_half8(((v1>>8) &mk)|mg); wq[7]=as_half8(((v1>>12)&mk)|mg);
#else
    const uint4 m3 = (uint4)0x00030003u;
    for(int j=0;j<8;j++) wq[j]=as_half8(((v0>>(2*j))&m3)|mg);
#endif
    for(int j=0;j<8;j++) wq[j]-= (half8)1024;
    __global const half8* xh = (__global const half8*)X;
    for(int n=0;n<N;n++){
      half8 a=(half8)0;
      for(int j=0;j<8;j++) a = mad(wq[j], xh[(n*(K/64)+b)*8+j], a);
      half4 s=a.lo+a.hi; half2 t=s.lo+s.hi;
      float2 xd = XD[n*(K/64)+b];
      acc[n] = fma(dm.x, (float)t.x+(float)t.y, fma(dm.y, xd.y, acc[n]));
    }
#endif
  }
  for(int n=0;n<N;n++) Y[n*M+r]=acc[n];
}
#endif
