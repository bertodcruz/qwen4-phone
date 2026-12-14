// Batched GEMV (weights x N vectors) for Adreno 6xx, for speculative verification.
// One work-item owns R output rows (t, t+M/R, ...) and walks all of K. Weights are stored K-major
// (chunk c of row r at W[c*M + r]) so every wave load is contiguous; activations are wave-uniform.
// Defines: N vectors, R rows per work-item, K, M, FMT 0=f16 1=i8 2=q4 3=q2, DOT 1=qcom_dot8_acc 0=fp16 ALU, XQ address space of X.
// NOTE: never use fma() here: fp32 fma is emulated on Adreno 620 (10x slower); mad() is native.
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#if DOT
#pragma OPENCL EXTENSION cl_qcom_dot_product8 : enable
#endif
#ifndef XQ
#define XQ __constant
#endif
#ifndef R
#define R 1
#endif
#define MR (M/R)

__kernel void empty(__global float* y){ }

#if FMT==0
// W: half8 chunks [K/8][M]; X: half8 [N][K/8]; Y: float [N][M]. fp16 partials (half4) folded to fp32 every 128 elements.
__kernel void gemm(__global const half8* restrict W, XQ const half8* restrict X, __global float* restrict Y){
  const int t = get_global_id(0);
  float acc[R][N];
  _Pragma("unroll") for(int j=0;j<R;j++) _Pragma("unroll") for(int n=0;n<N;n++) acc[j][n]=0.f;
  for(int c0=0;c0<K/8;c0+=16){
    half4 a[R][N];
    _Pragma("unroll") for(int j=0;j<R;j++) _Pragma("unroll") for(int n=0;n<N;n++) a[j][n]=(half4)0;
    _Pragma("unroll") for(int c=c0;c<c0+16;c++){
      half8 w[R];
      _Pragma("unroll") for(int j=0;j<R;j++) w[j] = W[c*M + j*MR + t];
      _Pragma("unroll") for(int n=0;n<N;n++){ half8 x = X[n*(K/8)+c];
        _Pragma("unroll") for(int j=0;j<R;j++) a[j][n] = mad(w[j].lo, x.lo, mad(w[j].hi, x.hi, a[j][n])); }
    }
    _Pragma("unroll") for(int j=0;j<R;j++) _Pragma("unroll") for(int n=0;n<N;n++){ half4 s=a[j][n]; acc[j][n]+=((float)s.x+(float)s.y)+((float)s.z+(float)s.w); }
  }
  _Pragma("unroll") for(int j=0;j<R;j++) _Pragma("unroll") for(int n=0;n<N;n++) Y[n*M+j*MR+t]=acc[j][n];
}
#endif

#if FMT==1
// int8 weights, per-row scale. W: uint4 (16 x s8) [K/16][M]; X: uint4 (16 x (x+128) as u8) [N][K/16]
// y = sw*xs*(sum w*(x+128) - 128*rowsum(w))   SW: float2 (scale, rowsum)
__kernel void gemm(__global const uint4* restrict W, XQ const uint4* restrict X, __global const float2* restrict SW,
                   __global float* restrict Y, XQ const float* restrict XS){
  const int t = get_global_id(0);
  int acc[R][N];
  _Pragma("unroll") for(int j=0;j<R;j++) _Pragma("unroll") for(int n=0;n<N;n++) acc[j][n]=0;
  for(int c=0;c<K/16;c++){
    uint4 w[R];
    _Pragma("unroll") for(int j=0;j<R;j++) w[j] = W[c*M + j*MR + t];
    _Pragma("unroll") for(int n=0;n<N;n++){ uint4 x=X[n*(K/16)+c];
      _Pragma("unroll") for(int j=0;j<R;j++){
#if DOT
        acc[j][n]=qcom_dot8_acc(w[j].x,x.x,acc[j][n]); acc[j][n]=qcom_dot8_acc(w[j].y,x.y,acc[j][n]);
        acc[j][n]=qcom_dot8_acc(w[j].z,x.z,acc[j][n]); acc[j][n]=qcom_dot8_acc(w[j].w,x.w,acc[j][n]);
#else
        short16 p = convert_short16(as_char16(w[j]))*convert_short16(as_uchar16(x));
        int8 q8 = convert_int8(p.lo)+convert_int8(p.hi); int4 s=q8.lo+q8.hi; acc[j][n]+=(s.x+s.y)+(s.z+s.w);
#endif
      } }
  }
  _Pragma("unroll") for(int j=0;j<R;j++){ float2 sw = SW[j*MR+t];
    _Pragma("unroll") for(int n=0;n<N;n++) Y[n*M+j*MR+t] = sw.x*XS[n]*(float)(acc[j][n] - 128*(int)sw.y); }
}
#endif

#if FMT==2 || FMT==3
// Low-bit, blocks of 64 weights: FMT 2 = 32 B nibbles (2 x uint4), FMT 3 = 16 B 2-bit (1 x uint4) per row per block,
// plus half2 (d, m) per row per block -> w = d*q + m. W: [K/64][M][WPB] uint4, DM: [K/64][M] half2.
// DOT=1: X = s8, 64 per block as 4 x uint4 in unpack order; XD = float2 (x scale, x sum) [N][K/64].
//   y = sum_b d_b*xd_b*(q.xq)_b + m_b*xsum_b
// DOT=0: X = half, 64 per block as 8 x half8; dequant in-kernel with the 0x6400 trick, fp16 mads.
#if FMT==2
#define WPB 2
#else
#define WPB 1
#endif
__kernel void gemm(__global const uint4* restrict W, XQ const uint4* restrict X, __global const half2* restrict DM,
                   __global float* restrict Y, XQ const float2* restrict XD){
  const int t = get_global_id(0);
  float acc[R][N];
  _Pragma("unroll") for(int j=0;j<R;j++) _Pragma("unroll") for(int n=0;n<N;n++) acc[j][n]=0.f;
  for(int b=0;b<K/64;b++){
    float2 dm[R];
    _Pragma("unroll") for(int j=0;j<R;j++) dm[j] = convert_float2(DM[b*M + j*MR + t]);
#if DOT
    uint4 q[R][4];
    _Pragma("unroll") for(int j=0;j<R;j++){
      uint4 v0 = W[(b*M + j*MR + t)*WPB];
#if FMT==2
      uint4 v1 = W[(b*M + j*MR + t)*WPB + 1]; const uint4 m4 = (uint4)0x0F0F0F0Fu;
      q[j][0] = v0 & m4; q[j][1] = (v0>>4) & m4; q[j][2] = v1 & m4; q[j][3] = (v1>>4) & m4;
#else
      const uint4 m2 = (uint4)0x03030303u;
      q[j][0] = v0 & m2; q[j][1] = (v0>>2) & m2; q[j][2] = (v0>>4) & m2; q[j][3] = (v0>>6) & m2;
#endif
    }
    _Pragma("unroll") for(int n=0;n<N;n++){
      XQ const uint4* x = X + (n*(K/64)+b)*4;
      uint4 x0=x[0],x1=x[1],x2=x[2],x3=x[3];
      float2 xd = XD[n*(K/64)+b];
      _Pragma("unroll") for(int j=0;j<R;j++){
        int t0=0,t1=0;   // two chains; qcom_dot8_acc(signed s8x4, unsigned u8x4, int acc)
        t0=qcom_dot8_acc(x0.x,q[j][0].x,t0); t1=qcom_dot8_acc(x0.y,q[j][0].y,t1); t0=qcom_dot8_acc(x0.z,q[j][0].z,t0); t1=qcom_dot8_acc(x0.w,q[j][0].w,t1);
        t0=qcom_dot8_acc(x1.x,q[j][1].x,t0); t1=qcom_dot8_acc(x1.y,q[j][1].y,t1); t0=qcom_dot8_acc(x1.z,q[j][1].z,t0); t1=qcom_dot8_acc(x1.w,q[j][1].w,t1);
        t0=qcom_dot8_acc(x2.x,q[j][2].x,t0); t1=qcom_dot8_acc(x2.y,q[j][2].y,t1); t0=qcom_dot8_acc(x2.z,q[j][2].z,t0); t1=qcom_dot8_acc(x2.w,q[j][2].w,t1);
        t0=qcom_dot8_acc(x3.x,q[j][3].x,t0); t1=qcom_dot8_acc(x3.y,q[j][3].y,t1); t0=qcom_dot8_acc(x3.z,q[j][3].z,t0); t1=qcom_dot8_acc(x3.w,q[j][3].w,t1);
        acc[j][n] = mad(dm[j].x*xd.x, (float)(t0+t1), mad(dm[j].y, xd.y, acc[j][n]));
      }
    }
#else
    const uint4 mg=(uint4)0x64006400u;
    half8 wq[R][8];
    _Pragma("unroll") for(int j=0;j<R;j++){
      uint4 v0 = W[(b*M + j*MR + t)*WPB];
#if FMT==2
      uint4 v1 = W[(b*M + j*MR + t)*WPB + 1]; const uint4 mk=(uint4)0x000F000Fu;
      _Pragma("unroll") for(int i=0;i<4;i++){ wq[j][i]=as_half8(((v0>>(4*i))&mk)|mg); wq[j][4+i]=as_half8(((v1>>(4*i))&mk)|mg); }
#else
      const uint4 mk=(uint4)0x00030003u;
      _Pragma("unroll") for(int i=0;i<8;i++) wq[j][i]=as_half8(((v0>>(2*i))&mk)|mg);
#endif
      _Pragma("unroll") for(int i=0;i<8;i++) wq[j][i] -= (half8)1024;
    }
    XQ const half8* xh = (XQ const half8*)X;
    _Pragma("unroll") for(int n=0;n<N;n++){
      half4 a[R];
      _Pragma("unroll") for(int j=0;j<R;j++) a[j]=(half4)0;
      _Pragma("unroll") for(int i=0;i<8;i++){ half8 x = xh[(n*(K/64)+b)*8+i];
        _Pragma("unroll") for(int j=0;j<R;j++) a[j] = mad(wq[j][i].lo, x.lo, mad(wq[j][i].hi, x.hi, a[j])); }
      float2 xd = XD[n*(K/64)+b];
      _Pragma("unroll") for(int j=0;j<R;j++) acc[j][n] = mad(dm[j].x, ((float)a[j].x+(float)a[j].y)+((float)a[j].z+(float)a[j].w), mad(dm[j].y, xd.y, acc[j][n]));
    }
#endif
  }
  _Pragma("unroll") for(int j=0;j<R;j++) _Pragma("unroll") for(int n=0;n<N;n++) Y[n*M+j*MR+t]=acc[j][n];
}
#endif

// raw read bandwidth: thread t reads W[c*T + t] for c < C (same pattern as the GEMMs), uint4 per load
__kernel void stream(__global const uint4* restrict W, __global uint* restrict Y, int C){
  const int t = get_global_id(0), T = get_global_size(0);
  uint4 s = (uint4)0;
  for(int c=0;c<C;c++) s ^= W[c*T + t];
  Y[t] = s.x^s.y^s.z^s.w;
}
