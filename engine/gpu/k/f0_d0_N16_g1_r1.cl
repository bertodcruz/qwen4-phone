#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#ifndef XQ
#define XQ __constant
#endif
#define MR (M/1)
__kernel __attribute__((reqd_work_group_size(WGS,1,1))) void gemm(__global const half8* restrict W, XQ const half8* restrict X, __global float* restrict Y){
 const int ng=get_global_id(0)%16, t=get_global_id(0)/16; X+=ng*1*(K/8); Y+=ng*1*M;
 float acc0_0=0.f;
 for(int c0=0;c0<K/8;c0+=16){
  half4 a0_0=(half4)0;
  for(int c=c0;c<c0+16;c++){
   half8 w0=W[c*M+0*MR+t];
   { half8 x=X[0*(K/8)+c];
     a0_0=mad(w0.lo,x.lo,mad(w0.hi,x.hi,a0_0));
   }
  }
  acc0_0+=((float)a0_0.x+(float)a0_0.y)+((float)a0_0.z+(float)a0_0.w);
 }
 Y[0*M+0*MR+t]=acc0_0;
}
__kernel void empty(__global float* y){}
__kernel void stream(__global const uint4* restrict W, __global uint* restrict Y, int C){ const int t=get_global_id(0),T=get_global_size(0); uint4 s=(uint4)0; for(int c=0;c<C;c++) s^=W[c*T+t]; Y[t]=s.x^s.y^s.z^s.w; }
