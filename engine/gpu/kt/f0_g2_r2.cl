#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#define MR (M/2)
#define NGR (N/2)
__kernel __attribute__((reqd_work_group_size(WGS,1,1))) void gemm(__global const half8* restrict W, __global const half8* restrict X, __global float* restrict Y){
 const int ng=get_global_id(0)%NGR, t=get_global_id(0)/NGR; X+=ng*2*(K/8); Y+=ng*2*M;
 float f0_0=0.f,f0_1=0.f;
 float f1_0=0.f,f1_1=0.f;
 for(int c0=0;c0<K/8;c0+=8){
  half4 a0_0=(half4)0,a0_1=(half4)0;
  half4 a1_0=(half4)0,a1_1=(half4)0;
  for(int c=c0;c<c0+8;c++){
   half8 x0=X[0*(K/8)+c];
   half8 x1=X[1*(K/8)+c];
   { half8 w=W[c*M+0*MR+t];
     a0_0=mad(w.lo,x0.lo,mad(w.hi,x0.hi,a0_0));
     a0_1=mad(w.lo,x1.lo,mad(w.hi,x1.hi,a0_1));
   }
   { half8 w=W[c*M+1*MR+t];
     a1_0=mad(w.lo,x0.lo,mad(w.hi,x0.hi,a1_0));
     a1_1=mad(w.lo,x1.lo,mad(w.hi,x1.hi,a1_1));
   }
  }
  f0_0+=((float)a0_0.x+(float)a0_0.y)+((float)a0_0.z+(float)a0_0.w);
  f0_1+=((float)a0_1.x+(float)a0_1.y)+((float)a0_1.z+(float)a0_1.w);
  f1_0+=((float)a1_0.x+(float)a1_0.y)+((float)a1_0.z+(float)a1_0.w);
  f1_1+=((float)a1_1.x+(float)a1_1.y)+((float)a1_1.z+(float)a1_1.w);
 }
 Y[0*M+0*MR+t]=f0_0;
 Y[1*M+0*MR+t]=f0_1;
 Y[0*M+1*MR+t]=f1_0;
 Y[1*M+1*MR+t]=f1_1;
}
__kernel void empty(__global float* y){}
__kernel void stream(__global const uint4* restrict W, __global uint* restrict Y, int C){ const int t=get_global_id(0),T=get_global_size(0); uint4 s=(uint4)0; for(int c=0;c<C;c++) s^=W[c*T+t]; Y[t]=s.x^s.y^s.z^s.w; }
