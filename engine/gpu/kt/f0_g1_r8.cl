#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#define MR (M/8)
#define NGR (N/1)
__kernel __attribute__((reqd_work_group_size(WGS,1,1))) void gemm(__global const half8* restrict W, __global const half8* restrict X, __global float* restrict Y){
 const int ng=get_global_id(0)%NGR, t=get_global_id(0)/NGR; X+=ng*1*(K/8); Y+=ng*1*M;
 float f0_0=0.f;
 float f1_0=0.f;
 float f2_0=0.f;
 float f3_0=0.f;
 float f4_0=0.f;
 float f5_0=0.f;
 float f6_0=0.f;
 float f7_0=0.f;
 for(int c0=0;c0<K/8;c0+=8){
  half4 a0_0=(half4)0;
  half4 a1_0=(half4)0;
  half4 a2_0=(half4)0;
  half4 a3_0=(half4)0;
  half4 a4_0=(half4)0;
  half4 a5_0=(half4)0;
  half4 a6_0=(half4)0;
  half4 a7_0=(half4)0;
  for(int c=c0;c<c0+8;c++){
   half8 x0=X[0*(K/8)+c];
   { half8 w=W[c*M+0*MR+t];
     a0_0=mad(w.lo,x0.lo,mad(w.hi,x0.hi,a0_0));
   }
   { half8 w=W[c*M+1*MR+t];
     a1_0=mad(w.lo,x0.lo,mad(w.hi,x0.hi,a1_0));
   }
   { half8 w=W[c*M+2*MR+t];
     a2_0=mad(w.lo,x0.lo,mad(w.hi,x0.hi,a2_0));
   }
   { half8 w=W[c*M+3*MR+t];
     a3_0=mad(w.lo,x0.lo,mad(w.hi,x0.hi,a3_0));
   }
   { half8 w=W[c*M+4*MR+t];
     a4_0=mad(w.lo,x0.lo,mad(w.hi,x0.hi,a4_0));
   }
   { half8 w=W[c*M+5*MR+t];
     a5_0=mad(w.lo,x0.lo,mad(w.hi,x0.hi,a5_0));
   }
   { half8 w=W[c*M+6*MR+t];
     a6_0=mad(w.lo,x0.lo,mad(w.hi,x0.hi,a6_0));
   }
   { half8 w=W[c*M+7*MR+t];
     a7_0=mad(w.lo,x0.lo,mad(w.hi,x0.hi,a7_0));
   }
  }
  f0_0+=((float)a0_0.x+(float)a0_0.y)+((float)a0_0.z+(float)a0_0.w);
  f1_0+=((float)a1_0.x+(float)a1_0.y)+((float)a1_0.z+(float)a1_0.w);
  f2_0+=((float)a2_0.x+(float)a2_0.y)+((float)a2_0.z+(float)a2_0.w);
  f3_0+=((float)a3_0.x+(float)a3_0.y)+((float)a3_0.z+(float)a3_0.w);
  f4_0+=((float)a4_0.x+(float)a4_0.y)+((float)a4_0.z+(float)a4_0.w);
  f5_0+=((float)a5_0.x+(float)a5_0.y)+((float)a5_0.z+(float)a5_0.w);
  f6_0+=((float)a6_0.x+(float)a6_0.y)+((float)a6_0.z+(float)a6_0.w);
  f7_0+=((float)a7_0.x+(float)a7_0.y)+((float)a7_0.z+(float)a7_0.w);
 }
 Y[0*M+0*MR+t]=f0_0;
 Y[0*M+1*MR+t]=f1_0;
 Y[0*M+2*MR+t]=f2_0;
 Y[0*M+3*MR+t]=f3_0;
 Y[0*M+4*MR+t]=f4_0;
 Y[0*M+5*MR+t]=f5_0;
 Y[0*M+6*MR+t]=f6_0;
 Y[0*M+7*MR+t]=f7_0;
}
__kernel void empty(__global float* y){}
__kernel void stream(__global const uint4* restrict W, __global uint* restrict Y, int C){ const int t=get_global_id(0),T=get_global_size(0); uint4 s=(uint4)0; for(int c=0;c<C;c++) s^=W[c*T+t]; Y[t]=s.x^s.y^s.z^s.w; }
