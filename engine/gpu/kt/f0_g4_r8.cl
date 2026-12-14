#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#define MR (M/8)
#define NGR (N/4)
__kernel __attribute__((reqd_work_group_size(WGS,1,1))) void gemm(__global const half8* restrict W, __global const half8* restrict X, __global float* restrict Y){
 const int ng=get_global_id(0)%NGR, t=get_global_id(0)/NGR; X+=ng*4*(K/8); Y+=ng*4*M;
 float f0_0=0.f,f0_1=0.f,f0_2=0.f,f0_3=0.f;
 float f1_0=0.f,f1_1=0.f,f1_2=0.f,f1_3=0.f;
 float f2_0=0.f,f2_1=0.f,f2_2=0.f,f2_3=0.f;
 float f3_0=0.f,f3_1=0.f,f3_2=0.f,f3_3=0.f;
 float f4_0=0.f,f4_1=0.f,f4_2=0.f,f4_3=0.f;
 float f5_0=0.f,f5_1=0.f,f5_2=0.f,f5_3=0.f;
 float f6_0=0.f,f6_1=0.f,f6_2=0.f,f6_3=0.f;
 float f7_0=0.f,f7_1=0.f,f7_2=0.f,f7_3=0.f;
 for(int c0=0;c0<K/8;c0+=8){
  half4 a0_0=(half4)0,a0_1=(half4)0,a0_2=(half4)0,a0_3=(half4)0;
  half4 a1_0=(half4)0,a1_1=(half4)0,a1_2=(half4)0,a1_3=(half4)0;
  half4 a2_0=(half4)0,a2_1=(half4)0,a2_2=(half4)0,a2_3=(half4)0;
  half4 a3_0=(half4)0,a3_1=(half4)0,a3_2=(half4)0,a3_3=(half4)0;
  half4 a4_0=(half4)0,a4_1=(half4)0,a4_2=(half4)0,a4_3=(half4)0;
  half4 a5_0=(half4)0,a5_1=(half4)0,a5_2=(half4)0,a5_3=(half4)0;
  half4 a6_0=(half4)0,a6_1=(half4)0,a6_2=(half4)0,a6_3=(half4)0;
  half4 a7_0=(half4)0,a7_1=(half4)0,a7_2=(half4)0,a7_3=(half4)0;
  for(int c=c0;c<c0+8;c++){
   half8 x0=X[0*(K/8)+c];
   half8 x1=X[1*(K/8)+c];
   half8 x2=X[2*(K/8)+c];
   half8 x3=X[3*(K/8)+c];
   { half8 w=W[c*M+0*MR+t];
     a0_0=mad(w.lo,x0.lo,mad(w.hi,x0.hi,a0_0));
     a0_1=mad(w.lo,x1.lo,mad(w.hi,x1.hi,a0_1));
     a0_2=mad(w.lo,x2.lo,mad(w.hi,x2.hi,a0_2));
     a0_3=mad(w.lo,x3.lo,mad(w.hi,x3.hi,a0_3));
   }
   { half8 w=W[c*M+1*MR+t];
     a1_0=mad(w.lo,x0.lo,mad(w.hi,x0.hi,a1_0));
     a1_1=mad(w.lo,x1.lo,mad(w.hi,x1.hi,a1_1));
     a1_2=mad(w.lo,x2.lo,mad(w.hi,x2.hi,a1_2));
     a1_3=mad(w.lo,x3.lo,mad(w.hi,x3.hi,a1_3));
   }
   { half8 w=W[c*M+2*MR+t];
     a2_0=mad(w.lo,x0.lo,mad(w.hi,x0.hi,a2_0));
     a2_1=mad(w.lo,x1.lo,mad(w.hi,x1.hi,a2_1));
     a2_2=mad(w.lo,x2.lo,mad(w.hi,x2.hi,a2_2));
     a2_3=mad(w.lo,x3.lo,mad(w.hi,x3.hi,a2_3));
   }
   { half8 w=W[c*M+3*MR+t];
     a3_0=mad(w.lo,x0.lo,mad(w.hi,x0.hi,a3_0));
     a3_1=mad(w.lo,x1.lo,mad(w.hi,x1.hi,a3_1));
     a3_2=mad(w.lo,x2.lo,mad(w.hi,x2.hi,a3_2));
     a3_3=mad(w.lo,x3.lo,mad(w.hi,x3.hi,a3_3));
   }
   { half8 w=W[c*M+4*MR+t];
     a4_0=mad(w.lo,x0.lo,mad(w.hi,x0.hi,a4_0));
     a4_1=mad(w.lo,x1.lo,mad(w.hi,x1.hi,a4_1));
     a4_2=mad(w.lo,x2.lo,mad(w.hi,x2.hi,a4_2));
     a4_3=mad(w.lo,x3.lo,mad(w.hi,x3.hi,a4_3));
   }
   { half8 w=W[c*M+5*MR+t];
     a5_0=mad(w.lo,x0.lo,mad(w.hi,x0.hi,a5_0));
     a5_1=mad(w.lo,x1.lo,mad(w.hi,x1.hi,a5_1));
     a5_2=mad(w.lo,x2.lo,mad(w.hi,x2.hi,a5_2));
     a5_3=mad(w.lo,x3.lo,mad(w.hi,x3.hi,a5_3));
   }
   { half8 w=W[c*M+6*MR+t];
     a6_0=mad(w.lo,x0.lo,mad(w.hi,x0.hi,a6_0));
     a6_1=mad(w.lo,x1.lo,mad(w.hi,x1.hi,a6_1));
     a6_2=mad(w.lo,x2.lo,mad(w.hi,x2.hi,a6_2));
     a6_3=mad(w.lo,x3.lo,mad(w.hi,x3.hi,a6_3));
   }
   { half8 w=W[c*M+7*MR+t];
     a7_0=mad(w.lo,x0.lo,mad(w.hi,x0.hi,a7_0));
     a7_1=mad(w.lo,x1.lo,mad(w.hi,x1.hi,a7_1));
     a7_2=mad(w.lo,x2.lo,mad(w.hi,x2.hi,a7_2));
     a7_3=mad(w.lo,x3.lo,mad(w.hi,x3.hi,a7_3));
   }
  }
  f0_0+=((float)a0_0.x+(float)a0_0.y)+((float)a0_0.z+(float)a0_0.w);
  f0_1+=((float)a0_1.x+(float)a0_1.y)+((float)a0_1.z+(float)a0_1.w);
  f0_2+=((float)a0_2.x+(float)a0_2.y)+((float)a0_2.z+(float)a0_2.w);
  f0_3+=((float)a0_3.x+(float)a0_3.y)+((float)a0_3.z+(float)a0_3.w);
  f1_0+=((float)a1_0.x+(float)a1_0.y)+((float)a1_0.z+(float)a1_0.w);
  f1_1+=((float)a1_1.x+(float)a1_1.y)+((float)a1_1.z+(float)a1_1.w);
  f1_2+=((float)a1_2.x+(float)a1_2.y)+((float)a1_2.z+(float)a1_2.w);
  f1_3+=((float)a1_3.x+(float)a1_3.y)+((float)a1_3.z+(float)a1_3.w);
  f2_0+=((float)a2_0.x+(float)a2_0.y)+((float)a2_0.z+(float)a2_0.w);
  f2_1+=((float)a2_1.x+(float)a2_1.y)+((float)a2_1.z+(float)a2_1.w);
  f2_2+=((float)a2_2.x+(float)a2_2.y)+((float)a2_2.z+(float)a2_2.w);
  f2_3+=((float)a2_3.x+(float)a2_3.y)+((float)a2_3.z+(float)a2_3.w);
  f3_0+=((float)a3_0.x+(float)a3_0.y)+((float)a3_0.z+(float)a3_0.w);
  f3_1+=((float)a3_1.x+(float)a3_1.y)+((float)a3_1.z+(float)a3_1.w);
  f3_2+=((float)a3_2.x+(float)a3_2.y)+((float)a3_2.z+(float)a3_2.w);
  f3_3+=((float)a3_3.x+(float)a3_3.y)+((float)a3_3.z+(float)a3_3.w);
  f4_0+=((float)a4_0.x+(float)a4_0.y)+((float)a4_0.z+(float)a4_0.w);
  f4_1+=((float)a4_1.x+(float)a4_1.y)+((float)a4_1.z+(float)a4_1.w);
  f4_2+=((float)a4_2.x+(float)a4_2.y)+((float)a4_2.z+(float)a4_2.w);
  f4_3+=((float)a4_3.x+(float)a4_3.y)+((float)a4_3.z+(float)a4_3.w);
  f5_0+=((float)a5_0.x+(float)a5_0.y)+((float)a5_0.z+(float)a5_0.w);
  f5_1+=((float)a5_1.x+(float)a5_1.y)+((float)a5_1.z+(float)a5_1.w);
  f5_2+=((float)a5_2.x+(float)a5_2.y)+((float)a5_2.z+(float)a5_2.w);
  f5_3+=((float)a5_3.x+(float)a5_3.y)+((float)a5_3.z+(float)a5_3.w);
  f6_0+=((float)a6_0.x+(float)a6_0.y)+((float)a6_0.z+(float)a6_0.w);
  f6_1+=((float)a6_1.x+(float)a6_1.y)+((float)a6_1.z+(float)a6_1.w);
  f6_2+=((float)a6_2.x+(float)a6_2.y)+((float)a6_2.z+(float)a6_2.w);
  f6_3+=((float)a6_3.x+(float)a6_3.y)+((float)a6_3.z+(float)a6_3.w);
  f7_0+=((float)a7_0.x+(float)a7_0.y)+((float)a7_0.z+(float)a7_0.w);
  f7_1+=((float)a7_1.x+(float)a7_1.y)+((float)a7_1.z+(float)a7_1.w);
  f7_2+=((float)a7_2.x+(float)a7_2.y)+((float)a7_2.z+(float)a7_2.w);
  f7_3+=((float)a7_3.x+(float)a7_3.y)+((float)a7_3.z+(float)a7_3.w);
 }
 Y[0*M+0*MR+t]=f0_0;
 Y[1*M+0*MR+t]=f0_1;
 Y[2*M+0*MR+t]=f0_2;
 Y[3*M+0*MR+t]=f0_3;
 Y[0*M+1*MR+t]=f1_0;
 Y[1*M+1*MR+t]=f1_1;
 Y[2*M+1*MR+t]=f1_2;
 Y[3*M+1*MR+t]=f1_3;
 Y[0*M+2*MR+t]=f2_0;
 Y[1*M+2*MR+t]=f2_1;
 Y[2*M+2*MR+t]=f2_2;
 Y[3*M+2*MR+t]=f2_3;
 Y[0*M+3*MR+t]=f3_0;
 Y[1*M+3*MR+t]=f3_1;
 Y[2*M+3*MR+t]=f3_2;
 Y[3*M+3*MR+t]=f3_3;
 Y[0*M+4*MR+t]=f4_0;
 Y[1*M+4*MR+t]=f4_1;
 Y[2*M+4*MR+t]=f4_2;
 Y[3*M+4*MR+t]=f4_3;
 Y[0*M+5*MR+t]=f5_0;
 Y[1*M+5*MR+t]=f5_1;
 Y[2*M+5*MR+t]=f5_2;
 Y[3*M+5*MR+t]=f5_3;
 Y[0*M+6*MR+t]=f6_0;
 Y[1*M+6*MR+t]=f6_1;
 Y[2*M+6*MR+t]=f6_2;
 Y[3*M+6*MR+t]=f6_3;
 Y[0*M+7*MR+t]=f7_0;
 Y[1*M+7*MR+t]=f7_1;
 Y[2*M+7*MR+t]=f7_2;
 Y[3*M+7*MR+t]=f7_3;
}
__kernel void empty(__global float* y){}
__kernel void stream(__global const uint4* restrict W, __global uint* restrict Y, int C){ const int t=get_global_id(0),T=get_global_size(0); uint4 s=(uint4)0; for(int c=0;c<C;c++) s^=W[c*T+t]; Y[t]=s.x^s.y^s.z^s.w; }
