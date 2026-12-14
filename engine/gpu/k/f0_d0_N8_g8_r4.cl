#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#ifndef XQ
#define XQ __constant
#endif
#define MR (M/4)
__kernel __attribute__((reqd_work_group_size(WGS,1,1))) void gemm(__global const half8* restrict W, XQ const half8* restrict X, __global float* restrict Y){
 const int ng=get_global_id(0)%1, t=get_global_id(0)/1; X+=ng*8*(K/8); Y+=ng*8*M;
 float acc0_0=0.f,acc0_1=0.f,acc0_2=0.f,acc0_3=0.f,acc0_4=0.f,acc0_5=0.f,acc0_6=0.f,acc0_7=0.f;
 float acc1_0=0.f,acc1_1=0.f,acc1_2=0.f,acc1_3=0.f,acc1_4=0.f,acc1_5=0.f,acc1_6=0.f,acc1_7=0.f;
 float acc2_0=0.f,acc2_1=0.f,acc2_2=0.f,acc2_3=0.f,acc2_4=0.f,acc2_5=0.f,acc2_6=0.f,acc2_7=0.f;
 float acc3_0=0.f,acc3_1=0.f,acc3_2=0.f,acc3_3=0.f,acc3_4=0.f,acc3_5=0.f,acc3_6=0.f,acc3_7=0.f;
 for(int c0=0;c0<K/8;c0+=16){
  half4 a0_0=(half4)0,a0_1=(half4)0,a0_2=(half4)0,a0_3=(half4)0,a0_4=(half4)0,a0_5=(half4)0,a0_6=(half4)0,a0_7=(half4)0;
  half4 a1_0=(half4)0,a1_1=(half4)0,a1_2=(half4)0,a1_3=(half4)0,a1_4=(half4)0,a1_5=(half4)0,a1_6=(half4)0,a1_7=(half4)0;
  half4 a2_0=(half4)0,a2_1=(half4)0,a2_2=(half4)0,a2_3=(half4)0,a2_4=(half4)0,a2_5=(half4)0,a2_6=(half4)0,a2_7=(half4)0;
  half4 a3_0=(half4)0,a3_1=(half4)0,a3_2=(half4)0,a3_3=(half4)0,a3_4=(half4)0,a3_5=(half4)0,a3_6=(half4)0,a3_7=(half4)0;
  for(int c=c0;c<c0+16;c++){
   half8 w0=W[c*M+0*MR+t];
   half8 w1=W[c*M+1*MR+t];
   half8 w2=W[c*M+2*MR+t];
   half8 w3=W[c*M+3*MR+t];
   { half8 x=X[0*(K/8)+c];
     a0_0=mad(w0.lo,x.lo,mad(w0.hi,x.hi,a0_0));
     a1_0=mad(w1.lo,x.lo,mad(w1.hi,x.hi,a1_0));
     a2_0=mad(w2.lo,x.lo,mad(w2.hi,x.hi,a2_0));
     a3_0=mad(w3.lo,x.lo,mad(w3.hi,x.hi,a3_0));
   }
   { half8 x=X[1*(K/8)+c];
     a0_1=mad(w0.lo,x.lo,mad(w0.hi,x.hi,a0_1));
     a1_1=mad(w1.lo,x.lo,mad(w1.hi,x.hi,a1_1));
     a2_1=mad(w2.lo,x.lo,mad(w2.hi,x.hi,a2_1));
     a3_1=mad(w3.lo,x.lo,mad(w3.hi,x.hi,a3_1));
   }
   { half8 x=X[2*(K/8)+c];
     a0_2=mad(w0.lo,x.lo,mad(w0.hi,x.hi,a0_2));
     a1_2=mad(w1.lo,x.lo,mad(w1.hi,x.hi,a1_2));
     a2_2=mad(w2.lo,x.lo,mad(w2.hi,x.hi,a2_2));
     a3_2=mad(w3.lo,x.lo,mad(w3.hi,x.hi,a3_2));
   }
   { half8 x=X[3*(K/8)+c];
     a0_3=mad(w0.lo,x.lo,mad(w0.hi,x.hi,a0_3));
     a1_3=mad(w1.lo,x.lo,mad(w1.hi,x.hi,a1_3));
     a2_3=mad(w2.lo,x.lo,mad(w2.hi,x.hi,a2_3));
     a3_3=mad(w3.lo,x.lo,mad(w3.hi,x.hi,a3_3));
   }
   { half8 x=X[4*(K/8)+c];
     a0_4=mad(w0.lo,x.lo,mad(w0.hi,x.hi,a0_4));
     a1_4=mad(w1.lo,x.lo,mad(w1.hi,x.hi,a1_4));
     a2_4=mad(w2.lo,x.lo,mad(w2.hi,x.hi,a2_4));
     a3_4=mad(w3.lo,x.lo,mad(w3.hi,x.hi,a3_4));
   }
   { half8 x=X[5*(K/8)+c];
     a0_5=mad(w0.lo,x.lo,mad(w0.hi,x.hi,a0_5));
     a1_5=mad(w1.lo,x.lo,mad(w1.hi,x.hi,a1_5));
     a2_5=mad(w2.lo,x.lo,mad(w2.hi,x.hi,a2_5));
     a3_5=mad(w3.lo,x.lo,mad(w3.hi,x.hi,a3_5));
   }
   { half8 x=X[6*(K/8)+c];
     a0_6=mad(w0.lo,x.lo,mad(w0.hi,x.hi,a0_6));
     a1_6=mad(w1.lo,x.lo,mad(w1.hi,x.hi,a1_6));
     a2_6=mad(w2.lo,x.lo,mad(w2.hi,x.hi,a2_6));
     a3_6=mad(w3.lo,x.lo,mad(w3.hi,x.hi,a3_6));
   }
   { half8 x=X[7*(K/8)+c];
     a0_7=mad(w0.lo,x.lo,mad(w0.hi,x.hi,a0_7));
     a1_7=mad(w1.lo,x.lo,mad(w1.hi,x.hi,a1_7));
     a2_7=mad(w2.lo,x.lo,mad(w2.hi,x.hi,a2_7));
     a3_7=mad(w3.lo,x.lo,mad(w3.hi,x.hi,a3_7));
   }
  }
  acc0_0+=((float)a0_0.x+(float)a0_0.y)+((float)a0_0.z+(float)a0_0.w);
  acc0_1+=((float)a0_1.x+(float)a0_1.y)+((float)a0_1.z+(float)a0_1.w);
  acc0_2+=((float)a0_2.x+(float)a0_2.y)+((float)a0_2.z+(float)a0_2.w);
  acc0_3+=((float)a0_3.x+(float)a0_3.y)+((float)a0_3.z+(float)a0_3.w);
  acc0_4+=((float)a0_4.x+(float)a0_4.y)+((float)a0_4.z+(float)a0_4.w);
  acc0_5+=((float)a0_5.x+(float)a0_5.y)+((float)a0_5.z+(float)a0_5.w);
  acc0_6+=((float)a0_6.x+(float)a0_6.y)+((float)a0_6.z+(float)a0_6.w);
  acc0_7+=((float)a0_7.x+(float)a0_7.y)+((float)a0_7.z+(float)a0_7.w);
  acc1_0+=((float)a1_0.x+(float)a1_0.y)+((float)a1_0.z+(float)a1_0.w);
  acc1_1+=((float)a1_1.x+(float)a1_1.y)+((float)a1_1.z+(float)a1_1.w);
  acc1_2+=((float)a1_2.x+(float)a1_2.y)+((float)a1_2.z+(float)a1_2.w);
  acc1_3+=((float)a1_3.x+(float)a1_3.y)+((float)a1_3.z+(float)a1_3.w);
  acc1_4+=((float)a1_4.x+(float)a1_4.y)+((float)a1_4.z+(float)a1_4.w);
  acc1_5+=((float)a1_5.x+(float)a1_5.y)+((float)a1_5.z+(float)a1_5.w);
  acc1_6+=((float)a1_6.x+(float)a1_6.y)+((float)a1_6.z+(float)a1_6.w);
  acc1_7+=((float)a1_7.x+(float)a1_7.y)+((float)a1_7.z+(float)a1_7.w);
  acc2_0+=((float)a2_0.x+(float)a2_0.y)+((float)a2_0.z+(float)a2_0.w);
  acc2_1+=((float)a2_1.x+(float)a2_1.y)+((float)a2_1.z+(float)a2_1.w);
  acc2_2+=((float)a2_2.x+(float)a2_2.y)+((float)a2_2.z+(float)a2_2.w);
  acc2_3+=((float)a2_3.x+(float)a2_3.y)+((float)a2_3.z+(float)a2_3.w);
  acc2_4+=((float)a2_4.x+(float)a2_4.y)+((float)a2_4.z+(float)a2_4.w);
  acc2_5+=((float)a2_5.x+(float)a2_5.y)+((float)a2_5.z+(float)a2_5.w);
  acc2_6+=((float)a2_6.x+(float)a2_6.y)+((float)a2_6.z+(float)a2_6.w);
  acc2_7+=((float)a2_7.x+(float)a2_7.y)+((float)a2_7.z+(float)a2_7.w);
  acc3_0+=((float)a3_0.x+(float)a3_0.y)+((float)a3_0.z+(float)a3_0.w);
  acc3_1+=((float)a3_1.x+(float)a3_1.y)+((float)a3_1.z+(float)a3_1.w);
  acc3_2+=((float)a3_2.x+(float)a3_2.y)+((float)a3_2.z+(float)a3_2.w);
  acc3_3+=((float)a3_3.x+(float)a3_3.y)+((float)a3_3.z+(float)a3_3.w);
  acc3_4+=((float)a3_4.x+(float)a3_4.y)+((float)a3_4.z+(float)a3_4.w);
  acc3_5+=((float)a3_5.x+(float)a3_5.y)+((float)a3_5.z+(float)a3_5.w);
  acc3_6+=((float)a3_6.x+(float)a3_6.y)+((float)a3_6.z+(float)a3_6.w);
  acc3_7+=((float)a3_7.x+(float)a3_7.y)+((float)a3_7.z+(float)a3_7.w);
 }
 Y[0*M+0*MR+t]=acc0_0;
 Y[1*M+0*MR+t]=acc0_1;
 Y[2*M+0*MR+t]=acc0_2;
 Y[3*M+0*MR+t]=acc0_3;
 Y[4*M+0*MR+t]=acc0_4;
 Y[5*M+0*MR+t]=acc0_5;
 Y[6*M+0*MR+t]=acc0_6;
 Y[7*M+0*MR+t]=acc0_7;
 Y[0*M+1*MR+t]=acc1_0;
 Y[1*M+1*MR+t]=acc1_1;
 Y[2*M+1*MR+t]=acc1_2;
 Y[3*M+1*MR+t]=acc1_3;
 Y[4*M+1*MR+t]=acc1_4;
 Y[5*M+1*MR+t]=acc1_5;
 Y[6*M+1*MR+t]=acc1_6;
 Y[7*M+1*MR+t]=acc1_7;
 Y[0*M+2*MR+t]=acc2_0;
 Y[1*M+2*MR+t]=acc2_1;
 Y[2*M+2*MR+t]=acc2_2;
 Y[3*M+2*MR+t]=acc2_3;
 Y[4*M+2*MR+t]=acc2_4;
 Y[5*M+2*MR+t]=acc2_5;
 Y[6*M+2*MR+t]=acc2_6;
 Y[7*M+2*MR+t]=acc2_7;
 Y[0*M+3*MR+t]=acc3_0;
 Y[1*M+3*MR+t]=acc3_1;
 Y[2*M+3*MR+t]=acc3_2;
 Y[3*M+3*MR+t]=acc3_3;
 Y[4*M+3*MR+t]=acc3_4;
 Y[5*M+3*MR+t]=acc3_5;
 Y[6*M+3*MR+t]=acc3_6;
 Y[7*M+3*MR+t]=acc3_7;
}
__kernel void empty(__global float* y){}
__kernel void stream(__global const uint4* restrict W, __global uint* restrict Y, int C){ const int t=get_global_id(0),T=get_global_size(0); uint4 s=(uint4)0; for(int c=0;c<C;c++) s^=W[c*T+t]; Y[t]=s.x^s.y^s.z^s.w; }
