#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#ifndef XQ
#define XQ __constant
#endif
#define MR (M/2)
__kernel __attribute__((reqd_work_group_size(WGS,1,1))) void gemm(__global const half8* restrict W, XQ const half8* restrict X, __global float* restrict Y){
 const int ng=get_global_id(0)%1, t=get_global_id(0)/1; X+=ng*16*(K/8); Y+=ng*16*M;
 float acc0_0=0.f,acc0_1=0.f,acc0_2=0.f,acc0_3=0.f,acc0_4=0.f,acc0_5=0.f,acc0_6=0.f,acc0_7=0.f,acc0_8=0.f,acc0_9=0.f,acc0_10=0.f,acc0_11=0.f,acc0_12=0.f,acc0_13=0.f,acc0_14=0.f,acc0_15=0.f;
 float acc1_0=0.f,acc1_1=0.f,acc1_2=0.f,acc1_3=0.f,acc1_4=0.f,acc1_5=0.f,acc1_6=0.f,acc1_7=0.f,acc1_8=0.f,acc1_9=0.f,acc1_10=0.f,acc1_11=0.f,acc1_12=0.f,acc1_13=0.f,acc1_14=0.f,acc1_15=0.f;
 for(int c0=0;c0<K/8;c0+=16){
  half4 a0_0=(half4)0,a0_1=(half4)0,a0_2=(half4)0,a0_3=(half4)0,a0_4=(half4)0,a0_5=(half4)0,a0_6=(half4)0,a0_7=(half4)0,a0_8=(half4)0,a0_9=(half4)0,a0_10=(half4)0,a0_11=(half4)0,a0_12=(half4)0,a0_13=(half4)0,a0_14=(half4)0,a0_15=(half4)0;
  half4 a1_0=(half4)0,a1_1=(half4)0,a1_2=(half4)0,a1_3=(half4)0,a1_4=(half4)0,a1_5=(half4)0,a1_6=(half4)0,a1_7=(half4)0,a1_8=(half4)0,a1_9=(half4)0,a1_10=(half4)0,a1_11=(half4)0,a1_12=(half4)0,a1_13=(half4)0,a1_14=(half4)0,a1_15=(half4)0;
  for(int c=c0;c<c0+16;c++){
   half8 w0=W[c*M+0*MR+t];
   half8 w1=W[c*M+1*MR+t];
   { half8 x=X[0*(K/8)+c];
     a0_0=mad(w0.lo,x.lo,mad(w0.hi,x.hi,a0_0));
     a1_0=mad(w1.lo,x.lo,mad(w1.hi,x.hi,a1_0));
   }
   { half8 x=X[1*(K/8)+c];
     a0_1=mad(w0.lo,x.lo,mad(w0.hi,x.hi,a0_1));
     a1_1=mad(w1.lo,x.lo,mad(w1.hi,x.hi,a1_1));
   }
   { half8 x=X[2*(K/8)+c];
     a0_2=mad(w0.lo,x.lo,mad(w0.hi,x.hi,a0_2));
     a1_2=mad(w1.lo,x.lo,mad(w1.hi,x.hi,a1_2));
   }
   { half8 x=X[3*(K/8)+c];
     a0_3=mad(w0.lo,x.lo,mad(w0.hi,x.hi,a0_3));
     a1_3=mad(w1.lo,x.lo,mad(w1.hi,x.hi,a1_3));
   }
   { half8 x=X[4*(K/8)+c];
     a0_4=mad(w0.lo,x.lo,mad(w0.hi,x.hi,a0_4));
     a1_4=mad(w1.lo,x.lo,mad(w1.hi,x.hi,a1_4));
   }
   { half8 x=X[5*(K/8)+c];
     a0_5=mad(w0.lo,x.lo,mad(w0.hi,x.hi,a0_5));
     a1_5=mad(w1.lo,x.lo,mad(w1.hi,x.hi,a1_5));
   }
   { half8 x=X[6*(K/8)+c];
     a0_6=mad(w0.lo,x.lo,mad(w0.hi,x.hi,a0_6));
     a1_6=mad(w1.lo,x.lo,mad(w1.hi,x.hi,a1_6));
   }
   { half8 x=X[7*(K/8)+c];
     a0_7=mad(w0.lo,x.lo,mad(w0.hi,x.hi,a0_7));
     a1_7=mad(w1.lo,x.lo,mad(w1.hi,x.hi,a1_7));
   }
   { half8 x=X[8*(K/8)+c];
     a0_8=mad(w0.lo,x.lo,mad(w0.hi,x.hi,a0_8));
     a1_8=mad(w1.lo,x.lo,mad(w1.hi,x.hi,a1_8));
   }
   { half8 x=X[9*(K/8)+c];
     a0_9=mad(w0.lo,x.lo,mad(w0.hi,x.hi,a0_9));
     a1_9=mad(w1.lo,x.lo,mad(w1.hi,x.hi,a1_9));
   }
   { half8 x=X[10*(K/8)+c];
     a0_10=mad(w0.lo,x.lo,mad(w0.hi,x.hi,a0_10));
     a1_10=mad(w1.lo,x.lo,mad(w1.hi,x.hi,a1_10));
   }
   { half8 x=X[11*(K/8)+c];
     a0_11=mad(w0.lo,x.lo,mad(w0.hi,x.hi,a0_11));
     a1_11=mad(w1.lo,x.lo,mad(w1.hi,x.hi,a1_11));
   }
   { half8 x=X[12*(K/8)+c];
     a0_12=mad(w0.lo,x.lo,mad(w0.hi,x.hi,a0_12));
     a1_12=mad(w1.lo,x.lo,mad(w1.hi,x.hi,a1_12));
   }
   { half8 x=X[13*(K/8)+c];
     a0_13=mad(w0.lo,x.lo,mad(w0.hi,x.hi,a0_13));
     a1_13=mad(w1.lo,x.lo,mad(w1.hi,x.hi,a1_13));
   }
   { half8 x=X[14*(K/8)+c];
     a0_14=mad(w0.lo,x.lo,mad(w0.hi,x.hi,a0_14));
     a1_14=mad(w1.lo,x.lo,mad(w1.hi,x.hi,a1_14));
   }
   { half8 x=X[15*(K/8)+c];
     a0_15=mad(w0.lo,x.lo,mad(w0.hi,x.hi,a0_15));
     a1_15=mad(w1.lo,x.lo,mad(w1.hi,x.hi,a1_15));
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
  acc0_8+=((float)a0_8.x+(float)a0_8.y)+((float)a0_8.z+(float)a0_8.w);
  acc0_9+=((float)a0_9.x+(float)a0_9.y)+((float)a0_9.z+(float)a0_9.w);
  acc0_10+=((float)a0_10.x+(float)a0_10.y)+((float)a0_10.z+(float)a0_10.w);
  acc0_11+=((float)a0_11.x+(float)a0_11.y)+((float)a0_11.z+(float)a0_11.w);
  acc0_12+=((float)a0_12.x+(float)a0_12.y)+((float)a0_12.z+(float)a0_12.w);
  acc0_13+=((float)a0_13.x+(float)a0_13.y)+((float)a0_13.z+(float)a0_13.w);
  acc0_14+=((float)a0_14.x+(float)a0_14.y)+((float)a0_14.z+(float)a0_14.w);
  acc0_15+=((float)a0_15.x+(float)a0_15.y)+((float)a0_15.z+(float)a0_15.w);
  acc1_0+=((float)a1_0.x+(float)a1_0.y)+((float)a1_0.z+(float)a1_0.w);
  acc1_1+=((float)a1_1.x+(float)a1_1.y)+((float)a1_1.z+(float)a1_1.w);
  acc1_2+=((float)a1_2.x+(float)a1_2.y)+((float)a1_2.z+(float)a1_2.w);
  acc1_3+=((float)a1_3.x+(float)a1_3.y)+((float)a1_3.z+(float)a1_3.w);
  acc1_4+=((float)a1_4.x+(float)a1_4.y)+((float)a1_4.z+(float)a1_4.w);
  acc1_5+=((float)a1_5.x+(float)a1_5.y)+((float)a1_5.z+(float)a1_5.w);
  acc1_6+=((float)a1_6.x+(float)a1_6.y)+((float)a1_6.z+(float)a1_6.w);
  acc1_7+=((float)a1_7.x+(float)a1_7.y)+((float)a1_7.z+(float)a1_7.w);
  acc1_8+=((float)a1_8.x+(float)a1_8.y)+((float)a1_8.z+(float)a1_8.w);
  acc1_9+=((float)a1_9.x+(float)a1_9.y)+((float)a1_9.z+(float)a1_9.w);
  acc1_10+=((float)a1_10.x+(float)a1_10.y)+((float)a1_10.z+(float)a1_10.w);
  acc1_11+=((float)a1_11.x+(float)a1_11.y)+((float)a1_11.z+(float)a1_11.w);
  acc1_12+=((float)a1_12.x+(float)a1_12.y)+((float)a1_12.z+(float)a1_12.w);
  acc1_13+=((float)a1_13.x+(float)a1_13.y)+((float)a1_13.z+(float)a1_13.w);
  acc1_14+=((float)a1_14.x+(float)a1_14.y)+((float)a1_14.z+(float)a1_14.w);
  acc1_15+=((float)a1_15.x+(float)a1_15.y)+((float)a1_15.z+(float)a1_15.w);
 }
 Y[0*M+0*MR+t]=acc0_0;
 Y[1*M+0*MR+t]=acc0_1;
 Y[2*M+0*MR+t]=acc0_2;
 Y[3*M+0*MR+t]=acc0_3;
 Y[4*M+0*MR+t]=acc0_4;
 Y[5*M+0*MR+t]=acc0_5;
 Y[6*M+0*MR+t]=acc0_6;
 Y[7*M+0*MR+t]=acc0_7;
 Y[8*M+0*MR+t]=acc0_8;
 Y[9*M+0*MR+t]=acc0_9;
 Y[10*M+0*MR+t]=acc0_10;
 Y[11*M+0*MR+t]=acc0_11;
 Y[12*M+0*MR+t]=acc0_12;
 Y[13*M+0*MR+t]=acc0_13;
 Y[14*M+0*MR+t]=acc0_14;
 Y[15*M+0*MR+t]=acc0_15;
 Y[0*M+1*MR+t]=acc1_0;
 Y[1*M+1*MR+t]=acc1_1;
 Y[2*M+1*MR+t]=acc1_2;
 Y[3*M+1*MR+t]=acc1_3;
 Y[4*M+1*MR+t]=acc1_4;
 Y[5*M+1*MR+t]=acc1_5;
 Y[6*M+1*MR+t]=acc1_6;
 Y[7*M+1*MR+t]=acc1_7;
 Y[8*M+1*MR+t]=acc1_8;
 Y[9*M+1*MR+t]=acc1_9;
 Y[10*M+1*MR+t]=acc1_10;
 Y[11*M+1*MR+t]=acc1_11;
 Y[12*M+1*MR+t]=acc1_12;
 Y[13*M+1*MR+t]=acc1_13;
 Y[14*M+1*MR+t]=acc1_14;
 Y[15*M+1*MR+t]=acc1_15;
}
__kernel void empty(__global float* y){}
__kernel void stream(__global const uint4* restrict W, __global uint* restrict Y, int C){ const int t=get_global_id(0),T=get_global_size(0); uint4 s=(uint4)0; for(int c=0;c<C;c++) s^=W[c*T+t]; Y[t]=s.x^s.y^s.z^s.w; }
