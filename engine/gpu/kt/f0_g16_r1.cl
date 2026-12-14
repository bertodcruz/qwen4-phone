#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#define MR (M/1)
#define NGR (N/16)
__kernel __attribute__((reqd_work_group_size(WGS,1,1))) void gemm(__global const half8* restrict W, __global const half8* restrict X, __global float* restrict Y){
 const int ng=get_global_id(0)%NGR, t=get_global_id(0)/NGR; X+=ng*16*(K/8); Y+=ng*16*M;
 float f0_0=0.f,f0_1=0.f,f0_2=0.f,f0_3=0.f,f0_4=0.f,f0_5=0.f,f0_6=0.f,f0_7=0.f,f0_8=0.f,f0_9=0.f,f0_10=0.f,f0_11=0.f,f0_12=0.f,f0_13=0.f,f0_14=0.f,f0_15=0.f;
 for(int c0=0;c0<K/8;c0+=8){
  half4 a0_0=(half4)0,a0_1=(half4)0,a0_2=(half4)0,a0_3=(half4)0,a0_4=(half4)0,a0_5=(half4)0,a0_6=(half4)0,a0_7=(half4)0,a0_8=(half4)0,a0_9=(half4)0,a0_10=(half4)0,a0_11=(half4)0,a0_12=(half4)0,a0_13=(half4)0,a0_14=(half4)0,a0_15=(half4)0;
  for(int c=c0;c<c0+8;c++){
   half8 x0=X[0*(K/8)+c];
   half8 x1=X[1*(K/8)+c];
   half8 x2=X[2*(K/8)+c];
   half8 x3=X[3*(K/8)+c];
   half8 x4=X[4*(K/8)+c];
   half8 x5=X[5*(K/8)+c];
   half8 x6=X[6*(K/8)+c];
   half8 x7=X[7*(K/8)+c];
   half8 x8=X[8*(K/8)+c];
   half8 x9=X[9*(K/8)+c];
   half8 x10=X[10*(K/8)+c];
   half8 x11=X[11*(K/8)+c];
   half8 x12=X[12*(K/8)+c];
   half8 x13=X[13*(K/8)+c];
   half8 x14=X[14*(K/8)+c];
   half8 x15=X[15*(K/8)+c];
   { half8 w=W[c*M+0*MR+t];
     a0_0=mad(w.lo,x0.lo,mad(w.hi,x0.hi,a0_0));
     a0_1=mad(w.lo,x1.lo,mad(w.hi,x1.hi,a0_1));
     a0_2=mad(w.lo,x2.lo,mad(w.hi,x2.hi,a0_2));
     a0_3=mad(w.lo,x3.lo,mad(w.hi,x3.hi,a0_3));
     a0_4=mad(w.lo,x4.lo,mad(w.hi,x4.hi,a0_4));
     a0_5=mad(w.lo,x5.lo,mad(w.hi,x5.hi,a0_5));
     a0_6=mad(w.lo,x6.lo,mad(w.hi,x6.hi,a0_6));
     a0_7=mad(w.lo,x7.lo,mad(w.hi,x7.hi,a0_7));
     a0_8=mad(w.lo,x8.lo,mad(w.hi,x8.hi,a0_8));
     a0_9=mad(w.lo,x9.lo,mad(w.hi,x9.hi,a0_9));
     a0_10=mad(w.lo,x10.lo,mad(w.hi,x10.hi,a0_10));
     a0_11=mad(w.lo,x11.lo,mad(w.hi,x11.hi,a0_11));
     a0_12=mad(w.lo,x12.lo,mad(w.hi,x12.hi,a0_12));
     a0_13=mad(w.lo,x13.lo,mad(w.hi,x13.hi,a0_13));
     a0_14=mad(w.lo,x14.lo,mad(w.hi,x14.hi,a0_14));
     a0_15=mad(w.lo,x15.lo,mad(w.hi,x15.hi,a0_15));
   }
  }
  f0_0+=((float)a0_0.x+(float)a0_0.y)+((float)a0_0.z+(float)a0_0.w);
  f0_1+=((float)a0_1.x+(float)a0_1.y)+((float)a0_1.z+(float)a0_1.w);
  f0_2+=((float)a0_2.x+(float)a0_2.y)+((float)a0_2.z+(float)a0_2.w);
  f0_3+=((float)a0_3.x+(float)a0_3.y)+((float)a0_3.z+(float)a0_3.w);
  f0_4+=((float)a0_4.x+(float)a0_4.y)+((float)a0_4.z+(float)a0_4.w);
  f0_5+=((float)a0_5.x+(float)a0_5.y)+((float)a0_5.z+(float)a0_5.w);
  f0_6+=((float)a0_6.x+(float)a0_6.y)+((float)a0_6.z+(float)a0_6.w);
  f0_7+=((float)a0_7.x+(float)a0_7.y)+((float)a0_7.z+(float)a0_7.w);
  f0_8+=((float)a0_8.x+(float)a0_8.y)+((float)a0_8.z+(float)a0_8.w);
  f0_9+=((float)a0_9.x+(float)a0_9.y)+((float)a0_9.z+(float)a0_9.w);
  f0_10+=((float)a0_10.x+(float)a0_10.y)+((float)a0_10.z+(float)a0_10.w);
  f0_11+=((float)a0_11.x+(float)a0_11.y)+((float)a0_11.z+(float)a0_11.w);
  f0_12+=((float)a0_12.x+(float)a0_12.y)+((float)a0_12.z+(float)a0_12.w);
  f0_13+=((float)a0_13.x+(float)a0_13.y)+((float)a0_13.z+(float)a0_13.w);
  f0_14+=((float)a0_14.x+(float)a0_14.y)+((float)a0_14.z+(float)a0_14.w);
  f0_15+=((float)a0_15.x+(float)a0_15.y)+((float)a0_15.z+(float)a0_15.w);
 }
 Y[0*M+0*MR+t]=f0_0;
 Y[1*M+0*MR+t]=f0_1;
 Y[2*M+0*MR+t]=f0_2;
 Y[3*M+0*MR+t]=f0_3;
 Y[4*M+0*MR+t]=f0_4;
 Y[5*M+0*MR+t]=f0_5;
 Y[6*M+0*MR+t]=f0_6;
 Y[7*M+0*MR+t]=f0_7;
 Y[8*M+0*MR+t]=f0_8;
 Y[9*M+0*MR+t]=f0_9;
 Y[10*M+0*MR+t]=f0_10;
 Y[11*M+0*MR+t]=f0_11;
 Y[12*M+0*MR+t]=f0_12;
 Y[13*M+0*MR+t]=f0_13;
 Y[14*M+0*MR+t]=f0_14;
 Y[15*M+0*MR+t]=f0_15;
}
__kernel void empty(__global float* y){}
__kernel void stream(__global const uint4* restrict W, __global uint* restrict Y, int C){ const int t=get_global_id(0),T=get_global_size(0); uint4 s=(uint4)0; for(int c=0;c<C;c++) s^=W[c*T+t]; Y[t]=s.x^s.y^s.z^s.w; }
