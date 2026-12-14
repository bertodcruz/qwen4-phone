#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_qcom_dot_product8 : enable
#ifndef XQ
#define XQ __constant
#endif
#define MR (M/2)
__kernel __attribute__((reqd_work_group_size(WGS,1,1))) void gemm(__global const uint4* restrict W, XQ const uint4* restrict X, __global const float2* restrict SW, __global float* restrict Y, XQ const float* restrict XS){
 const int ng=get_global_id(0)%1, t=get_global_id(0)/1; X+=ng*16*(K/16); Y+=ng*16*M; XS+=ng*16;
 int acc0_0=0,acc0_1=0,acc0_2=0,acc0_3=0,acc0_4=0,acc0_5=0,acc0_6=0,acc0_7=0,acc0_8=0,acc0_9=0,acc0_10=0,acc0_11=0,acc0_12=0,acc0_13=0,acc0_14=0,acc0_15=0;
 int acc1_0=0,acc1_1=0,acc1_2=0,acc1_3=0,acc1_4=0,acc1_5=0,acc1_6=0,acc1_7=0,acc1_8=0,acc1_9=0,acc1_10=0,acc1_11=0,acc1_12=0,acc1_13=0,acc1_14=0,acc1_15=0;
 for(int c=0;c<K/16;c++){
  uint4 w0=W[c*M+0*MR+t];
  uint4 w1=W[c*M+1*MR+t];
  { uint4 x=X[0*(K/16)+c];
    acc0_0=qcom_dot8_acc(w0.x,x.x,acc0_0); acc0_0=qcom_dot8_acc(w0.y,x.y,acc0_0); acc0_0=qcom_dot8_acc(w0.z,x.z,acc0_0); acc0_0=qcom_dot8_acc(w0.w,x.w,acc0_0);
    acc1_0=qcom_dot8_acc(w1.x,x.x,acc1_0); acc1_0=qcom_dot8_acc(w1.y,x.y,acc1_0); acc1_0=qcom_dot8_acc(w1.z,x.z,acc1_0); acc1_0=qcom_dot8_acc(w1.w,x.w,acc1_0);
  }
  { uint4 x=X[1*(K/16)+c];
    acc0_1=qcom_dot8_acc(w0.x,x.x,acc0_1); acc0_1=qcom_dot8_acc(w0.y,x.y,acc0_1); acc0_1=qcom_dot8_acc(w0.z,x.z,acc0_1); acc0_1=qcom_dot8_acc(w0.w,x.w,acc0_1);
    acc1_1=qcom_dot8_acc(w1.x,x.x,acc1_1); acc1_1=qcom_dot8_acc(w1.y,x.y,acc1_1); acc1_1=qcom_dot8_acc(w1.z,x.z,acc1_1); acc1_1=qcom_dot8_acc(w1.w,x.w,acc1_1);
  }
  { uint4 x=X[2*(K/16)+c];
    acc0_2=qcom_dot8_acc(w0.x,x.x,acc0_2); acc0_2=qcom_dot8_acc(w0.y,x.y,acc0_2); acc0_2=qcom_dot8_acc(w0.z,x.z,acc0_2); acc0_2=qcom_dot8_acc(w0.w,x.w,acc0_2);
    acc1_2=qcom_dot8_acc(w1.x,x.x,acc1_2); acc1_2=qcom_dot8_acc(w1.y,x.y,acc1_2); acc1_2=qcom_dot8_acc(w1.z,x.z,acc1_2); acc1_2=qcom_dot8_acc(w1.w,x.w,acc1_2);
  }
  { uint4 x=X[3*(K/16)+c];
    acc0_3=qcom_dot8_acc(w0.x,x.x,acc0_3); acc0_3=qcom_dot8_acc(w0.y,x.y,acc0_3); acc0_3=qcom_dot8_acc(w0.z,x.z,acc0_3); acc0_3=qcom_dot8_acc(w0.w,x.w,acc0_3);
    acc1_3=qcom_dot8_acc(w1.x,x.x,acc1_3); acc1_3=qcom_dot8_acc(w1.y,x.y,acc1_3); acc1_3=qcom_dot8_acc(w1.z,x.z,acc1_3); acc1_3=qcom_dot8_acc(w1.w,x.w,acc1_3);
  }
  { uint4 x=X[4*(K/16)+c];
    acc0_4=qcom_dot8_acc(w0.x,x.x,acc0_4); acc0_4=qcom_dot8_acc(w0.y,x.y,acc0_4); acc0_4=qcom_dot8_acc(w0.z,x.z,acc0_4); acc0_4=qcom_dot8_acc(w0.w,x.w,acc0_4);
    acc1_4=qcom_dot8_acc(w1.x,x.x,acc1_4); acc1_4=qcom_dot8_acc(w1.y,x.y,acc1_4); acc1_4=qcom_dot8_acc(w1.z,x.z,acc1_4); acc1_4=qcom_dot8_acc(w1.w,x.w,acc1_4);
  }
  { uint4 x=X[5*(K/16)+c];
    acc0_5=qcom_dot8_acc(w0.x,x.x,acc0_5); acc0_5=qcom_dot8_acc(w0.y,x.y,acc0_5); acc0_5=qcom_dot8_acc(w0.z,x.z,acc0_5); acc0_5=qcom_dot8_acc(w0.w,x.w,acc0_5);
    acc1_5=qcom_dot8_acc(w1.x,x.x,acc1_5); acc1_5=qcom_dot8_acc(w1.y,x.y,acc1_5); acc1_5=qcom_dot8_acc(w1.z,x.z,acc1_5); acc1_5=qcom_dot8_acc(w1.w,x.w,acc1_5);
  }
  { uint4 x=X[6*(K/16)+c];
    acc0_6=qcom_dot8_acc(w0.x,x.x,acc0_6); acc0_6=qcom_dot8_acc(w0.y,x.y,acc0_6); acc0_6=qcom_dot8_acc(w0.z,x.z,acc0_6); acc0_6=qcom_dot8_acc(w0.w,x.w,acc0_6);
    acc1_6=qcom_dot8_acc(w1.x,x.x,acc1_6); acc1_6=qcom_dot8_acc(w1.y,x.y,acc1_6); acc1_6=qcom_dot8_acc(w1.z,x.z,acc1_6); acc1_6=qcom_dot8_acc(w1.w,x.w,acc1_6);
  }
  { uint4 x=X[7*(K/16)+c];
    acc0_7=qcom_dot8_acc(w0.x,x.x,acc0_7); acc0_7=qcom_dot8_acc(w0.y,x.y,acc0_7); acc0_7=qcom_dot8_acc(w0.z,x.z,acc0_7); acc0_7=qcom_dot8_acc(w0.w,x.w,acc0_7);
    acc1_7=qcom_dot8_acc(w1.x,x.x,acc1_7); acc1_7=qcom_dot8_acc(w1.y,x.y,acc1_7); acc1_7=qcom_dot8_acc(w1.z,x.z,acc1_7); acc1_7=qcom_dot8_acc(w1.w,x.w,acc1_7);
  }
  { uint4 x=X[8*(K/16)+c];
    acc0_8=qcom_dot8_acc(w0.x,x.x,acc0_8); acc0_8=qcom_dot8_acc(w0.y,x.y,acc0_8); acc0_8=qcom_dot8_acc(w0.z,x.z,acc0_8); acc0_8=qcom_dot8_acc(w0.w,x.w,acc0_8);
    acc1_8=qcom_dot8_acc(w1.x,x.x,acc1_8); acc1_8=qcom_dot8_acc(w1.y,x.y,acc1_8); acc1_8=qcom_dot8_acc(w1.z,x.z,acc1_8); acc1_8=qcom_dot8_acc(w1.w,x.w,acc1_8);
  }
  { uint4 x=X[9*(K/16)+c];
    acc0_9=qcom_dot8_acc(w0.x,x.x,acc0_9); acc0_9=qcom_dot8_acc(w0.y,x.y,acc0_9); acc0_9=qcom_dot8_acc(w0.z,x.z,acc0_9); acc0_9=qcom_dot8_acc(w0.w,x.w,acc0_9);
    acc1_9=qcom_dot8_acc(w1.x,x.x,acc1_9); acc1_9=qcom_dot8_acc(w1.y,x.y,acc1_9); acc1_9=qcom_dot8_acc(w1.z,x.z,acc1_9); acc1_9=qcom_dot8_acc(w1.w,x.w,acc1_9);
  }
  { uint4 x=X[10*(K/16)+c];
    acc0_10=qcom_dot8_acc(w0.x,x.x,acc0_10); acc0_10=qcom_dot8_acc(w0.y,x.y,acc0_10); acc0_10=qcom_dot8_acc(w0.z,x.z,acc0_10); acc0_10=qcom_dot8_acc(w0.w,x.w,acc0_10);
    acc1_10=qcom_dot8_acc(w1.x,x.x,acc1_10); acc1_10=qcom_dot8_acc(w1.y,x.y,acc1_10); acc1_10=qcom_dot8_acc(w1.z,x.z,acc1_10); acc1_10=qcom_dot8_acc(w1.w,x.w,acc1_10);
  }
  { uint4 x=X[11*(K/16)+c];
    acc0_11=qcom_dot8_acc(w0.x,x.x,acc0_11); acc0_11=qcom_dot8_acc(w0.y,x.y,acc0_11); acc0_11=qcom_dot8_acc(w0.z,x.z,acc0_11); acc0_11=qcom_dot8_acc(w0.w,x.w,acc0_11);
    acc1_11=qcom_dot8_acc(w1.x,x.x,acc1_11); acc1_11=qcom_dot8_acc(w1.y,x.y,acc1_11); acc1_11=qcom_dot8_acc(w1.z,x.z,acc1_11); acc1_11=qcom_dot8_acc(w1.w,x.w,acc1_11);
  }
  { uint4 x=X[12*(K/16)+c];
    acc0_12=qcom_dot8_acc(w0.x,x.x,acc0_12); acc0_12=qcom_dot8_acc(w0.y,x.y,acc0_12); acc0_12=qcom_dot8_acc(w0.z,x.z,acc0_12); acc0_12=qcom_dot8_acc(w0.w,x.w,acc0_12);
    acc1_12=qcom_dot8_acc(w1.x,x.x,acc1_12); acc1_12=qcom_dot8_acc(w1.y,x.y,acc1_12); acc1_12=qcom_dot8_acc(w1.z,x.z,acc1_12); acc1_12=qcom_dot8_acc(w1.w,x.w,acc1_12);
  }
  { uint4 x=X[13*(K/16)+c];
    acc0_13=qcom_dot8_acc(w0.x,x.x,acc0_13); acc0_13=qcom_dot8_acc(w0.y,x.y,acc0_13); acc0_13=qcom_dot8_acc(w0.z,x.z,acc0_13); acc0_13=qcom_dot8_acc(w0.w,x.w,acc0_13);
    acc1_13=qcom_dot8_acc(w1.x,x.x,acc1_13); acc1_13=qcom_dot8_acc(w1.y,x.y,acc1_13); acc1_13=qcom_dot8_acc(w1.z,x.z,acc1_13); acc1_13=qcom_dot8_acc(w1.w,x.w,acc1_13);
  }
  { uint4 x=X[14*(K/16)+c];
    acc0_14=qcom_dot8_acc(w0.x,x.x,acc0_14); acc0_14=qcom_dot8_acc(w0.y,x.y,acc0_14); acc0_14=qcom_dot8_acc(w0.z,x.z,acc0_14); acc0_14=qcom_dot8_acc(w0.w,x.w,acc0_14);
    acc1_14=qcom_dot8_acc(w1.x,x.x,acc1_14); acc1_14=qcom_dot8_acc(w1.y,x.y,acc1_14); acc1_14=qcom_dot8_acc(w1.z,x.z,acc1_14); acc1_14=qcom_dot8_acc(w1.w,x.w,acc1_14);
  }
  { uint4 x=X[15*(K/16)+c];
    acc0_15=qcom_dot8_acc(w0.x,x.x,acc0_15); acc0_15=qcom_dot8_acc(w0.y,x.y,acc0_15); acc0_15=qcom_dot8_acc(w0.z,x.z,acc0_15); acc0_15=qcom_dot8_acc(w0.w,x.w,acc0_15);
    acc1_15=qcom_dot8_acc(w1.x,x.x,acc1_15); acc1_15=qcom_dot8_acc(w1.y,x.y,acc1_15); acc1_15=qcom_dot8_acc(w1.z,x.z,acc1_15); acc1_15=qcom_dot8_acc(w1.w,x.w,acc1_15);
  }
 }
 { float2 sw=SW[0*MR+t];
   Y[0*M+0*MR+t]=sw.x*XS[0]*(float)(acc0_0-128*(int)sw.y);
   Y[1*M+0*MR+t]=sw.x*XS[1]*(float)(acc0_1-128*(int)sw.y);
   Y[2*M+0*MR+t]=sw.x*XS[2]*(float)(acc0_2-128*(int)sw.y);
   Y[3*M+0*MR+t]=sw.x*XS[3]*(float)(acc0_3-128*(int)sw.y);
   Y[4*M+0*MR+t]=sw.x*XS[4]*(float)(acc0_4-128*(int)sw.y);
   Y[5*M+0*MR+t]=sw.x*XS[5]*(float)(acc0_5-128*(int)sw.y);
   Y[6*M+0*MR+t]=sw.x*XS[6]*(float)(acc0_6-128*(int)sw.y);
   Y[7*M+0*MR+t]=sw.x*XS[7]*(float)(acc0_7-128*(int)sw.y);
   Y[8*M+0*MR+t]=sw.x*XS[8]*(float)(acc0_8-128*(int)sw.y);
   Y[9*M+0*MR+t]=sw.x*XS[9]*(float)(acc0_9-128*(int)sw.y);
   Y[10*M+0*MR+t]=sw.x*XS[10]*(float)(acc0_10-128*(int)sw.y);
   Y[11*M+0*MR+t]=sw.x*XS[11]*(float)(acc0_11-128*(int)sw.y);
   Y[12*M+0*MR+t]=sw.x*XS[12]*(float)(acc0_12-128*(int)sw.y);
   Y[13*M+0*MR+t]=sw.x*XS[13]*(float)(acc0_13-128*(int)sw.y);
   Y[14*M+0*MR+t]=sw.x*XS[14]*(float)(acc0_14-128*(int)sw.y);
   Y[15*M+0*MR+t]=sw.x*XS[15]*(float)(acc0_15-128*(int)sw.y);
 }
 { float2 sw=SW[1*MR+t];
   Y[0*M+1*MR+t]=sw.x*XS[0]*(float)(acc1_0-128*(int)sw.y);
   Y[1*M+1*MR+t]=sw.x*XS[1]*(float)(acc1_1-128*(int)sw.y);
   Y[2*M+1*MR+t]=sw.x*XS[2]*(float)(acc1_2-128*(int)sw.y);
   Y[3*M+1*MR+t]=sw.x*XS[3]*(float)(acc1_3-128*(int)sw.y);
   Y[4*M+1*MR+t]=sw.x*XS[4]*(float)(acc1_4-128*(int)sw.y);
   Y[5*M+1*MR+t]=sw.x*XS[5]*(float)(acc1_5-128*(int)sw.y);
   Y[6*M+1*MR+t]=sw.x*XS[6]*(float)(acc1_6-128*(int)sw.y);
   Y[7*M+1*MR+t]=sw.x*XS[7]*(float)(acc1_7-128*(int)sw.y);
   Y[8*M+1*MR+t]=sw.x*XS[8]*(float)(acc1_8-128*(int)sw.y);
   Y[9*M+1*MR+t]=sw.x*XS[9]*(float)(acc1_9-128*(int)sw.y);
   Y[10*M+1*MR+t]=sw.x*XS[10]*(float)(acc1_10-128*(int)sw.y);
   Y[11*M+1*MR+t]=sw.x*XS[11]*(float)(acc1_11-128*(int)sw.y);
   Y[12*M+1*MR+t]=sw.x*XS[12]*(float)(acc1_12-128*(int)sw.y);
   Y[13*M+1*MR+t]=sw.x*XS[13]*(float)(acc1_13-128*(int)sw.y);
   Y[14*M+1*MR+t]=sw.x*XS[14]*(float)(acc1_14-128*(int)sw.y);
   Y[15*M+1*MR+t]=sw.x*XS[15]*(float)(acc1_15-128*(int)sw.y);
 }
}
__kernel void empty(__global float* y){}
__kernel void stream(__global const uint4* restrict W, __global uint* restrict Y, int C){ const int t=get_global_id(0),T=get_global_size(0); uint4 s=(uint4)0; for(int c=0;c<C;c++) s^=W[c*T+t]; Y[t]=s.x^s.y^s.z^s.w; }
