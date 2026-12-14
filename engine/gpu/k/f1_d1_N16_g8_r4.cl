#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_qcom_dot_product8 : enable
#ifndef XQ
#define XQ __constant
#endif
#define MR (M/4)
__kernel __attribute__((reqd_work_group_size(WGS,1,1))) void gemm(__global const uint4* restrict W, XQ const uint4* restrict X, __global const float2* restrict SW, __global float* restrict Y, XQ const float* restrict XS){
 const int ng=get_global_id(0)%2, t=get_global_id(0)/2; X+=ng*8*(K/16); Y+=ng*8*M; XS+=ng*8;
 int acc0_0=0,acc0_1=0,acc0_2=0,acc0_3=0,acc0_4=0,acc0_5=0,acc0_6=0,acc0_7=0;
 int acc1_0=0,acc1_1=0,acc1_2=0,acc1_3=0,acc1_4=0,acc1_5=0,acc1_6=0,acc1_7=0;
 int acc2_0=0,acc2_1=0,acc2_2=0,acc2_3=0,acc2_4=0,acc2_5=0,acc2_6=0,acc2_7=0;
 int acc3_0=0,acc3_1=0,acc3_2=0,acc3_3=0,acc3_4=0,acc3_5=0,acc3_6=0,acc3_7=0;
 for(int c=0;c<K/16;c++){
  uint4 w0=W[c*M+0*MR+t];
  uint4 w1=W[c*M+1*MR+t];
  uint4 w2=W[c*M+2*MR+t];
  uint4 w3=W[c*M+3*MR+t];
  { uint4 x=X[0*(K/16)+c];
    acc0_0=qcom_dot8_acc(w0.x,x.x,acc0_0); acc0_0=qcom_dot8_acc(w0.y,x.y,acc0_0); acc0_0=qcom_dot8_acc(w0.z,x.z,acc0_0); acc0_0=qcom_dot8_acc(w0.w,x.w,acc0_0);
    acc1_0=qcom_dot8_acc(w1.x,x.x,acc1_0); acc1_0=qcom_dot8_acc(w1.y,x.y,acc1_0); acc1_0=qcom_dot8_acc(w1.z,x.z,acc1_0); acc1_0=qcom_dot8_acc(w1.w,x.w,acc1_0);
    acc2_0=qcom_dot8_acc(w2.x,x.x,acc2_0); acc2_0=qcom_dot8_acc(w2.y,x.y,acc2_0); acc2_0=qcom_dot8_acc(w2.z,x.z,acc2_0); acc2_0=qcom_dot8_acc(w2.w,x.w,acc2_0);
    acc3_0=qcom_dot8_acc(w3.x,x.x,acc3_0); acc3_0=qcom_dot8_acc(w3.y,x.y,acc3_0); acc3_0=qcom_dot8_acc(w3.z,x.z,acc3_0); acc3_0=qcom_dot8_acc(w3.w,x.w,acc3_0);
  }
  { uint4 x=X[1*(K/16)+c];
    acc0_1=qcom_dot8_acc(w0.x,x.x,acc0_1); acc0_1=qcom_dot8_acc(w0.y,x.y,acc0_1); acc0_1=qcom_dot8_acc(w0.z,x.z,acc0_1); acc0_1=qcom_dot8_acc(w0.w,x.w,acc0_1);
    acc1_1=qcom_dot8_acc(w1.x,x.x,acc1_1); acc1_1=qcom_dot8_acc(w1.y,x.y,acc1_1); acc1_1=qcom_dot8_acc(w1.z,x.z,acc1_1); acc1_1=qcom_dot8_acc(w1.w,x.w,acc1_1);
    acc2_1=qcom_dot8_acc(w2.x,x.x,acc2_1); acc2_1=qcom_dot8_acc(w2.y,x.y,acc2_1); acc2_1=qcom_dot8_acc(w2.z,x.z,acc2_1); acc2_1=qcom_dot8_acc(w2.w,x.w,acc2_1);
    acc3_1=qcom_dot8_acc(w3.x,x.x,acc3_1); acc3_1=qcom_dot8_acc(w3.y,x.y,acc3_1); acc3_1=qcom_dot8_acc(w3.z,x.z,acc3_1); acc3_1=qcom_dot8_acc(w3.w,x.w,acc3_1);
  }
  { uint4 x=X[2*(K/16)+c];
    acc0_2=qcom_dot8_acc(w0.x,x.x,acc0_2); acc0_2=qcom_dot8_acc(w0.y,x.y,acc0_2); acc0_2=qcom_dot8_acc(w0.z,x.z,acc0_2); acc0_2=qcom_dot8_acc(w0.w,x.w,acc0_2);
    acc1_2=qcom_dot8_acc(w1.x,x.x,acc1_2); acc1_2=qcom_dot8_acc(w1.y,x.y,acc1_2); acc1_2=qcom_dot8_acc(w1.z,x.z,acc1_2); acc1_2=qcom_dot8_acc(w1.w,x.w,acc1_2);
    acc2_2=qcom_dot8_acc(w2.x,x.x,acc2_2); acc2_2=qcom_dot8_acc(w2.y,x.y,acc2_2); acc2_2=qcom_dot8_acc(w2.z,x.z,acc2_2); acc2_2=qcom_dot8_acc(w2.w,x.w,acc2_2);
    acc3_2=qcom_dot8_acc(w3.x,x.x,acc3_2); acc3_2=qcom_dot8_acc(w3.y,x.y,acc3_2); acc3_2=qcom_dot8_acc(w3.z,x.z,acc3_2); acc3_2=qcom_dot8_acc(w3.w,x.w,acc3_2);
  }
  { uint4 x=X[3*(K/16)+c];
    acc0_3=qcom_dot8_acc(w0.x,x.x,acc0_3); acc0_3=qcom_dot8_acc(w0.y,x.y,acc0_3); acc0_3=qcom_dot8_acc(w0.z,x.z,acc0_3); acc0_3=qcom_dot8_acc(w0.w,x.w,acc0_3);
    acc1_3=qcom_dot8_acc(w1.x,x.x,acc1_3); acc1_3=qcom_dot8_acc(w1.y,x.y,acc1_3); acc1_3=qcom_dot8_acc(w1.z,x.z,acc1_3); acc1_3=qcom_dot8_acc(w1.w,x.w,acc1_3);
    acc2_3=qcom_dot8_acc(w2.x,x.x,acc2_3); acc2_3=qcom_dot8_acc(w2.y,x.y,acc2_3); acc2_3=qcom_dot8_acc(w2.z,x.z,acc2_3); acc2_3=qcom_dot8_acc(w2.w,x.w,acc2_3);
    acc3_3=qcom_dot8_acc(w3.x,x.x,acc3_3); acc3_3=qcom_dot8_acc(w3.y,x.y,acc3_3); acc3_3=qcom_dot8_acc(w3.z,x.z,acc3_3); acc3_3=qcom_dot8_acc(w3.w,x.w,acc3_3);
  }
  { uint4 x=X[4*(K/16)+c];
    acc0_4=qcom_dot8_acc(w0.x,x.x,acc0_4); acc0_4=qcom_dot8_acc(w0.y,x.y,acc0_4); acc0_4=qcom_dot8_acc(w0.z,x.z,acc0_4); acc0_4=qcom_dot8_acc(w0.w,x.w,acc0_4);
    acc1_4=qcom_dot8_acc(w1.x,x.x,acc1_4); acc1_4=qcom_dot8_acc(w1.y,x.y,acc1_4); acc1_4=qcom_dot8_acc(w1.z,x.z,acc1_4); acc1_4=qcom_dot8_acc(w1.w,x.w,acc1_4);
    acc2_4=qcom_dot8_acc(w2.x,x.x,acc2_4); acc2_4=qcom_dot8_acc(w2.y,x.y,acc2_4); acc2_4=qcom_dot8_acc(w2.z,x.z,acc2_4); acc2_4=qcom_dot8_acc(w2.w,x.w,acc2_4);
    acc3_4=qcom_dot8_acc(w3.x,x.x,acc3_4); acc3_4=qcom_dot8_acc(w3.y,x.y,acc3_4); acc3_4=qcom_dot8_acc(w3.z,x.z,acc3_4); acc3_4=qcom_dot8_acc(w3.w,x.w,acc3_4);
  }
  { uint4 x=X[5*(K/16)+c];
    acc0_5=qcom_dot8_acc(w0.x,x.x,acc0_5); acc0_5=qcom_dot8_acc(w0.y,x.y,acc0_5); acc0_5=qcom_dot8_acc(w0.z,x.z,acc0_5); acc0_5=qcom_dot8_acc(w0.w,x.w,acc0_5);
    acc1_5=qcom_dot8_acc(w1.x,x.x,acc1_5); acc1_5=qcom_dot8_acc(w1.y,x.y,acc1_5); acc1_5=qcom_dot8_acc(w1.z,x.z,acc1_5); acc1_5=qcom_dot8_acc(w1.w,x.w,acc1_5);
    acc2_5=qcom_dot8_acc(w2.x,x.x,acc2_5); acc2_5=qcom_dot8_acc(w2.y,x.y,acc2_5); acc2_5=qcom_dot8_acc(w2.z,x.z,acc2_5); acc2_5=qcom_dot8_acc(w2.w,x.w,acc2_5);
    acc3_5=qcom_dot8_acc(w3.x,x.x,acc3_5); acc3_5=qcom_dot8_acc(w3.y,x.y,acc3_5); acc3_5=qcom_dot8_acc(w3.z,x.z,acc3_5); acc3_5=qcom_dot8_acc(w3.w,x.w,acc3_5);
  }
  { uint4 x=X[6*(K/16)+c];
    acc0_6=qcom_dot8_acc(w0.x,x.x,acc0_6); acc0_6=qcom_dot8_acc(w0.y,x.y,acc0_6); acc0_6=qcom_dot8_acc(w0.z,x.z,acc0_6); acc0_6=qcom_dot8_acc(w0.w,x.w,acc0_6);
    acc1_6=qcom_dot8_acc(w1.x,x.x,acc1_6); acc1_6=qcom_dot8_acc(w1.y,x.y,acc1_6); acc1_6=qcom_dot8_acc(w1.z,x.z,acc1_6); acc1_6=qcom_dot8_acc(w1.w,x.w,acc1_6);
    acc2_6=qcom_dot8_acc(w2.x,x.x,acc2_6); acc2_6=qcom_dot8_acc(w2.y,x.y,acc2_6); acc2_6=qcom_dot8_acc(w2.z,x.z,acc2_6); acc2_6=qcom_dot8_acc(w2.w,x.w,acc2_6);
    acc3_6=qcom_dot8_acc(w3.x,x.x,acc3_6); acc3_6=qcom_dot8_acc(w3.y,x.y,acc3_6); acc3_6=qcom_dot8_acc(w3.z,x.z,acc3_6); acc3_6=qcom_dot8_acc(w3.w,x.w,acc3_6);
  }
  { uint4 x=X[7*(K/16)+c];
    acc0_7=qcom_dot8_acc(w0.x,x.x,acc0_7); acc0_7=qcom_dot8_acc(w0.y,x.y,acc0_7); acc0_7=qcom_dot8_acc(w0.z,x.z,acc0_7); acc0_7=qcom_dot8_acc(w0.w,x.w,acc0_7);
    acc1_7=qcom_dot8_acc(w1.x,x.x,acc1_7); acc1_7=qcom_dot8_acc(w1.y,x.y,acc1_7); acc1_7=qcom_dot8_acc(w1.z,x.z,acc1_7); acc1_7=qcom_dot8_acc(w1.w,x.w,acc1_7);
    acc2_7=qcom_dot8_acc(w2.x,x.x,acc2_7); acc2_7=qcom_dot8_acc(w2.y,x.y,acc2_7); acc2_7=qcom_dot8_acc(w2.z,x.z,acc2_7); acc2_7=qcom_dot8_acc(w2.w,x.w,acc2_7);
    acc3_7=qcom_dot8_acc(w3.x,x.x,acc3_7); acc3_7=qcom_dot8_acc(w3.y,x.y,acc3_7); acc3_7=qcom_dot8_acc(w3.z,x.z,acc3_7); acc3_7=qcom_dot8_acc(w3.w,x.w,acc3_7);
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
 }
 { float2 sw=SW[2*MR+t];
   Y[0*M+2*MR+t]=sw.x*XS[0]*(float)(acc2_0-128*(int)sw.y);
   Y[1*M+2*MR+t]=sw.x*XS[1]*(float)(acc2_1-128*(int)sw.y);
   Y[2*M+2*MR+t]=sw.x*XS[2]*(float)(acc2_2-128*(int)sw.y);
   Y[3*M+2*MR+t]=sw.x*XS[3]*(float)(acc2_3-128*(int)sw.y);
   Y[4*M+2*MR+t]=sw.x*XS[4]*(float)(acc2_4-128*(int)sw.y);
   Y[5*M+2*MR+t]=sw.x*XS[5]*(float)(acc2_5-128*(int)sw.y);
   Y[6*M+2*MR+t]=sw.x*XS[6]*(float)(acc2_6-128*(int)sw.y);
   Y[7*M+2*MR+t]=sw.x*XS[7]*(float)(acc2_7-128*(int)sw.y);
 }
 { float2 sw=SW[3*MR+t];
   Y[0*M+3*MR+t]=sw.x*XS[0]*(float)(acc3_0-128*(int)sw.y);
   Y[1*M+3*MR+t]=sw.x*XS[1]*(float)(acc3_1-128*(int)sw.y);
   Y[2*M+3*MR+t]=sw.x*XS[2]*(float)(acc3_2-128*(int)sw.y);
   Y[3*M+3*MR+t]=sw.x*XS[3]*(float)(acc3_3-128*(int)sw.y);
   Y[4*M+3*MR+t]=sw.x*XS[4]*(float)(acc3_4-128*(int)sw.y);
   Y[5*M+3*MR+t]=sw.x*XS[5]*(float)(acc3_5-128*(int)sw.y);
   Y[6*M+3*MR+t]=sw.x*XS[6]*(float)(acc3_6-128*(int)sw.y);
   Y[7*M+3*MR+t]=sw.x*XS[7]*(float)(acc3_7-128*(int)sw.y);
 }
}
__kernel void empty(__global float* y){}
__kernel void stream(__global const uint4* restrict W, __global uint* restrict Y, int C){ const int t=get_global_id(0),T=get_global_size(0); uint4 s=(uint4)0; for(int c=0;c<C;c++) s^=W[c*T+t]; Y[t]=s.x^s.y^s.z^s.w; }
