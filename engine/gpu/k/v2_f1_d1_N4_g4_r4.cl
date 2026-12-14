#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_qcom_dot_product8 : enable
#ifndef XQ
#define XQ __constant
#endif
#define MR (M/4)
__kernel __attribute__((reqd_work_group_size(WGS,1,1))) void gemm(__global const uint4* restrict W, XQ const uint4* restrict X, __global const float2* restrict SW, __global float* restrict Y, XQ const float* restrict XS){
 const int ng=get_global_id(0)%1, t=get_global_id(0)/1; X+=ng*4*(K/16); Y+=ng*4*M; XS+=ng*4;
 int acc0_0=0,acc0_1=0,acc0_2=0,acc0_3=0;
 int acc1_0=0,acc1_1=0,acc1_2=0,acc1_3=0;
 int acc2_0=0,acc2_1=0,acc2_2=0,acc2_3=0;
 int acc3_0=0,acc3_1=0,acc3_2=0,acc3_3=0;
 for(int c=0;c<K/16;c++){
  uint4 w0=W[c*M+0*MR+t];
  uint4 w1=W[c*M+1*MR+t];
  uint4 w2=W[c*M+2*MR+t];
  uint4 w3=W[c*M+3*MR+t];
  XQ const uint* xs=(XQ const uint*)X;
  acc0_0=qcom_dot8_acc(w0.x,xs[(0*(K/16)+c)*4+0],acc0_0);
  acc1_0=qcom_dot8_acc(w1.x,xs[(0*(K/16)+c)*4+0],acc1_0);
  acc2_0=qcom_dot8_acc(w2.x,xs[(0*(K/16)+c)*4+0],acc2_0);
  acc3_0=qcom_dot8_acc(w3.x,xs[(0*(K/16)+c)*4+0],acc3_0);
  acc0_1=qcom_dot8_acc(w0.x,xs[(1*(K/16)+c)*4+0],acc0_1);
  acc1_1=qcom_dot8_acc(w1.x,xs[(1*(K/16)+c)*4+0],acc1_1);
  acc2_1=qcom_dot8_acc(w2.x,xs[(1*(K/16)+c)*4+0],acc2_1);
  acc3_1=qcom_dot8_acc(w3.x,xs[(1*(K/16)+c)*4+0],acc3_1);
  acc0_2=qcom_dot8_acc(w0.x,xs[(2*(K/16)+c)*4+0],acc0_2);
  acc1_2=qcom_dot8_acc(w1.x,xs[(2*(K/16)+c)*4+0],acc1_2);
  acc2_2=qcom_dot8_acc(w2.x,xs[(2*(K/16)+c)*4+0],acc2_2);
  acc3_2=qcom_dot8_acc(w3.x,xs[(2*(K/16)+c)*4+0],acc3_2);
  acc0_3=qcom_dot8_acc(w0.x,xs[(3*(K/16)+c)*4+0],acc0_3);
  acc1_3=qcom_dot8_acc(w1.x,xs[(3*(K/16)+c)*4+0],acc1_3);
  acc2_3=qcom_dot8_acc(w2.x,xs[(3*(K/16)+c)*4+0],acc2_3);
  acc3_3=qcom_dot8_acc(w3.x,xs[(3*(K/16)+c)*4+0],acc3_3);
  acc0_0=qcom_dot8_acc(w0.y,xs[(0*(K/16)+c)*4+1],acc0_0);
  acc1_0=qcom_dot8_acc(w1.y,xs[(0*(K/16)+c)*4+1],acc1_0);
  acc2_0=qcom_dot8_acc(w2.y,xs[(0*(K/16)+c)*4+1],acc2_0);
  acc3_0=qcom_dot8_acc(w3.y,xs[(0*(K/16)+c)*4+1],acc3_0);
  acc0_1=qcom_dot8_acc(w0.y,xs[(1*(K/16)+c)*4+1],acc0_1);
  acc1_1=qcom_dot8_acc(w1.y,xs[(1*(K/16)+c)*4+1],acc1_1);
  acc2_1=qcom_dot8_acc(w2.y,xs[(1*(K/16)+c)*4+1],acc2_1);
  acc3_1=qcom_dot8_acc(w3.y,xs[(1*(K/16)+c)*4+1],acc3_1);
  acc0_2=qcom_dot8_acc(w0.y,xs[(2*(K/16)+c)*4+1],acc0_2);
  acc1_2=qcom_dot8_acc(w1.y,xs[(2*(K/16)+c)*4+1],acc1_2);
  acc2_2=qcom_dot8_acc(w2.y,xs[(2*(K/16)+c)*4+1],acc2_2);
  acc3_2=qcom_dot8_acc(w3.y,xs[(2*(K/16)+c)*4+1],acc3_2);
  acc0_3=qcom_dot8_acc(w0.y,xs[(3*(K/16)+c)*4+1],acc0_3);
  acc1_3=qcom_dot8_acc(w1.y,xs[(3*(K/16)+c)*4+1],acc1_3);
  acc2_3=qcom_dot8_acc(w2.y,xs[(3*(K/16)+c)*4+1],acc2_3);
  acc3_3=qcom_dot8_acc(w3.y,xs[(3*(K/16)+c)*4+1],acc3_3);
  acc0_0=qcom_dot8_acc(w0.z,xs[(0*(K/16)+c)*4+2],acc0_0);
  acc1_0=qcom_dot8_acc(w1.z,xs[(0*(K/16)+c)*4+2],acc1_0);
  acc2_0=qcom_dot8_acc(w2.z,xs[(0*(K/16)+c)*4+2],acc2_0);
  acc3_0=qcom_dot8_acc(w3.z,xs[(0*(K/16)+c)*4+2],acc3_0);
  acc0_1=qcom_dot8_acc(w0.z,xs[(1*(K/16)+c)*4+2],acc0_1);
  acc1_1=qcom_dot8_acc(w1.z,xs[(1*(K/16)+c)*4+2],acc1_1);
  acc2_1=qcom_dot8_acc(w2.z,xs[(1*(K/16)+c)*4+2],acc2_1);
  acc3_1=qcom_dot8_acc(w3.z,xs[(1*(K/16)+c)*4+2],acc3_1);
  acc0_2=qcom_dot8_acc(w0.z,xs[(2*(K/16)+c)*4+2],acc0_2);
  acc1_2=qcom_dot8_acc(w1.z,xs[(2*(K/16)+c)*4+2],acc1_2);
  acc2_2=qcom_dot8_acc(w2.z,xs[(2*(K/16)+c)*4+2],acc2_2);
  acc3_2=qcom_dot8_acc(w3.z,xs[(2*(K/16)+c)*4+2],acc3_2);
  acc0_3=qcom_dot8_acc(w0.z,xs[(3*(K/16)+c)*4+2],acc0_3);
  acc1_3=qcom_dot8_acc(w1.z,xs[(3*(K/16)+c)*4+2],acc1_3);
  acc2_3=qcom_dot8_acc(w2.z,xs[(3*(K/16)+c)*4+2],acc2_3);
  acc3_3=qcom_dot8_acc(w3.z,xs[(3*(K/16)+c)*4+2],acc3_3);
  acc0_0=qcom_dot8_acc(w0.w,xs[(0*(K/16)+c)*4+3],acc0_0);
  acc1_0=qcom_dot8_acc(w1.w,xs[(0*(K/16)+c)*4+3],acc1_0);
  acc2_0=qcom_dot8_acc(w2.w,xs[(0*(K/16)+c)*4+3],acc2_0);
  acc3_0=qcom_dot8_acc(w3.w,xs[(0*(K/16)+c)*4+3],acc3_0);
  acc0_1=qcom_dot8_acc(w0.w,xs[(1*(K/16)+c)*4+3],acc0_1);
  acc1_1=qcom_dot8_acc(w1.w,xs[(1*(K/16)+c)*4+3],acc1_1);
  acc2_1=qcom_dot8_acc(w2.w,xs[(1*(K/16)+c)*4+3],acc2_1);
  acc3_1=qcom_dot8_acc(w3.w,xs[(1*(K/16)+c)*4+3],acc3_1);
  acc0_2=qcom_dot8_acc(w0.w,xs[(2*(K/16)+c)*4+3],acc0_2);
  acc1_2=qcom_dot8_acc(w1.w,xs[(2*(K/16)+c)*4+3],acc1_2);
  acc2_2=qcom_dot8_acc(w2.w,xs[(2*(K/16)+c)*4+3],acc2_2);
  acc3_2=qcom_dot8_acc(w3.w,xs[(2*(K/16)+c)*4+3],acc3_2);
  acc0_3=qcom_dot8_acc(w0.w,xs[(3*(K/16)+c)*4+3],acc0_3);
  acc1_3=qcom_dot8_acc(w1.w,xs[(3*(K/16)+c)*4+3],acc1_3);
  acc2_3=qcom_dot8_acc(w2.w,xs[(3*(K/16)+c)*4+3],acc2_3);
  acc3_3=qcom_dot8_acc(w3.w,xs[(3*(K/16)+c)*4+3],acc3_3);
 }
 { float2 sw=SW[0*MR+t];
   Y[0*M+0*MR+t]=sw.x*XS[0]*(float)(acc0_0-128*(int)sw.y);
   Y[1*M+0*MR+t]=sw.x*XS[1]*(float)(acc0_1-128*(int)sw.y);
   Y[2*M+0*MR+t]=sw.x*XS[2]*(float)(acc0_2-128*(int)sw.y);
   Y[3*M+0*MR+t]=sw.x*XS[3]*(float)(acc0_3-128*(int)sw.y);
 }
 { float2 sw=SW[1*MR+t];
   Y[0*M+1*MR+t]=sw.x*XS[0]*(float)(acc1_0-128*(int)sw.y);
   Y[1*M+1*MR+t]=sw.x*XS[1]*(float)(acc1_1-128*(int)sw.y);
   Y[2*M+1*MR+t]=sw.x*XS[2]*(float)(acc1_2-128*(int)sw.y);
   Y[3*M+1*MR+t]=sw.x*XS[3]*(float)(acc1_3-128*(int)sw.y);
 }
 { float2 sw=SW[2*MR+t];
   Y[0*M+2*MR+t]=sw.x*XS[0]*(float)(acc2_0-128*(int)sw.y);
   Y[1*M+2*MR+t]=sw.x*XS[1]*(float)(acc2_1-128*(int)sw.y);
   Y[2*M+2*MR+t]=sw.x*XS[2]*(float)(acc2_2-128*(int)sw.y);
   Y[3*M+2*MR+t]=sw.x*XS[3]*(float)(acc2_3-128*(int)sw.y);
 }
 { float2 sw=SW[3*MR+t];
   Y[0*M+3*MR+t]=sw.x*XS[0]*(float)(acc3_0-128*(int)sw.y);
   Y[1*M+3*MR+t]=sw.x*XS[1]*(float)(acc3_1-128*(int)sw.y);
   Y[2*M+3*MR+t]=sw.x*XS[2]*(float)(acc3_2-128*(int)sw.y);
   Y[3*M+3*MR+t]=sw.x*XS[3]*(float)(acc3_3-128*(int)sw.y);
 }
}
__kernel void empty(__global float* y){}
__kernel void stream(__global const uint4* restrict W, __global uint* restrict Y, int C){ const int t=get_global_id(0),T=get_global_size(0); uint4 s=(uint4)0; for(int c=0;c<C;c++) s^=W[c*T+t]; Y[t]=s.x^s.y^s.z^s.w; }
