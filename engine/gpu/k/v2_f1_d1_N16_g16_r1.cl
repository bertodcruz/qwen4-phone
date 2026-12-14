#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_qcom_dot_product8 : enable
#ifndef XQ
#define XQ __constant
#endif
#define MR (M/1)
__kernel __attribute__((reqd_work_group_size(WGS,1,1))) void gemm(__global const uint4* restrict W, XQ const uint4* restrict X, __global const float2* restrict SW, __global float* restrict Y, XQ const float* restrict XS){
 const int ng=get_global_id(0)%1, t=get_global_id(0)/1; X+=ng*16*(K/16); Y+=ng*16*M; XS+=ng*16;
 int acc0_0=0,acc0_1=0,acc0_2=0,acc0_3=0,acc0_4=0,acc0_5=0,acc0_6=0,acc0_7=0,acc0_8=0,acc0_9=0,acc0_10=0,acc0_11=0,acc0_12=0,acc0_13=0,acc0_14=0,acc0_15=0;
 for(int c=0;c<K/16;c++){
  uint4 w0=W[c*M+0*MR+t];
  XQ const uint* xs=(XQ const uint*)X;
  acc0_0=qcom_dot8_acc(w0.x,xs[(0*(K/16)+c)*4+0],acc0_0);
  acc0_1=qcom_dot8_acc(w0.x,xs[(1*(K/16)+c)*4+0],acc0_1);
  acc0_2=qcom_dot8_acc(w0.x,xs[(2*(K/16)+c)*4+0],acc0_2);
  acc0_3=qcom_dot8_acc(w0.x,xs[(3*(K/16)+c)*4+0],acc0_3);
  acc0_4=qcom_dot8_acc(w0.x,xs[(4*(K/16)+c)*4+0],acc0_4);
  acc0_5=qcom_dot8_acc(w0.x,xs[(5*(K/16)+c)*4+0],acc0_5);
  acc0_6=qcom_dot8_acc(w0.x,xs[(6*(K/16)+c)*4+0],acc0_6);
  acc0_7=qcom_dot8_acc(w0.x,xs[(7*(K/16)+c)*4+0],acc0_7);
  acc0_8=qcom_dot8_acc(w0.x,xs[(8*(K/16)+c)*4+0],acc0_8);
  acc0_9=qcom_dot8_acc(w0.x,xs[(9*(K/16)+c)*4+0],acc0_9);
  acc0_10=qcom_dot8_acc(w0.x,xs[(10*(K/16)+c)*4+0],acc0_10);
  acc0_11=qcom_dot8_acc(w0.x,xs[(11*(K/16)+c)*4+0],acc0_11);
  acc0_12=qcom_dot8_acc(w0.x,xs[(12*(K/16)+c)*4+0],acc0_12);
  acc0_13=qcom_dot8_acc(w0.x,xs[(13*(K/16)+c)*4+0],acc0_13);
  acc0_14=qcom_dot8_acc(w0.x,xs[(14*(K/16)+c)*4+0],acc0_14);
  acc0_15=qcom_dot8_acc(w0.x,xs[(15*(K/16)+c)*4+0],acc0_15);
  acc0_0=qcom_dot8_acc(w0.y,xs[(0*(K/16)+c)*4+1],acc0_0);
  acc0_1=qcom_dot8_acc(w0.y,xs[(1*(K/16)+c)*4+1],acc0_1);
  acc0_2=qcom_dot8_acc(w0.y,xs[(2*(K/16)+c)*4+1],acc0_2);
  acc0_3=qcom_dot8_acc(w0.y,xs[(3*(K/16)+c)*4+1],acc0_3);
  acc0_4=qcom_dot8_acc(w0.y,xs[(4*(K/16)+c)*4+1],acc0_4);
  acc0_5=qcom_dot8_acc(w0.y,xs[(5*(K/16)+c)*4+1],acc0_5);
  acc0_6=qcom_dot8_acc(w0.y,xs[(6*(K/16)+c)*4+1],acc0_6);
  acc0_7=qcom_dot8_acc(w0.y,xs[(7*(K/16)+c)*4+1],acc0_7);
  acc0_8=qcom_dot8_acc(w0.y,xs[(8*(K/16)+c)*4+1],acc0_8);
  acc0_9=qcom_dot8_acc(w0.y,xs[(9*(K/16)+c)*4+1],acc0_9);
  acc0_10=qcom_dot8_acc(w0.y,xs[(10*(K/16)+c)*4+1],acc0_10);
  acc0_11=qcom_dot8_acc(w0.y,xs[(11*(K/16)+c)*4+1],acc0_11);
  acc0_12=qcom_dot8_acc(w0.y,xs[(12*(K/16)+c)*4+1],acc0_12);
  acc0_13=qcom_dot8_acc(w0.y,xs[(13*(K/16)+c)*4+1],acc0_13);
  acc0_14=qcom_dot8_acc(w0.y,xs[(14*(K/16)+c)*4+1],acc0_14);
  acc0_15=qcom_dot8_acc(w0.y,xs[(15*(K/16)+c)*4+1],acc0_15);
  acc0_0=qcom_dot8_acc(w0.z,xs[(0*(K/16)+c)*4+2],acc0_0);
  acc0_1=qcom_dot8_acc(w0.z,xs[(1*(K/16)+c)*4+2],acc0_1);
  acc0_2=qcom_dot8_acc(w0.z,xs[(2*(K/16)+c)*4+2],acc0_2);
  acc0_3=qcom_dot8_acc(w0.z,xs[(3*(K/16)+c)*4+2],acc0_3);
  acc0_4=qcom_dot8_acc(w0.z,xs[(4*(K/16)+c)*4+2],acc0_4);
  acc0_5=qcom_dot8_acc(w0.z,xs[(5*(K/16)+c)*4+2],acc0_5);
  acc0_6=qcom_dot8_acc(w0.z,xs[(6*(K/16)+c)*4+2],acc0_6);
  acc0_7=qcom_dot8_acc(w0.z,xs[(7*(K/16)+c)*4+2],acc0_7);
  acc0_8=qcom_dot8_acc(w0.z,xs[(8*(K/16)+c)*4+2],acc0_8);
  acc0_9=qcom_dot8_acc(w0.z,xs[(9*(K/16)+c)*4+2],acc0_9);
  acc0_10=qcom_dot8_acc(w0.z,xs[(10*(K/16)+c)*4+2],acc0_10);
  acc0_11=qcom_dot8_acc(w0.z,xs[(11*(K/16)+c)*4+2],acc0_11);
  acc0_12=qcom_dot8_acc(w0.z,xs[(12*(K/16)+c)*4+2],acc0_12);
  acc0_13=qcom_dot8_acc(w0.z,xs[(13*(K/16)+c)*4+2],acc0_13);
  acc0_14=qcom_dot8_acc(w0.z,xs[(14*(K/16)+c)*4+2],acc0_14);
  acc0_15=qcom_dot8_acc(w0.z,xs[(15*(K/16)+c)*4+2],acc0_15);
  acc0_0=qcom_dot8_acc(w0.w,xs[(0*(K/16)+c)*4+3],acc0_0);
  acc0_1=qcom_dot8_acc(w0.w,xs[(1*(K/16)+c)*4+3],acc0_1);
  acc0_2=qcom_dot8_acc(w0.w,xs[(2*(K/16)+c)*4+3],acc0_2);
  acc0_3=qcom_dot8_acc(w0.w,xs[(3*(K/16)+c)*4+3],acc0_3);
  acc0_4=qcom_dot8_acc(w0.w,xs[(4*(K/16)+c)*4+3],acc0_4);
  acc0_5=qcom_dot8_acc(w0.w,xs[(5*(K/16)+c)*4+3],acc0_5);
  acc0_6=qcom_dot8_acc(w0.w,xs[(6*(K/16)+c)*4+3],acc0_6);
  acc0_7=qcom_dot8_acc(w0.w,xs[(7*(K/16)+c)*4+3],acc0_7);
  acc0_8=qcom_dot8_acc(w0.w,xs[(8*(K/16)+c)*4+3],acc0_8);
  acc0_9=qcom_dot8_acc(w0.w,xs[(9*(K/16)+c)*4+3],acc0_9);
  acc0_10=qcom_dot8_acc(w0.w,xs[(10*(K/16)+c)*4+3],acc0_10);
  acc0_11=qcom_dot8_acc(w0.w,xs[(11*(K/16)+c)*4+3],acc0_11);
  acc0_12=qcom_dot8_acc(w0.w,xs[(12*(K/16)+c)*4+3],acc0_12);
  acc0_13=qcom_dot8_acc(w0.w,xs[(13*(K/16)+c)*4+3],acc0_13);
  acc0_14=qcom_dot8_acc(w0.w,xs[(14*(K/16)+c)*4+3],acc0_14);
  acc0_15=qcom_dot8_acc(w0.w,xs[(15*(K/16)+c)*4+3],acc0_15);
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
}
__kernel void empty(__global float* y){}
__kernel void stream(__global const uint4* restrict W, __global uint* restrict Y, int C){ const int t=get_global_id(0),T=get_global_size(0); uint4 s=(uint4)0; for(int c=0;c<C;c++) s^=W[c*T+t]; Y[t]=s.x^s.y^s.z^s.w; }
