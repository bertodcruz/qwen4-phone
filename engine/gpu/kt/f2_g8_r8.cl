#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_qcom_dot_product8 : enable
#define MR (M/8)
#define NGR (N/8)
__kernel __attribute__((reqd_work_group_size(WGS,1,1))) void gemm(__global const uint4* restrict W, __global const uint4* restrict X, __global const half2* restrict DM, __global float* restrict Y, __global const float2* restrict XD){
 const int ng=get_global_id(0)%NGR, t=get_global_id(0)/NGR; X+=ng*8*(K/64)*4; XD+=ng*8*(K/64); Y+=ng*8*M;
 float f0_0=0.f,f0_1=0.f,f0_2=0.f,f0_3=0.f,f0_4=0.f,f0_5=0.f,f0_6=0.f,f0_7=0.f;
 float f1_0=0.f,f1_1=0.f,f1_2=0.f,f1_3=0.f,f1_4=0.f,f1_5=0.f,f1_6=0.f,f1_7=0.f;
 float f2_0=0.f,f2_1=0.f,f2_2=0.f,f2_3=0.f,f2_4=0.f,f2_5=0.f,f2_6=0.f,f2_7=0.f;
 float f3_0=0.f,f3_1=0.f,f3_2=0.f,f3_3=0.f,f3_4=0.f,f3_5=0.f,f3_6=0.f,f3_7=0.f;
 float f4_0=0.f,f4_1=0.f,f4_2=0.f,f4_3=0.f,f4_4=0.f,f4_5=0.f,f4_6=0.f,f4_7=0.f;
 float f5_0=0.f,f5_1=0.f,f5_2=0.f,f5_3=0.f,f5_4=0.f,f5_5=0.f,f5_6=0.f,f5_7=0.f;
 float f6_0=0.f,f6_1=0.f,f6_2=0.f,f6_3=0.f,f6_4=0.f,f6_5=0.f,f6_6=0.f,f6_7=0.f;
 float f7_0=0.f,f7_1=0.f,f7_2=0.f,f7_3=0.f,f7_4=0.f,f7_5=0.f,f7_6=0.f,f7_7=0.f;
 for(int b=0;b<K/64;b++){
  uint4 v0_0=W[(b*M+0*MR+t)*2];
  uint4 v0_1=W[(b*M+0*MR+t)*2+1];
  uint4 v1_0=W[(b*M+1*MR+t)*2];
  uint4 v1_1=W[(b*M+1*MR+t)*2+1];
  uint4 v2_0=W[(b*M+2*MR+t)*2];
  uint4 v2_1=W[(b*M+2*MR+t)*2+1];
  uint4 v3_0=W[(b*M+3*MR+t)*2];
  uint4 v3_1=W[(b*M+3*MR+t)*2+1];
  uint4 v4_0=W[(b*M+4*MR+t)*2];
  uint4 v4_1=W[(b*M+4*MR+t)*2+1];
  uint4 v5_0=W[(b*M+5*MR+t)*2];
  uint4 v5_1=W[(b*M+5*MR+t)*2+1];
  uint4 v6_0=W[(b*M+6*MR+t)*2];
  uint4 v6_1=W[(b*M+6*MR+t)*2+1];
  uint4 v7_0=W[(b*M+7*MR+t)*2];
  uint4 v7_1=W[(b*M+7*MR+t)*2+1];
  int a0_0=0,a0_1=0,a0_2=0,a0_3=0,a0_4=0,a0_5=0,a0_6=0,a0_7=0;
  int a1_0=0,a1_1=0,a1_2=0,a1_3=0,a1_4=0,a1_5=0,a1_6=0,a1_7=0;
  int a2_0=0,a2_1=0,a2_2=0,a2_3=0,a2_4=0,a2_5=0,a2_6=0,a2_7=0;
  int a3_0=0,a3_1=0,a3_2=0,a3_3=0,a3_4=0,a3_5=0,a3_6=0,a3_7=0;
  int a4_0=0,a4_1=0,a4_2=0,a4_3=0,a4_4=0,a4_5=0,a4_6=0,a4_7=0;
  int a5_0=0,a5_1=0,a5_2=0,a5_3=0,a5_4=0,a5_5=0,a5_6=0,a5_7=0;
  int a6_0=0,a6_1=0,a6_2=0,a6_3=0,a6_4=0,a6_5=0,a6_6=0,a6_7=0;
  int a7_0=0,a7_1=0,a7_2=0,a7_3=0,a7_4=0,a7_5=0,a7_6=0,a7_7=0;
  {
  uint4 x0=X[(0*(K/64)+b)*4+0];
  uint4 x1=X[(1*(K/64)+b)*4+0];
  uint4 x2=X[(2*(K/64)+b)*4+0];
  uint4 x3=X[(3*(K/64)+b)*4+0];
  uint4 x4=X[(4*(K/64)+b)*4+0];
  uint4 x5=X[(5*(K/64)+b)*4+0];
  uint4 x6=X[(6*(K/64)+b)*4+0];
  uint4 x7=X[(7*(K/64)+b)*4+0];
  { uint4 q=v0_0&(uint4)0x0F0F0F0Fu;
    a0_0=qcom_dot8_acc(x0.x,q.x,a0_0); a0_0=qcom_dot8_acc(x0.y,q.y,a0_0); a0_0=qcom_dot8_acc(x0.z,q.z,a0_0); a0_0=qcom_dot8_acc(x0.w,q.w,a0_0);
    a0_1=qcom_dot8_acc(x1.x,q.x,a0_1); a0_1=qcom_dot8_acc(x1.y,q.y,a0_1); a0_1=qcom_dot8_acc(x1.z,q.z,a0_1); a0_1=qcom_dot8_acc(x1.w,q.w,a0_1);
    a0_2=qcom_dot8_acc(x2.x,q.x,a0_2); a0_2=qcom_dot8_acc(x2.y,q.y,a0_2); a0_2=qcom_dot8_acc(x2.z,q.z,a0_2); a0_2=qcom_dot8_acc(x2.w,q.w,a0_2);
    a0_3=qcom_dot8_acc(x3.x,q.x,a0_3); a0_3=qcom_dot8_acc(x3.y,q.y,a0_3); a0_3=qcom_dot8_acc(x3.z,q.z,a0_3); a0_3=qcom_dot8_acc(x3.w,q.w,a0_3);
    a0_4=qcom_dot8_acc(x4.x,q.x,a0_4); a0_4=qcom_dot8_acc(x4.y,q.y,a0_4); a0_4=qcom_dot8_acc(x4.z,q.z,a0_4); a0_4=qcom_dot8_acc(x4.w,q.w,a0_4);
    a0_5=qcom_dot8_acc(x5.x,q.x,a0_5); a0_5=qcom_dot8_acc(x5.y,q.y,a0_5); a0_5=qcom_dot8_acc(x5.z,q.z,a0_5); a0_5=qcom_dot8_acc(x5.w,q.w,a0_5);
    a0_6=qcom_dot8_acc(x6.x,q.x,a0_6); a0_6=qcom_dot8_acc(x6.y,q.y,a0_6); a0_6=qcom_dot8_acc(x6.z,q.z,a0_6); a0_6=qcom_dot8_acc(x6.w,q.w,a0_6);
    a0_7=qcom_dot8_acc(x7.x,q.x,a0_7); a0_7=qcom_dot8_acc(x7.y,q.y,a0_7); a0_7=qcom_dot8_acc(x7.z,q.z,a0_7); a0_7=qcom_dot8_acc(x7.w,q.w,a0_7);
  }
  { uint4 q=v1_0&(uint4)0x0F0F0F0Fu;
    a1_0=qcom_dot8_acc(x0.x,q.x,a1_0); a1_0=qcom_dot8_acc(x0.y,q.y,a1_0); a1_0=qcom_dot8_acc(x0.z,q.z,a1_0); a1_0=qcom_dot8_acc(x0.w,q.w,a1_0);
    a1_1=qcom_dot8_acc(x1.x,q.x,a1_1); a1_1=qcom_dot8_acc(x1.y,q.y,a1_1); a1_1=qcom_dot8_acc(x1.z,q.z,a1_1); a1_1=qcom_dot8_acc(x1.w,q.w,a1_1);
    a1_2=qcom_dot8_acc(x2.x,q.x,a1_2); a1_2=qcom_dot8_acc(x2.y,q.y,a1_2); a1_2=qcom_dot8_acc(x2.z,q.z,a1_2); a1_2=qcom_dot8_acc(x2.w,q.w,a1_2);
    a1_3=qcom_dot8_acc(x3.x,q.x,a1_3); a1_3=qcom_dot8_acc(x3.y,q.y,a1_3); a1_3=qcom_dot8_acc(x3.z,q.z,a1_3); a1_3=qcom_dot8_acc(x3.w,q.w,a1_3);
    a1_4=qcom_dot8_acc(x4.x,q.x,a1_4); a1_4=qcom_dot8_acc(x4.y,q.y,a1_4); a1_4=qcom_dot8_acc(x4.z,q.z,a1_4); a1_4=qcom_dot8_acc(x4.w,q.w,a1_4);
    a1_5=qcom_dot8_acc(x5.x,q.x,a1_5); a1_5=qcom_dot8_acc(x5.y,q.y,a1_5); a1_5=qcom_dot8_acc(x5.z,q.z,a1_5); a1_5=qcom_dot8_acc(x5.w,q.w,a1_5);
    a1_6=qcom_dot8_acc(x6.x,q.x,a1_6); a1_6=qcom_dot8_acc(x6.y,q.y,a1_6); a1_6=qcom_dot8_acc(x6.z,q.z,a1_6); a1_6=qcom_dot8_acc(x6.w,q.w,a1_6);
    a1_7=qcom_dot8_acc(x7.x,q.x,a1_7); a1_7=qcom_dot8_acc(x7.y,q.y,a1_7); a1_7=qcom_dot8_acc(x7.z,q.z,a1_7); a1_7=qcom_dot8_acc(x7.w,q.w,a1_7);
  }
  { uint4 q=v2_0&(uint4)0x0F0F0F0Fu;
    a2_0=qcom_dot8_acc(x0.x,q.x,a2_0); a2_0=qcom_dot8_acc(x0.y,q.y,a2_0); a2_0=qcom_dot8_acc(x0.z,q.z,a2_0); a2_0=qcom_dot8_acc(x0.w,q.w,a2_0);
    a2_1=qcom_dot8_acc(x1.x,q.x,a2_1); a2_1=qcom_dot8_acc(x1.y,q.y,a2_1); a2_1=qcom_dot8_acc(x1.z,q.z,a2_1); a2_1=qcom_dot8_acc(x1.w,q.w,a2_1);
    a2_2=qcom_dot8_acc(x2.x,q.x,a2_2); a2_2=qcom_dot8_acc(x2.y,q.y,a2_2); a2_2=qcom_dot8_acc(x2.z,q.z,a2_2); a2_2=qcom_dot8_acc(x2.w,q.w,a2_2);
    a2_3=qcom_dot8_acc(x3.x,q.x,a2_3); a2_3=qcom_dot8_acc(x3.y,q.y,a2_3); a2_3=qcom_dot8_acc(x3.z,q.z,a2_3); a2_3=qcom_dot8_acc(x3.w,q.w,a2_3);
    a2_4=qcom_dot8_acc(x4.x,q.x,a2_4); a2_4=qcom_dot8_acc(x4.y,q.y,a2_4); a2_4=qcom_dot8_acc(x4.z,q.z,a2_4); a2_4=qcom_dot8_acc(x4.w,q.w,a2_4);
    a2_5=qcom_dot8_acc(x5.x,q.x,a2_5); a2_5=qcom_dot8_acc(x5.y,q.y,a2_5); a2_5=qcom_dot8_acc(x5.z,q.z,a2_5); a2_5=qcom_dot8_acc(x5.w,q.w,a2_5);
    a2_6=qcom_dot8_acc(x6.x,q.x,a2_6); a2_6=qcom_dot8_acc(x6.y,q.y,a2_6); a2_6=qcom_dot8_acc(x6.z,q.z,a2_6); a2_6=qcom_dot8_acc(x6.w,q.w,a2_6);
    a2_7=qcom_dot8_acc(x7.x,q.x,a2_7); a2_7=qcom_dot8_acc(x7.y,q.y,a2_7); a2_7=qcom_dot8_acc(x7.z,q.z,a2_7); a2_7=qcom_dot8_acc(x7.w,q.w,a2_7);
  }
  { uint4 q=v3_0&(uint4)0x0F0F0F0Fu;
    a3_0=qcom_dot8_acc(x0.x,q.x,a3_0); a3_0=qcom_dot8_acc(x0.y,q.y,a3_0); a3_0=qcom_dot8_acc(x0.z,q.z,a3_0); a3_0=qcom_dot8_acc(x0.w,q.w,a3_0);
    a3_1=qcom_dot8_acc(x1.x,q.x,a3_1); a3_1=qcom_dot8_acc(x1.y,q.y,a3_1); a3_1=qcom_dot8_acc(x1.z,q.z,a3_1); a3_1=qcom_dot8_acc(x1.w,q.w,a3_1);
    a3_2=qcom_dot8_acc(x2.x,q.x,a3_2); a3_2=qcom_dot8_acc(x2.y,q.y,a3_2); a3_2=qcom_dot8_acc(x2.z,q.z,a3_2); a3_2=qcom_dot8_acc(x2.w,q.w,a3_2);
    a3_3=qcom_dot8_acc(x3.x,q.x,a3_3); a3_3=qcom_dot8_acc(x3.y,q.y,a3_3); a3_3=qcom_dot8_acc(x3.z,q.z,a3_3); a3_3=qcom_dot8_acc(x3.w,q.w,a3_3);
    a3_4=qcom_dot8_acc(x4.x,q.x,a3_4); a3_4=qcom_dot8_acc(x4.y,q.y,a3_4); a3_4=qcom_dot8_acc(x4.z,q.z,a3_4); a3_4=qcom_dot8_acc(x4.w,q.w,a3_4);
    a3_5=qcom_dot8_acc(x5.x,q.x,a3_5); a3_5=qcom_dot8_acc(x5.y,q.y,a3_5); a3_5=qcom_dot8_acc(x5.z,q.z,a3_5); a3_5=qcom_dot8_acc(x5.w,q.w,a3_5);
    a3_6=qcom_dot8_acc(x6.x,q.x,a3_6); a3_6=qcom_dot8_acc(x6.y,q.y,a3_6); a3_6=qcom_dot8_acc(x6.z,q.z,a3_6); a3_6=qcom_dot8_acc(x6.w,q.w,a3_6);
    a3_7=qcom_dot8_acc(x7.x,q.x,a3_7); a3_7=qcom_dot8_acc(x7.y,q.y,a3_7); a3_7=qcom_dot8_acc(x7.z,q.z,a3_7); a3_7=qcom_dot8_acc(x7.w,q.w,a3_7);
  }
  { uint4 q=v4_0&(uint4)0x0F0F0F0Fu;
    a4_0=qcom_dot8_acc(x0.x,q.x,a4_0); a4_0=qcom_dot8_acc(x0.y,q.y,a4_0); a4_0=qcom_dot8_acc(x0.z,q.z,a4_0); a4_0=qcom_dot8_acc(x0.w,q.w,a4_0);
    a4_1=qcom_dot8_acc(x1.x,q.x,a4_1); a4_1=qcom_dot8_acc(x1.y,q.y,a4_1); a4_1=qcom_dot8_acc(x1.z,q.z,a4_1); a4_1=qcom_dot8_acc(x1.w,q.w,a4_1);
    a4_2=qcom_dot8_acc(x2.x,q.x,a4_2); a4_2=qcom_dot8_acc(x2.y,q.y,a4_2); a4_2=qcom_dot8_acc(x2.z,q.z,a4_2); a4_2=qcom_dot8_acc(x2.w,q.w,a4_2);
    a4_3=qcom_dot8_acc(x3.x,q.x,a4_3); a4_3=qcom_dot8_acc(x3.y,q.y,a4_3); a4_3=qcom_dot8_acc(x3.z,q.z,a4_3); a4_3=qcom_dot8_acc(x3.w,q.w,a4_3);
    a4_4=qcom_dot8_acc(x4.x,q.x,a4_4); a4_4=qcom_dot8_acc(x4.y,q.y,a4_4); a4_4=qcom_dot8_acc(x4.z,q.z,a4_4); a4_4=qcom_dot8_acc(x4.w,q.w,a4_4);
    a4_5=qcom_dot8_acc(x5.x,q.x,a4_5); a4_5=qcom_dot8_acc(x5.y,q.y,a4_5); a4_5=qcom_dot8_acc(x5.z,q.z,a4_5); a4_5=qcom_dot8_acc(x5.w,q.w,a4_5);
    a4_6=qcom_dot8_acc(x6.x,q.x,a4_6); a4_6=qcom_dot8_acc(x6.y,q.y,a4_6); a4_6=qcom_dot8_acc(x6.z,q.z,a4_6); a4_6=qcom_dot8_acc(x6.w,q.w,a4_6);
    a4_7=qcom_dot8_acc(x7.x,q.x,a4_7); a4_7=qcom_dot8_acc(x7.y,q.y,a4_7); a4_7=qcom_dot8_acc(x7.z,q.z,a4_7); a4_7=qcom_dot8_acc(x7.w,q.w,a4_7);
  }
  { uint4 q=v5_0&(uint4)0x0F0F0F0Fu;
    a5_0=qcom_dot8_acc(x0.x,q.x,a5_0); a5_0=qcom_dot8_acc(x0.y,q.y,a5_0); a5_0=qcom_dot8_acc(x0.z,q.z,a5_0); a5_0=qcom_dot8_acc(x0.w,q.w,a5_0);
    a5_1=qcom_dot8_acc(x1.x,q.x,a5_1); a5_1=qcom_dot8_acc(x1.y,q.y,a5_1); a5_1=qcom_dot8_acc(x1.z,q.z,a5_1); a5_1=qcom_dot8_acc(x1.w,q.w,a5_1);
    a5_2=qcom_dot8_acc(x2.x,q.x,a5_2); a5_2=qcom_dot8_acc(x2.y,q.y,a5_2); a5_2=qcom_dot8_acc(x2.z,q.z,a5_2); a5_2=qcom_dot8_acc(x2.w,q.w,a5_2);
    a5_3=qcom_dot8_acc(x3.x,q.x,a5_3); a5_3=qcom_dot8_acc(x3.y,q.y,a5_3); a5_3=qcom_dot8_acc(x3.z,q.z,a5_3); a5_3=qcom_dot8_acc(x3.w,q.w,a5_3);
    a5_4=qcom_dot8_acc(x4.x,q.x,a5_4); a5_4=qcom_dot8_acc(x4.y,q.y,a5_4); a5_4=qcom_dot8_acc(x4.z,q.z,a5_4); a5_4=qcom_dot8_acc(x4.w,q.w,a5_4);
    a5_5=qcom_dot8_acc(x5.x,q.x,a5_5); a5_5=qcom_dot8_acc(x5.y,q.y,a5_5); a5_5=qcom_dot8_acc(x5.z,q.z,a5_5); a5_5=qcom_dot8_acc(x5.w,q.w,a5_5);
    a5_6=qcom_dot8_acc(x6.x,q.x,a5_6); a5_6=qcom_dot8_acc(x6.y,q.y,a5_6); a5_6=qcom_dot8_acc(x6.z,q.z,a5_6); a5_6=qcom_dot8_acc(x6.w,q.w,a5_6);
    a5_7=qcom_dot8_acc(x7.x,q.x,a5_7); a5_7=qcom_dot8_acc(x7.y,q.y,a5_7); a5_7=qcom_dot8_acc(x7.z,q.z,a5_7); a5_7=qcom_dot8_acc(x7.w,q.w,a5_7);
  }
  { uint4 q=v6_0&(uint4)0x0F0F0F0Fu;
    a6_0=qcom_dot8_acc(x0.x,q.x,a6_0); a6_0=qcom_dot8_acc(x0.y,q.y,a6_0); a6_0=qcom_dot8_acc(x0.z,q.z,a6_0); a6_0=qcom_dot8_acc(x0.w,q.w,a6_0);
    a6_1=qcom_dot8_acc(x1.x,q.x,a6_1); a6_1=qcom_dot8_acc(x1.y,q.y,a6_1); a6_1=qcom_dot8_acc(x1.z,q.z,a6_1); a6_1=qcom_dot8_acc(x1.w,q.w,a6_1);
    a6_2=qcom_dot8_acc(x2.x,q.x,a6_2); a6_2=qcom_dot8_acc(x2.y,q.y,a6_2); a6_2=qcom_dot8_acc(x2.z,q.z,a6_2); a6_2=qcom_dot8_acc(x2.w,q.w,a6_2);
    a6_3=qcom_dot8_acc(x3.x,q.x,a6_3); a6_3=qcom_dot8_acc(x3.y,q.y,a6_3); a6_3=qcom_dot8_acc(x3.z,q.z,a6_3); a6_3=qcom_dot8_acc(x3.w,q.w,a6_3);
    a6_4=qcom_dot8_acc(x4.x,q.x,a6_4); a6_4=qcom_dot8_acc(x4.y,q.y,a6_4); a6_4=qcom_dot8_acc(x4.z,q.z,a6_4); a6_4=qcom_dot8_acc(x4.w,q.w,a6_4);
    a6_5=qcom_dot8_acc(x5.x,q.x,a6_5); a6_5=qcom_dot8_acc(x5.y,q.y,a6_5); a6_5=qcom_dot8_acc(x5.z,q.z,a6_5); a6_5=qcom_dot8_acc(x5.w,q.w,a6_5);
    a6_6=qcom_dot8_acc(x6.x,q.x,a6_6); a6_6=qcom_dot8_acc(x6.y,q.y,a6_6); a6_6=qcom_dot8_acc(x6.z,q.z,a6_6); a6_6=qcom_dot8_acc(x6.w,q.w,a6_6);
    a6_7=qcom_dot8_acc(x7.x,q.x,a6_7); a6_7=qcom_dot8_acc(x7.y,q.y,a6_7); a6_7=qcom_dot8_acc(x7.z,q.z,a6_7); a6_7=qcom_dot8_acc(x7.w,q.w,a6_7);
  }
  { uint4 q=v7_0&(uint4)0x0F0F0F0Fu;
    a7_0=qcom_dot8_acc(x0.x,q.x,a7_0); a7_0=qcom_dot8_acc(x0.y,q.y,a7_0); a7_0=qcom_dot8_acc(x0.z,q.z,a7_0); a7_0=qcom_dot8_acc(x0.w,q.w,a7_0);
    a7_1=qcom_dot8_acc(x1.x,q.x,a7_1); a7_1=qcom_dot8_acc(x1.y,q.y,a7_1); a7_1=qcom_dot8_acc(x1.z,q.z,a7_1); a7_1=qcom_dot8_acc(x1.w,q.w,a7_1);
    a7_2=qcom_dot8_acc(x2.x,q.x,a7_2); a7_2=qcom_dot8_acc(x2.y,q.y,a7_2); a7_2=qcom_dot8_acc(x2.z,q.z,a7_2); a7_2=qcom_dot8_acc(x2.w,q.w,a7_2);
    a7_3=qcom_dot8_acc(x3.x,q.x,a7_3); a7_3=qcom_dot8_acc(x3.y,q.y,a7_3); a7_3=qcom_dot8_acc(x3.z,q.z,a7_3); a7_3=qcom_dot8_acc(x3.w,q.w,a7_3);
    a7_4=qcom_dot8_acc(x4.x,q.x,a7_4); a7_4=qcom_dot8_acc(x4.y,q.y,a7_4); a7_4=qcom_dot8_acc(x4.z,q.z,a7_4); a7_4=qcom_dot8_acc(x4.w,q.w,a7_4);
    a7_5=qcom_dot8_acc(x5.x,q.x,a7_5); a7_5=qcom_dot8_acc(x5.y,q.y,a7_5); a7_5=qcom_dot8_acc(x5.z,q.z,a7_5); a7_5=qcom_dot8_acc(x5.w,q.w,a7_5);
    a7_6=qcom_dot8_acc(x6.x,q.x,a7_6); a7_6=qcom_dot8_acc(x6.y,q.y,a7_6); a7_6=qcom_dot8_acc(x6.z,q.z,a7_6); a7_6=qcom_dot8_acc(x6.w,q.w,a7_6);
    a7_7=qcom_dot8_acc(x7.x,q.x,a7_7); a7_7=qcom_dot8_acc(x7.y,q.y,a7_7); a7_7=qcom_dot8_acc(x7.z,q.z,a7_7); a7_7=qcom_dot8_acc(x7.w,q.w,a7_7);
  }
  }
  {
  uint4 x0=X[(0*(K/64)+b)*4+1];
  uint4 x1=X[(1*(K/64)+b)*4+1];
  uint4 x2=X[(2*(K/64)+b)*4+1];
  uint4 x3=X[(3*(K/64)+b)*4+1];
  uint4 x4=X[(4*(K/64)+b)*4+1];
  uint4 x5=X[(5*(K/64)+b)*4+1];
  uint4 x6=X[(6*(K/64)+b)*4+1];
  uint4 x7=X[(7*(K/64)+b)*4+1];
  { uint4 q=(v0_0>>4)&(uint4)0x0F0F0F0Fu;
    a0_0=qcom_dot8_acc(x0.x,q.x,a0_0); a0_0=qcom_dot8_acc(x0.y,q.y,a0_0); a0_0=qcom_dot8_acc(x0.z,q.z,a0_0); a0_0=qcom_dot8_acc(x0.w,q.w,a0_0);
    a0_1=qcom_dot8_acc(x1.x,q.x,a0_1); a0_1=qcom_dot8_acc(x1.y,q.y,a0_1); a0_1=qcom_dot8_acc(x1.z,q.z,a0_1); a0_1=qcom_dot8_acc(x1.w,q.w,a0_1);
    a0_2=qcom_dot8_acc(x2.x,q.x,a0_2); a0_2=qcom_dot8_acc(x2.y,q.y,a0_2); a0_2=qcom_dot8_acc(x2.z,q.z,a0_2); a0_2=qcom_dot8_acc(x2.w,q.w,a0_2);
    a0_3=qcom_dot8_acc(x3.x,q.x,a0_3); a0_3=qcom_dot8_acc(x3.y,q.y,a0_3); a0_3=qcom_dot8_acc(x3.z,q.z,a0_3); a0_3=qcom_dot8_acc(x3.w,q.w,a0_3);
    a0_4=qcom_dot8_acc(x4.x,q.x,a0_4); a0_4=qcom_dot8_acc(x4.y,q.y,a0_4); a0_4=qcom_dot8_acc(x4.z,q.z,a0_4); a0_4=qcom_dot8_acc(x4.w,q.w,a0_4);
    a0_5=qcom_dot8_acc(x5.x,q.x,a0_5); a0_5=qcom_dot8_acc(x5.y,q.y,a0_5); a0_5=qcom_dot8_acc(x5.z,q.z,a0_5); a0_5=qcom_dot8_acc(x5.w,q.w,a0_5);
    a0_6=qcom_dot8_acc(x6.x,q.x,a0_6); a0_6=qcom_dot8_acc(x6.y,q.y,a0_6); a0_6=qcom_dot8_acc(x6.z,q.z,a0_6); a0_6=qcom_dot8_acc(x6.w,q.w,a0_6);
    a0_7=qcom_dot8_acc(x7.x,q.x,a0_7); a0_7=qcom_dot8_acc(x7.y,q.y,a0_7); a0_7=qcom_dot8_acc(x7.z,q.z,a0_7); a0_7=qcom_dot8_acc(x7.w,q.w,a0_7);
  }
  { uint4 q=(v1_0>>4)&(uint4)0x0F0F0F0Fu;
    a1_0=qcom_dot8_acc(x0.x,q.x,a1_0); a1_0=qcom_dot8_acc(x0.y,q.y,a1_0); a1_0=qcom_dot8_acc(x0.z,q.z,a1_0); a1_0=qcom_dot8_acc(x0.w,q.w,a1_0);
    a1_1=qcom_dot8_acc(x1.x,q.x,a1_1); a1_1=qcom_dot8_acc(x1.y,q.y,a1_1); a1_1=qcom_dot8_acc(x1.z,q.z,a1_1); a1_1=qcom_dot8_acc(x1.w,q.w,a1_1);
    a1_2=qcom_dot8_acc(x2.x,q.x,a1_2); a1_2=qcom_dot8_acc(x2.y,q.y,a1_2); a1_2=qcom_dot8_acc(x2.z,q.z,a1_2); a1_2=qcom_dot8_acc(x2.w,q.w,a1_2);
    a1_3=qcom_dot8_acc(x3.x,q.x,a1_3); a1_3=qcom_dot8_acc(x3.y,q.y,a1_3); a1_3=qcom_dot8_acc(x3.z,q.z,a1_3); a1_3=qcom_dot8_acc(x3.w,q.w,a1_3);
    a1_4=qcom_dot8_acc(x4.x,q.x,a1_4); a1_4=qcom_dot8_acc(x4.y,q.y,a1_4); a1_4=qcom_dot8_acc(x4.z,q.z,a1_4); a1_4=qcom_dot8_acc(x4.w,q.w,a1_4);
    a1_5=qcom_dot8_acc(x5.x,q.x,a1_5); a1_5=qcom_dot8_acc(x5.y,q.y,a1_5); a1_5=qcom_dot8_acc(x5.z,q.z,a1_5); a1_5=qcom_dot8_acc(x5.w,q.w,a1_5);
    a1_6=qcom_dot8_acc(x6.x,q.x,a1_6); a1_6=qcom_dot8_acc(x6.y,q.y,a1_6); a1_6=qcom_dot8_acc(x6.z,q.z,a1_6); a1_6=qcom_dot8_acc(x6.w,q.w,a1_6);
    a1_7=qcom_dot8_acc(x7.x,q.x,a1_7); a1_7=qcom_dot8_acc(x7.y,q.y,a1_7); a1_7=qcom_dot8_acc(x7.z,q.z,a1_7); a1_7=qcom_dot8_acc(x7.w,q.w,a1_7);
  }
  { uint4 q=(v2_0>>4)&(uint4)0x0F0F0F0Fu;
    a2_0=qcom_dot8_acc(x0.x,q.x,a2_0); a2_0=qcom_dot8_acc(x0.y,q.y,a2_0); a2_0=qcom_dot8_acc(x0.z,q.z,a2_0); a2_0=qcom_dot8_acc(x0.w,q.w,a2_0);
    a2_1=qcom_dot8_acc(x1.x,q.x,a2_1); a2_1=qcom_dot8_acc(x1.y,q.y,a2_1); a2_1=qcom_dot8_acc(x1.z,q.z,a2_1); a2_1=qcom_dot8_acc(x1.w,q.w,a2_1);
    a2_2=qcom_dot8_acc(x2.x,q.x,a2_2); a2_2=qcom_dot8_acc(x2.y,q.y,a2_2); a2_2=qcom_dot8_acc(x2.z,q.z,a2_2); a2_2=qcom_dot8_acc(x2.w,q.w,a2_2);
    a2_3=qcom_dot8_acc(x3.x,q.x,a2_3); a2_3=qcom_dot8_acc(x3.y,q.y,a2_3); a2_3=qcom_dot8_acc(x3.z,q.z,a2_3); a2_3=qcom_dot8_acc(x3.w,q.w,a2_3);
    a2_4=qcom_dot8_acc(x4.x,q.x,a2_4); a2_4=qcom_dot8_acc(x4.y,q.y,a2_4); a2_4=qcom_dot8_acc(x4.z,q.z,a2_4); a2_4=qcom_dot8_acc(x4.w,q.w,a2_4);
    a2_5=qcom_dot8_acc(x5.x,q.x,a2_5); a2_5=qcom_dot8_acc(x5.y,q.y,a2_5); a2_5=qcom_dot8_acc(x5.z,q.z,a2_5); a2_5=qcom_dot8_acc(x5.w,q.w,a2_5);
    a2_6=qcom_dot8_acc(x6.x,q.x,a2_6); a2_6=qcom_dot8_acc(x6.y,q.y,a2_6); a2_6=qcom_dot8_acc(x6.z,q.z,a2_6); a2_6=qcom_dot8_acc(x6.w,q.w,a2_6);
    a2_7=qcom_dot8_acc(x7.x,q.x,a2_7); a2_7=qcom_dot8_acc(x7.y,q.y,a2_7); a2_7=qcom_dot8_acc(x7.z,q.z,a2_7); a2_7=qcom_dot8_acc(x7.w,q.w,a2_7);
  }
  { uint4 q=(v3_0>>4)&(uint4)0x0F0F0F0Fu;
    a3_0=qcom_dot8_acc(x0.x,q.x,a3_0); a3_0=qcom_dot8_acc(x0.y,q.y,a3_0); a3_0=qcom_dot8_acc(x0.z,q.z,a3_0); a3_0=qcom_dot8_acc(x0.w,q.w,a3_0);
    a3_1=qcom_dot8_acc(x1.x,q.x,a3_1); a3_1=qcom_dot8_acc(x1.y,q.y,a3_1); a3_1=qcom_dot8_acc(x1.z,q.z,a3_1); a3_1=qcom_dot8_acc(x1.w,q.w,a3_1);
    a3_2=qcom_dot8_acc(x2.x,q.x,a3_2); a3_2=qcom_dot8_acc(x2.y,q.y,a3_2); a3_2=qcom_dot8_acc(x2.z,q.z,a3_2); a3_2=qcom_dot8_acc(x2.w,q.w,a3_2);
    a3_3=qcom_dot8_acc(x3.x,q.x,a3_3); a3_3=qcom_dot8_acc(x3.y,q.y,a3_3); a3_3=qcom_dot8_acc(x3.z,q.z,a3_3); a3_3=qcom_dot8_acc(x3.w,q.w,a3_3);
    a3_4=qcom_dot8_acc(x4.x,q.x,a3_4); a3_4=qcom_dot8_acc(x4.y,q.y,a3_4); a3_4=qcom_dot8_acc(x4.z,q.z,a3_4); a3_4=qcom_dot8_acc(x4.w,q.w,a3_4);
    a3_5=qcom_dot8_acc(x5.x,q.x,a3_5); a3_5=qcom_dot8_acc(x5.y,q.y,a3_5); a3_5=qcom_dot8_acc(x5.z,q.z,a3_5); a3_5=qcom_dot8_acc(x5.w,q.w,a3_5);
    a3_6=qcom_dot8_acc(x6.x,q.x,a3_6); a3_6=qcom_dot8_acc(x6.y,q.y,a3_6); a3_6=qcom_dot8_acc(x6.z,q.z,a3_6); a3_6=qcom_dot8_acc(x6.w,q.w,a3_6);
    a3_7=qcom_dot8_acc(x7.x,q.x,a3_7); a3_7=qcom_dot8_acc(x7.y,q.y,a3_7); a3_7=qcom_dot8_acc(x7.z,q.z,a3_7); a3_7=qcom_dot8_acc(x7.w,q.w,a3_7);
  }
  { uint4 q=(v4_0>>4)&(uint4)0x0F0F0F0Fu;
    a4_0=qcom_dot8_acc(x0.x,q.x,a4_0); a4_0=qcom_dot8_acc(x0.y,q.y,a4_0); a4_0=qcom_dot8_acc(x0.z,q.z,a4_0); a4_0=qcom_dot8_acc(x0.w,q.w,a4_0);
    a4_1=qcom_dot8_acc(x1.x,q.x,a4_1); a4_1=qcom_dot8_acc(x1.y,q.y,a4_1); a4_1=qcom_dot8_acc(x1.z,q.z,a4_1); a4_1=qcom_dot8_acc(x1.w,q.w,a4_1);
    a4_2=qcom_dot8_acc(x2.x,q.x,a4_2); a4_2=qcom_dot8_acc(x2.y,q.y,a4_2); a4_2=qcom_dot8_acc(x2.z,q.z,a4_2); a4_2=qcom_dot8_acc(x2.w,q.w,a4_2);
    a4_3=qcom_dot8_acc(x3.x,q.x,a4_3); a4_3=qcom_dot8_acc(x3.y,q.y,a4_3); a4_3=qcom_dot8_acc(x3.z,q.z,a4_3); a4_3=qcom_dot8_acc(x3.w,q.w,a4_3);
    a4_4=qcom_dot8_acc(x4.x,q.x,a4_4); a4_4=qcom_dot8_acc(x4.y,q.y,a4_4); a4_4=qcom_dot8_acc(x4.z,q.z,a4_4); a4_4=qcom_dot8_acc(x4.w,q.w,a4_4);
    a4_5=qcom_dot8_acc(x5.x,q.x,a4_5); a4_5=qcom_dot8_acc(x5.y,q.y,a4_5); a4_5=qcom_dot8_acc(x5.z,q.z,a4_5); a4_5=qcom_dot8_acc(x5.w,q.w,a4_5);
    a4_6=qcom_dot8_acc(x6.x,q.x,a4_6); a4_6=qcom_dot8_acc(x6.y,q.y,a4_6); a4_6=qcom_dot8_acc(x6.z,q.z,a4_6); a4_6=qcom_dot8_acc(x6.w,q.w,a4_6);
    a4_7=qcom_dot8_acc(x7.x,q.x,a4_7); a4_7=qcom_dot8_acc(x7.y,q.y,a4_7); a4_7=qcom_dot8_acc(x7.z,q.z,a4_7); a4_7=qcom_dot8_acc(x7.w,q.w,a4_7);
  }
  { uint4 q=(v5_0>>4)&(uint4)0x0F0F0F0Fu;
    a5_0=qcom_dot8_acc(x0.x,q.x,a5_0); a5_0=qcom_dot8_acc(x0.y,q.y,a5_0); a5_0=qcom_dot8_acc(x0.z,q.z,a5_0); a5_0=qcom_dot8_acc(x0.w,q.w,a5_0);
    a5_1=qcom_dot8_acc(x1.x,q.x,a5_1); a5_1=qcom_dot8_acc(x1.y,q.y,a5_1); a5_1=qcom_dot8_acc(x1.z,q.z,a5_1); a5_1=qcom_dot8_acc(x1.w,q.w,a5_1);
    a5_2=qcom_dot8_acc(x2.x,q.x,a5_2); a5_2=qcom_dot8_acc(x2.y,q.y,a5_2); a5_2=qcom_dot8_acc(x2.z,q.z,a5_2); a5_2=qcom_dot8_acc(x2.w,q.w,a5_2);
    a5_3=qcom_dot8_acc(x3.x,q.x,a5_3); a5_3=qcom_dot8_acc(x3.y,q.y,a5_3); a5_3=qcom_dot8_acc(x3.z,q.z,a5_3); a5_3=qcom_dot8_acc(x3.w,q.w,a5_3);
    a5_4=qcom_dot8_acc(x4.x,q.x,a5_4); a5_4=qcom_dot8_acc(x4.y,q.y,a5_4); a5_4=qcom_dot8_acc(x4.z,q.z,a5_4); a5_4=qcom_dot8_acc(x4.w,q.w,a5_4);
    a5_5=qcom_dot8_acc(x5.x,q.x,a5_5); a5_5=qcom_dot8_acc(x5.y,q.y,a5_5); a5_5=qcom_dot8_acc(x5.z,q.z,a5_5); a5_5=qcom_dot8_acc(x5.w,q.w,a5_5);
    a5_6=qcom_dot8_acc(x6.x,q.x,a5_6); a5_6=qcom_dot8_acc(x6.y,q.y,a5_6); a5_6=qcom_dot8_acc(x6.z,q.z,a5_6); a5_6=qcom_dot8_acc(x6.w,q.w,a5_6);
    a5_7=qcom_dot8_acc(x7.x,q.x,a5_7); a5_7=qcom_dot8_acc(x7.y,q.y,a5_7); a5_7=qcom_dot8_acc(x7.z,q.z,a5_7); a5_7=qcom_dot8_acc(x7.w,q.w,a5_7);
  }
  { uint4 q=(v6_0>>4)&(uint4)0x0F0F0F0Fu;
    a6_0=qcom_dot8_acc(x0.x,q.x,a6_0); a6_0=qcom_dot8_acc(x0.y,q.y,a6_0); a6_0=qcom_dot8_acc(x0.z,q.z,a6_0); a6_0=qcom_dot8_acc(x0.w,q.w,a6_0);
    a6_1=qcom_dot8_acc(x1.x,q.x,a6_1); a6_1=qcom_dot8_acc(x1.y,q.y,a6_1); a6_1=qcom_dot8_acc(x1.z,q.z,a6_1); a6_1=qcom_dot8_acc(x1.w,q.w,a6_1);
    a6_2=qcom_dot8_acc(x2.x,q.x,a6_2); a6_2=qcom_dot8_acc(x2.y,q.y,a6_2); a6_2=qcom_dot8_acc(x2.z,q.z,a6_2); a6_2=qcom_dot8_acc(x2.w,q.w,a6_2);
    a6_3=qcom_dot8_acc(x3.x,q.x,a6_3); a6_3=qcom_dot8_acc(x3.y,q.y,a6_3); a6_3=qcom_dot8_acc(x3.z,q.z,a6_3); a6_3=qcom_dot8_acc(x3.w,q.w,a6_3);
    a6_4=qcom_dot8_acc(x4.x,q.x,a6_4); a6_4=qcom_dot8_acc(x4.y,q.y,a6_4); a6_4=qcom_dot8_acc(x4.z,q.z,a6_4); a6_4=qcom_dot8_acc(x4.w,q.w,a6_4);
    a6_5=qcom_dot8_acc(x5.x,q.x,a6_5); a6_5=qcom_dot8_acc(x5.y,q.y,a6_5); a6_5=qcom_dot8_acc(x5.z,q.z,a6_5); a6_5=qcom_dot8_acc(x5.w,q.w,a6_5);
    a6_6=qcom_dot8_acc(x6.x,q.x,a6_6); a6_6=qcom_dot8_acc(x6.y,q.y,a6_6); a6_6=qcom_dot8_acc(x6.z,q.z,a6_6); a6_6=qcom_dot8_acc(x6.w,q.w,a6_6);
    a6_7=qcom_dot8_acc(x7.x,q.x,a6_7); a6_7=qcom_dot8_acc(x7.y,q.y,a6_7); a6_7=qcom_dot8_acc(x7.z,q.z,a6_7); a6_7=qcom_dot8_acc(x7.w,q.w,a6_7);
  }
  { uint4 q=(v7_0>>4)&(uint4)0x0F0F0F0Fu;
    a7_0=qcom_dot8_acc(x0.x,q.x,a7_0); a7_0=qcom_dot8_acc(x0.y,q.y,a7_0); a7_0=qcom_dot8_acc(x0.z,q.z,a7_0); a7_0=qcom_dot8_acc(x0.w,q.w,a7_0);
    a7_1=qcom_dot8_acc(x1.x,q.x,a7_1); a7_1=qcom_dot8_acc(x1.y,q.y,a7_1); a7_1=qcom_dot8_acc(x1.z,q.z,a7_1); a7_1=qcom_dot8_acc(x1.w,q.w,a7_1);
    a7_2=qcom_dot8_acc(x2.x,q.x,a7_2); a7_2=qcom_dot8_acc(x2.y,q.y,a7_2); a7_2=qcom_dot8_acc(x2.z,q.z,a7_2); a7_2=qcom_dot8_acc(x2.w,q.w,a7_2);
    a7_3=qcom_dot8_acc(x3.x,q.x,a7_3); a7_3=qcom_dot8_acc(x3.y,q.y,a7_3); a7_3=qcom_dot8_acc(x3.z,q.z,a7_3); a7_3=qcom_dot8_acc(x3.w,q.w,a7_3);
    a7_4=qcom_dot8_acc(x4.x,q.x,a7_4); a7_4=qcom_dot8_acc(x4.y,q.y,a7_4); a7_4=qcom_dot8_acc(x4.z,q.z,a7_4); a7_4=qcom_dot8_acc(x4.w,q.w,a7_4);
    a7_5=qcom_dot8_acc(x5.x,q.x,a7_5); a7_5=qcom_dot8_acc(x5.y,q.y,a7_5); a7_5=qcom_dot8_acc(x5.z,q.z,a7_5); a7_5=qcom_dot8_acc(x5.w,q.w,a7_5);
    a7_6=qcom_dot8_acc(x6.x,q.x,a7_6); a7_6=qcom_dot8_acc(x6.y,q.y,a7_6); a7_6=qcom_dot8_acc(x6.z,q.z,a7_6); a7_6=qcom_dot8_acc(x6.w,q.w,a7_6);
    a7_7=qcom_dot8_acc(x7.x,q.x,a7_7); a7_7=qcom_dot8_acc(x7.y,q.y,a7_7); a7_7=qcom_dot8_acc(x7.z,q.z,a7_7); a7_7=qcom_dot8_acc(x7.w,q.w,a7_7);
  }
  }
  {
  uint4 x0=X[(0*(K/64)+b)*4+2];
  uint4 x1=X[(1*(K/64)+b)*4+2];
  uint4 x2=X[(2*(K/64)+b)*4+2];
  uint4 x3=X[(3*(K/64)+b)*4+2];
  uint4 x4=X[(4*(K/64)+b)*4+2];
  uint4 x5=X[(5*(K/64)+b)*4+2];
  uint4 x6=X[(6*(K/64)+b)*4+2];
  uint4 x7=X[(7*(K/64)+b)*4+2];
  { uint4 q=v0_1&(uint4)0x0F0F0F0Fu;
    a0_0=qcom_dot8_acc(x0.x,q.x,a0_0); a0_0=qcom_dot8_acc(x0.y,q.y,a0_0); a0_0=qcom_dot8_acc(x0.z,q.z,a0_0); a0_0=qcom_dot8_acc(x0.w,q.w,a0_0);
    a0_1=qcom_dot8_acc(x1.x,q.x,a0_1); a0_1=qcom_dot8_acc(x1.y,q.y,a0_1); a0_1=qcom_dot8_acc(x1.z,q.z,a0_1); a0_1=qcom_dot8_acc(x1.w,q.w,a0_1);
    a0_2=qcom_dot8_acc(x2.x,q.x,a0_2); a0_2=qcom_dot8_acc(x2.y,q.y,a0_2); a0_2=qcom_dot8_acc(x2.z,q.z,a0_2); a0_2=qcom_dot8_acc(x2.w,q.w,a0_2);
    a0_3=qcom_dot8_acc(x3.x,q.x,a0_3); a0_3=qcom_dot8_acc(x3.y,q.y,a0_3); a0_3=qcom_dot8_acc(x3.z,q.z,a0_3); a0_3=qcom_dot8_acc(x3.w,q.w,a0_3);
    a0_4=qcom_dot8_acc(x4.x,q.x,a0_4); a0_4=qcom_dot8_acc(x4.y,q.y,a0_4); a0_4=qcom_dot8_acc(x4.z,q.z,a0_4); a0_4=qcom_dot8_acc(x4.w,q.w,a0_4);
    a0_5=qcom_dot8_acc(x5.x,q.x,a0_5); a0_5=qcom_dot8_acc(x5.y,q.y,a0_5); a0_5=qcom_dot8_acc(x5.z,q.z,a0_5); a0_5=qcom_dot8_acc(x5.w,q.w,a0_5);
    a0_6=qcom_dot8_acc(x6.x,q.x,a0_6); a0_6=qcom_dot8_acc(x6.y,q.y,a0_6); a0_6=qcom_dot8_acc(x6.z,q.z,a0_6); a0_6=qcom_dot8_acc(x6.w,q.w,a0_6);
    a0_7=qcom_dot8_acc(x7.x,q.x,a0_7); a0_7=qcom_dot8_acc(x7.y,q.y,a0_7); a0_7=qcom_dot8_acc(x7.z,q.z,a0_7); a0_7=qcom_dot8_acc(x7.w,q.w,a0_7);
  }
  { uint4 q=v1_1&(uint4)0x0F0F0F0Fu;
    a1_0=qcom_dot8_acc(x0.x,q.x,a1_0); a1_0=qcom_dot8_acc(x0.y,q.y,a1_0); a1_0=qcom_dot8_acc(x0.z,q.z,a1_0); a1_0=qcom_dot8_acc(x0.w,q.w,a1_0);
    a1_1=qcom_dot8_acc(x1.x,q.x,a1_1); a1_1=qcom_dot8_acc(x1.y,q.y,a1_1); a1_1=qcom_dot8_acc(x1.z,q.z,a1_1); a1_1=qcom_dot8_acc(x1.w,q.w,a1_1);
    a1_2=qcom_dot8_acc(x2.x,q.x,a1_2); a1_2=qcom_dot8_acc(x2.y,q.y,a1_2); a1_2=qcom_dot8_acc(x2.z,q.z,a1_2); a1_2=qcom_dot8_acc(x2.w,q.w,a1_2);
    a1_3=qcom_dot8_acc(x3.x,q.x,a1_3); a1_3=qcom_dot8_acc(x3.y,q.y,a1_3); a1_3=qcom_dot8_acc(x3.z,q.z,a1_3); a1_3=qcom_dot8_acc(x3.w,q.w,a1_3);
    a1_4=qcom_dot8_acc(x4.x,q.x,a1_4); a1_4=qcom_dot8_acc(x4.y,q.y,a1_4); a1_4=qcom_dot8_acc(x4.z,q.z,a1_4); a1_4=qcom_dot8_acc(x4.w,q.w,a1_4);
    a1_5=qcom_dot8_acc(x5.x,q.x,a1_5); a1_5=qcom_dot8_acc(x5.y,q.y,a1_5); a1_5=qcom_dot8_acc(x5.z,q.z,a1_5); a1_5=qcom_dot8_acc(x5.w,q.w,a1_5);
    a1_6=qcom_dot8_acc(x6.x,q.x,a1_6); a1_6=qcom_dot8_acc(x6.y,q.y,a1_6); a1_6=qcom_dot8_acc(x6.z,q.z,a1_6); a1_6=qcom_dot8_acc(x6.w,q.w,a1_6);
    a1_7=qcom_dot8_acc(x7.x,q.x,a1_7); a1_7=qcom_dot8_acc(x7.y,q.y,a1_7); a1_7=qcom_dot8_acc(x7.z,q.z,a1_7); a1_7=qcom_dot8_acc(x7.w,q.w,a1_7);
  }
  { uint4 q=v2_1&(uint4)0x0F0F0F0Fu;
    a2_0=qcom_dot8_acc(x0.x,q.x,a2_0); a2_0=qcom_dot8_acc(x0.y,q.y,a2_0); a2_0=qcom_dot8_acc(x0.z,q.z,a2_0); a2_0=qcom_dot8_acc(x0.w,q.w,a2_0);
    a2_1=qcom_dot8_acc(x1.x,q.x,a2_1); a2_1=qcom_dot8_acc(x1.y,q.y,a2_1); a2_1=qcom_dot8_acc(x1.z,q.z,a2_1); a2_1=qcom_dot8_acc(x1.w,q.w,a2_1);
    a2_2=qcom_dot8_acc(x2.x,q.x,a2_2); a2_2=qcom_dot8_acc(x2.y,q.y,a2_2); a2_2=qcom_dot8_acc(x2.z,q.z,a2_2); a2_2=qcom_dot8_acc(x2.w,q.w,a2_2);
    a2_3=qcom_dot8_acc(x3.x,q.x,a2_3); a2_3=qcom_dot8_acc(x3.y,q.y,a2_3); a2_3=qcom_dot8_acc(x3.z,q.z,a2_3); a2_3=qcom_dot8_acc(x3.w,q.w,a2_3);
    a2_4=qcom_dot8_acc(x4.x,q.x,a2_4); a2_4=qcom_dot8_acc(x4.y,q.y,a2_4); a2_4=qcom_dot8_acc(x4.z,q.z,a2_4); a2_4=qcom_dot8_acc(x4.w,q.w,a2_4);
    a2_5=qcom_dot8_acc(x5.x,q.x,a2_5); a2_5=qcom_dot8_acc(x5.y,q.y,a2_5); a2_5=qcom_dot8_acc(x5.z,q.z,a2_5); a2_5=qcom_dot8_acc(x5.w,q.w,a2_5);
    a2_6=qcom_dot8_acc(x6.x,q.x,a2_6); a2_6=qcom_dot8_acc(x6.y,q.y,a2_6); a2_6=qcom_dot8_acc(x6.z,q.z,a2_6); a2_6=qcom_dot8_acc(x6.w,q.w,a2_6);
    a2_7=qcom_dot8_acc(x7.x,q.x,a2_7); a2_7=qcom_dot8_acc(x7.y,q.y,a2_7); a2_7=qcom_dot8_acc(x7.z,q.z,a2_7); a2_7=qcom_dot8_acc(x7.w,q.w,a2_7);
  }
  { uint4 q=v3_1&(uint4)0x0F0F0F0Fu;
    a3_0=qcom_dot8_acc(x0.x,q.x,a3_0); a3_0=qcom_dot8_acc(x0.y,q.y,a3_0); a3_0=qcom_dot8_acc(x0.z,q.z,a3_0); a3_0=qcom_dot8_acc(x0.w,q.w,a3_0);
    a3_1=qcom_dot8_acc(x1.x,q.x,a3_1); a3_1=qcom_dot8_acc(x1.y,q.y,a3_1); a3_1=qcom_dot8_acc(x1.z,q.z,a3_1); a3_1=qcom_dot8_acc(x1.w,q.w,a3_1);
    a3_2=qcom_dot8_acc(x2.x,q.x,a3_2); a3_2=qcom_dot8_acc(x2.y,q.y,a3_2); a3_2=qcom_dot8_acc(x2.z,q.z,a3_2); a3_2=qcom_dot8_acc(x2.w,q.w,a3_2);
    a3_3=qcom_dot8_acc(x3.x,q.x,a3_3); a3_3=qcom_dot8_acc(x3.y,q.y,a3_3); a3_3=qcom_dot8_acc(x3.z,q.z,a3_3); a3_3=qcom_dot8_acc(x3.w,q.w,a3_3);
    a3_4=qcom_dot8_acc(x4.x,q.x,a3_4); a3_4=qcom_dot8_acc(x4.y,q.y,a3_4); a3_4=qcom_dot8_acc(x4.z,q.z,a3_4); a3_4=qcom_dot8_acc(x4.w,q.w,a3_4);
    a3_5=qcom_dot8_acc(x5.x,q.x,a3_5); a3_5=qcom_dot8_acc(x5.y,q.y,a3_5); a3_5=qcom_dot8_acc(x5.z,q.z,a3_5); a3_5=qcom_dot8_acc(x5.w,q.w,a3_5);
    a3_6=qcom_dot8_acc(x6.x,q.x,a3_6); a3_6=qcom_dot8_acc(x6.y,q.y,a3_6); a3_6=qcom_dot8_acc(x6.z,q.z,a3_6); a3_6=qcom_dot8_acc(x6.w,q.w,a3_6);
    a3_7=qcom_dot8_acc(x7.x,q.x,a3_7); a3_7=qcom_dot8_acc(x7.y,q.y,a3_7); a3_7=qcom_dot8_acc(x7.z,q.z,a3_7); a3_7=qcom_dot8_acc(x7.w,q.w,a3_7);
  }
  { uint4 q=v4_1&(uint4)0x0F0F0F0Fu;
    a4_0=qcom_dot8_acc(x0.x,q.x,a4_0); a4_0=qcom_dot8_acc(x0.y,q.y,a4_0); a4_0=qcom_dot8_acc(x0.z,q.z,a4_0); a4_0=qcom_dot8_acc(x0.w,q.w,a4_0);
    a4_1=qcom_dot8_acc(x1.x,q.x,a4_1); a4_1=qcom_dot8_acc(x1.y,q.y,a4_1); a4_1=qcom_dot8_acc(x1.z,q.z,a4_1); a4_1=qcom_dot8_acc(x1.w,q.w,a4_1);
    a4_2=qcom_dot8_acc(x2.x,q.x,a4_2); a4_2=qcom_dot8_acc(x2.y,q.y,a4_2); a4_2=qcom_dot8_acc(x2.z,q.z,a4_2); a4_2=qcom_dot8_acc(x2.w,q.w,a4_2);
    a4_3=qcom_dot8_acc(x3.x,q.x,a4_3); a4_3=qcom_dot8_acc(x3.y,q.y,a4_3); a4_3=qcom_dot8_acc(x3.z,q.z,a4_3); a4_3=qcom_dot8_acc(x3.w,q.w,a4_3);
    a4_4=qcom_dot8_acc(x4.x,q.x,a4_4); a4_4=qcom_dot8_acc(x4.y,q.y,a4_4); a4_4=qcom_dot8_acc(x4.z,q.z,a4_4); a4_4=qcom_dot8_acc(x4.w,q.w,a4_4);
    a4_5=qcom_dot8_acc(x5.x,q.x,a4_5); a4_5=qcom_dot8_acc(x5.y,q.y,a4_5); a4_5=qcom_dot8_acc(x5.z,q.z,a4_5); a4_5=qcom_dot8_acc(x5.w,q.w,a4_5);
    a4_6=qcom_dot8_acc(x6.x,q.x,a4_6); a4_6=qcom_dot8_acc(x6.y,q.y,a4_6); a4_6=qcom_dot8_acc(x6.z,q.z,a4_6); a4_6=qcom_dot8_acc(x6.w,q.w,a4_6);
    a4_7=qcom_dot8_acc(x7.x,q.x,a4_7); a4_7=qcom_dot8_acc(x7.y,q.y,a4_7); a4_7=qcom_dot8_acc(x7.z,q.z,a4_7); a4_7=qcom_dot8_acc(x7.w,q.w,a4_7);
  }
  { uint4 q=v5_1&(uint4)0x0F0F0F0Fu;
    a5_0=qcom_dot8_acc(x0.x,q.x,a5_0); a5_0=qcom_dot8_acc(x0.y,q.y,a5_0); a5_0=qcom_dot8_acc(x0.z,q.z,a5_0); a5_0=qcom_dot8_acc(x0.w,q.w,a5_0);
    a5_1=qcom_dot8_acc(x1.x,q.x,a5_1); a5_1=qcom_dot8_acc(x1.y,q.y,a5_1); a5_1=qcom_dot8_acc(x1.z,q.z,a5_1); a5_1=qcom_dot8_acc(x1.w,q.w,a5_1);
    a5_2=qcom_dot8_acc(x2.x,q.x,a5_2); a5_2=qcom_dot8_acc(x2.y,q.y,a5_2); a5_2=qcom_dot8_acc(x2.z,q.z,a5_2); a5_2=qcom_dot8_acc(x2.w,q.w,a5_2);
    a5_3=qcom_dot8_acc(x3.x,q.x,a5_3); a5_3=qcom_dot8_acc(x3.y,q.y,a5_3); a5_3=qcom_dot8_acc(x3.z,q.z,a5_3); a5_3=qcom_dot8_acc(x3.w,q.w,a5_3);
    a5_4=qcom_dot8_acc(x4.x,q.x,a5_4); a5_4=qcom_dot8_acc(x4.y,q.y,a5_4); a5_4=qcom_dot8_acc(x4.z,q.z,a5_4); a5_4=qcom_dot8_acc(x4.w,q.w,a5_4);
    a5_5=qcom_dot8_acc(x5.x,q.x,a5_5); a5_5=qcom_dot8_acc(x5.y,q.y,a5_5); a5_5=qcom_dot8_acc(x5.z,q.z,a5_5); a5_5=qcom_dot8_acc(x5.w,q.w,a5_5);
    a5_6=qcom_dot8_acc(x6.x,q.x,a5_6); a5_6=qcom_dot8_acc(x6.y,q.y,a5_6); a5_6=qcom_dot8_acc(x6.z,q.z,a5_6); a5_6=qcom_dot8_acc(x6.w,q.w,a5_6);
    a5_7=qcom_dot8_acc(x7.x,q.x,a5_7); a5_7=qcom_dot8_acc(x7.y,q.y,a5_7); a5_7=qcom_dot8_acc(x7.z,q.z,a5_7); a5_7=qcom_dot8_acc(x7.w,q.w,a5_7);
  }
  { uint4 q=v6_1&(uint4)0x0F0F0F0Fu;
    a6_0=qcom_dot8_acc(x0.x,q.x,a6_0); a6_0=qcom_dot8_acc(x0.y,q.y,a6_0); a6_0=qcom_dot8_acc(x0.z,q.z,a6_0); a6_0=qcom_dot8_acc(x0.w,q.w,a6_0);
    a6_1=qcom_dot8_acc(x1.x,q.x,a6_1); a6_1=qcom_dot8_acc(x1.y,q.y,a6_1); a6_1=qcom_dot8_acc(x1.z,q.z,a6_1); a6_1=qcom_dot8_acc(x1.w,q.w,a6_1);
    a6_2=qcom_dot8_acc(x2.x,q.x,a6_2); a6_2=qcom_dot8_acc(x2.y,q.y,a6_2); a6_2=qcom_dot8_acc(x2.z,q.z,a6_2); a6_2=qcom_dot8_acc(x2.w,q.w,a6_2);
    a6_3=qcom_dot8_acc(x3.x,q.x,a6_3); a6_3=qcom_dot8_acc(x3.y,q.y,a6_3); a6_3=qcom_dot8_acc(x3.z,q.z,a6_3); a6_3=qcom_dot8_acc(x3.w,q.w,a6_3);
    a6_4=qcom_dot8_acc(x4.x,q.x,a6_4); a6_4=qcom_dot8_acc(x4.y,q.y,a6_4); a6_4=qcom_dot8_acc(x4.z,q.z,a6_4); a6_4=qcom_dot8_acc(x4.w,q.w,a6_4);
    a6_5=qcom_dot8_acc(x5.x,q.x,a6_5); a6_5=qcom_dot8_acc(x5.y,q.y,a6_5); a6_5=qcom_dot8_acc(x5.z,q.z,a6_5); a6_5=qcom_dot8_acc(x5.w,q.w,a6_5);
    a6_6=qcom_dot8_acc(x6.x,q.x,a6_6); a6_6=qcom_dot8_acc(x6.y,q.y,a6_6); a6_6=qcom_dot8_acc(x6.z,q.z,a6_6); a6_6=qcom_dot8_acc(x6.w,q.w,a6_6);
    a6_7=qcom_dot8_acc(x7.x,q.x,a6_7); a6_7=qcom_dot8_acc(x7.y,q.y,a6_7); a6_7=qcom_dot8_acc(x7.z,q.z,a6_7); a6_7=qcom_dot8_acc(x7.w,q.w,a6_7);
  }
  { uint4 q=v7_1&(uint4)0x0F0F0F0Fu;
    a7_0=qcom_dot8_acc(x0.x,q.x,a7_0); a7_0=qcom_dot8_acc(x0.y,q.y,a7_0); a7_0=qcom_dot8_acc(x0.z,q.z,a7_0); a7_0=qcom_dot8_acc(x0.w,q.w,a7_0);
    a7_1=qcom_dot8_acc(x1.x,q.x,a7_1); a7_1=qcom_dot8_acc(x1.y,q.y,a7_1); a7_1=qcom_dot8_acc(x1.z,q.z,a7_1); a7_1=qcom_dot8_acc(x1.w,q.w,a7_1);
    a7_2=qcom_dot8_acc(x2.x,q.x,a7_2); a7_2=qcom_dot8_acc(x2.y,q.y,a7_2); a7_2=qcom_dot8_acc(x2.z,q.z,a7_2); a7_2=qcom_dot8_acc(x2.w,q.w,a7_2);
    a7_3=qcom_dot8_acc(x3.x,q.x,a7_3); a7_3=qcom_dot8_acc(x3.y,q.y,a7_3); a7_3=qcom_dot8_acc(x3.z,q.z,a7_3); a7_3=qcom_dot8_acc(x3.w,q.w,a7_3);
    a7_4=qcom_dot8_acc(x4.x,q.x,a7_4); a7_4=qcom_dot8_acc(x4.y,q.y,a7_4); a7_4=qcom_dot8_acc(x4.z,q.z,a7_4); a7_4=qcom_dot8_acc(x4.w,q.w,a7_4);
    a7_5=qcom_dot8_acc(x5.x,q.x,a7_5); a7_5=qcom_dot8_acc(x5.y,q.y,a7_5); a7_5=qcom_dot8_acc(x5.z,q.z,a7_5); a7_5=qcom_dot8_acc(x5.w,q.w,a7_5);
    a7_6=qcom_dot8_acc(x6.x,q.x,a7_6); a7_6=qcom_dot8_acc(x6.y,q.y,a7_6); a7_6=qcom_dot8_acc(x6.z,q.z,a7_6); a7_6=qcom_dot8_acc(x6.w,q.w,a7_6);
    a7_7=qcom_dot8_acc(x7.x,q.x,a7_7); a7_7=qcom_dot8_acc(x7.y,q.y,a7_7); a7_7=qcom_dot8_acc(x7.z,q.z,a7_7); a7_7=qcom_dot8_acc(x7.w,q.w,a7_7);
  }
  }
  {
  uint4 x0=X[(0*(K/64)+b)*4+3];
  uint4 x1=X[(1*(K/64)+b)*4+3];
  uint4 x2=X[(2*(K/64)+b)*4+3];
  uint4 x3=X[(3*(K/64)+b)*4+3];
  uint4 x4=X[(4*(K/64)+b)*4+3];
  uint4 x5=X[(5*(K/64)+b)*4+3];
  uint4 x6=X[(6*(K/64)+b)*4+3];
  uint4 x7=X[(7*(K/64)+b)*4+3];
  { uint4 q=(v0_1>>4)&(uint4)0x0F0F0F0Fu;
    a0_0=qcom_dot8_acc(x0.x,q.x,a0_0); a0_0=qcom_dot8_acc(x0.y,q.y,a0_0); a0_0=qcom_dot8_acc(x0.z,q.z,a0_0); a0_0=qcom_dot8_acc(x0.w,q.w,a0_0);
    a0_1=qcom_dot8_acc(x1.x,q.x,a0_1); a0_1=qcom_dot8_acc(x1.y,q.y,a0_1); a0_1=qcom_dot8_acc(x1.z,q.z,a0_1); a0_1=qcom_dot8_acc(x1.w,q.w,a0_1);
    a0_2=qcom_dot8_acc(x2.x,q.x,a0_2); a0_2=qcom_dot8_acc(x2.y,q.y,a0_2); a0_2=qcom_dot8_acc(x2.z,q.z,a0_2); a0_2=qcom_dot8_acc(x2.w,q.w,a0_2);
    a0_3=qcom_dot8_acc(x3.x,q.x,a0_3); a0_3=qcom_dot8_acc(x3.y,q.y,a0_3); a0_3=qcom_dot8_acc(x3.z,q.z,a0_3); a0_3=qcom_dot8_acc(x3.w,q.w,a0_3);
    a0_4=qcom_dot8_acc(x4.x,q.x,a0_4); a0_4=qcom_dot8_acc(x4.y,q.y,a0_4); a0_4=qcom_dot8_acc(x4.z,q.z,a0_4); a0_4=qcom_dot8_acc(x4.w,q.w,a0_4);
    a0_5=qcom_dot8_acc(x5.x,q.x,a0_5); a0_5=qcom_dot8_acc(x5.y,q.y,a0_5); a0_5=qcom_dot8_acc(x5.z,q.z,a0_5); a0_5=qcom_dot8_acc(x5.w,q.w,a0_5);
    a0_6=qcom_dot8_acc(x6.x,q.x,a0_6); a0_6=qcom_dot8_acc(x6.y,q.y,a0_6); a0_6=qcom_dot8_acc(x6.z,q.z,a0_6); a0_6=qcom_dot8_acc(x6.w,q.w,a0_6);
    a0_7=qcom_dot8_acc(x7.x,q.x,a0_7); a0_7=qcom_dot8_acc(x7.y,q.y,a0_7); a0_7=qcom_dot8_acc(x7.z,q.z,a0_7); a0_7=qcom_dot8_acc(x7.w,q.w,a0_7);
  }
  { uint4 q=(v1_1>>4)&(uint4)0x0F0F0F0Fu;
    a1_0=qcom_dot8_acc(x0.x,q.x,a1_0); a1_0=qcom_dot8_acc(x0.y,q.y,a1_0); a1_0=qcom_dot8_acc(x0.z,q.z,a1_0); a1_0=qcom_dot8_acc(x0.w,q.w,a1_0);
    a1_1=qcom_dot8_acc(x1.x,q.x,a1_1); a1_1=qcom_dot8_acc(x1.y,q.y,a1_1); a1_1=qcom_dot8_acc(x1.z,q.z,a1_1); a1_1=qcom_dot8_acc(x1.w,q.w,a1_1);
    a1_2=qcom_dot8_acc(x2.x,q.x,a1_2); a1_2=qcom_dot8_acc(x2.y,q.y,a1_2); a1_2=qcom_dot8_acc(x2.z,q.z,a1_2); a1_2=qcom_dot8_acc(x2.w,q.w,a1_2);
    a1_3=qcom_dot8_acc(x3.x,q.x,a1_3); a1_3=qcom_dot8_acc(x3.y,q.y,a1_3); a1_3=qcom_dot8_acc(x3.z,q.z,a1_3); a1_3=qcom_dot8_acc(x3.w,q.w,a1_3);
    a1_4=qcom_dot8_acc(x4.x,q.x,a1_4); a1_4=qcom_dot8_acc(x4.y,q.y,a1_4); a1_4=qcom_dot8_acc(x4.z,q.z,a1_4); a1_4=qcom_dot8_acc(x4.w,q.w,a1_4);
    a1_5=qcom_dot8_acc(x5.x,q.x,a1_5); a1_5=qcom_dot8_acc(x5.y,q.y,a1_5); a1_5=qcom_dot8_acc(x5.z,q.z,a1_5); a1_5=qcom_dot8_acc(x5.w,q.w,a1_5);
    a1_6=qcom_dot8_acc(x6.x,q.x,a1_6); a1_6=qcom_dot8_acc(x6.y,q.y,a1_6); a1_6=qcom_dot8_acc(x6.z,q.z,a1_6); a1_6=qcom_dot8_acc(x6.w,q.w,a1_6);
    a1_7=qcom_dot8_acc(x7.x,q.x,a1_7); a1_7=qcom_dot8_acc(x7.y,q.y,a1_7); a1_7=qcom_dot8_acc(x7.z,q.z,a1_7); a1_7=qcom_dot8_acc(x7.w,q.w,a1_7);
  }
  { uint4 q=(v2_1>>4)&(uint4)0x0F0F0F0Fu;
    a2_0=qcom_dot8_acc(x0.x,q.x,a2_0); a2_0=qcom_dot8_acc(x0.y,q.y,a2_0); a2_0=qcom_dot8_acc(x0.z,q.z,a2_0); a2_0=qcom_dot8_acc(x0.w,q.w,a2_0);
    a2_1=qcom_dot8_acc(x1.x,q.x,a2_1); a2_1=qcom_dot8_acc(x1.y,q.y,a2_1); a2_1=qcom_dot8_acc(x1.z,q.z,a2_1); a2_1=qcom_dot8_acc(x1.w,q.w,a2_1);
    a2_2=qcom_dot8_acc(x2.x,q.x,a2_2); a2_2=qcom_dot8_acc(x2.y,q.y,a2_2); a2_2=qcom_dot8_acc(x2.z,q.z,a2_2); a2_2=qcom_dot8_acc(x2.w,q.w,a2_2);
    a2_3=qcom_dot8_acc(x3.x,q.x,a2_3); a2_3=qcom_dot8_acc(x3.y,q.y,a2_3); a2_3=qcom_dot8_acc(x3.z,q.z,a2_3); a2_3=qcom_dot8_acc(x3.w,q.w,a2_3);
    a2_4=qcom_dot8_acc(x4.x,q.x,a2_4); a2_4=qcom_dot8_acc(x4.y,q.y,a2_4); a2_4=qcom_dot8_acc(x4.z,q.z,a2_4); a2_4=qcom_dot8_acc(x4.w,q.w,a2_4);
    a2_5=qcom_dot8_acc(x5.x,q.x,a2_5); a2_5=qcom_dot8_acc(x5.y,q.y,a2_5); a2_5=qcom_dot8_acc(x5.z,q.z,a2_5); a2_5=qcom_dot8_acc(x5.w,q.w,a2_5);
    a2_6=qcom_dot8_acc(x6.x,q.x,a2_6); a2_6=qcom_dot8_acc(x6.y,q.y,a2_6); a2_6=qcom_dot8_acc(x6.z,q.z,a2_6); a2_6=qcom_dot8_acc(x6.w,q.w,a2_6);
    a2_7=qcom_dot8_acc(x7.x,q.x,a2_7); a2_7=qcom_dot8_acc(x7.y,q.y,a2_7); a2_7=qcom_dot8_acc(x7.z,q.z,a2_7); a2_7=qcom_dot8_acc(x7.w,q.w,a2_7);
  }
  { uint4 q=(v3_1>>4)&(uint4)0x0F0F0F0Fu;
    a3_0=qcom_dot8_acc(x0.x,q.x,a3_0); a3_0=qcom_dot8_acc(x0.y,q.y,a3_0); a3_0=qcom_dot8_acc(x0.z,q.z,a3_0); a3_0=qcom_dot8_acc(x0.w,q.w,a3_0);
    a3_1=qcom_dot8_acc(x1.x,q.x,a3_1); a3_1=qcom_dot8_acc(x1.y,q.y,a3_1); a3_1=qcom_dot8_acc(x1.z,q.z,a3_1); a3_1=qcom_dot8_acc(x1.w,q.w,a3_1);
    a3_2=qcom_dot8_acc(x2.x,q.x,a3_2); a3_2=qcom_dot8_acc(x2.y,q.y,a3_2); a3_2=qcom_dot8_acc(x2.z,q.z,a3_2); a3_2=qcom_dot8_acc(x2.w,q.w,a3_2);
    a3_3=qcom_dot8_acc(x3.x,q.x,a3_3); a3_3=qcom_dot8_acc(x3.y,q.y,a3_3); a3_3=qcom_dot8_acc(x3.z,q.z,a3_3); a3_3=qcom_dot8_acc(x3.w,q.w,a3_3);
    a3_4=qcom_dot8_acc(x4.x,q.x,a3_4); a3_4=qcom_dot8_acc(x4.y,q.y,a3_4); a3_4=qcom_dot8_acc(x4.z,q.z,a3_4); a3_4=qcom_dot8_acc(x4.w,q.w,a3_4);
    a3_5=qcom_dot8_acc(x5.x,q.x,a3_5); a3_5=qcom_dot8_acc(x5.y,q.y,a3_5); a3_5=qcom_dot8_acc(x5.z,q.z,a3_5); a3_5=qcom_dot8_acc(x5.w,q.w,a3_5);
    a3_6=qcom_dot8_acc(x6.x,q.x,a3_6); a3_6=qcom_dot8_acc(x6.y,q.y,a3_6); a3_6=qcom_dot8_acc(x6.z,q.z,a3_6); a3_6=qcom_dot8_acc(x6.w,q.w,a3_6);
    a3_7=qcom_dot8_acc(x7.x,q.x,a3_7); a3_7=qcom_dot8_acc(x7.y,q.y,a3_7); a3_7=qcom_dot8_acc(x7.z,q.z,a3_7); a3_7=qcom_dot8_acc(x7.w,q.w,a3_7);
  }
  { uint4 q=(v4_1>>4)&(uint4)0x0F0F0F0Fu;
    a4_0=qcom_dot8_acc(x0.x,q.x,a4_0); a4_0=qcom_dot8_acc(x0.y,q.y,a4_0); a4_0=qcom_dot8_acc(x0.z,q.z,a4_0); a4_0=qcom_dot8_acc(x0.w,q.w,a4_0);
    a4_1=qcom_dot8_acc(x1.x,q.x,a4_1); a4_1=qcom_dot8_acc(x1.y,q.y,a4_1); a4_1=qcom_dot8_acc(x1.z,q.z,a4_1); a4_1=qcom_dot8_acc(x1.w,q.w,a4_1);
    a4_2=qcom_dot8_acc(x2.x,q.x,a4_2); a4_2=qcom_dot8_acc(x2.y,q.y,a4_2); a4_2=qcom_dot8_acc(x2.z,q.z,a4_2); a4_2=qcom_dot8_acc(x2.w,q.w,a4_2);
    a4_3=qcom_dot8_acc(x3.x,q.x,a4_3); a4_3=qcom_dot8_acc(x3.y,q.y,a4_3); a4_3=qcom_dot8_acc(x3.z,q.z,a4_3); a4_3=qcom_dot8_acc(x3.w,q.w,a4_3);
    a4_4=qcom_dot8_acc(x4.x,q.x,a4_4); a4_4=qcom_dot8_acc(x4.y,q.y,a4_4); a4_4=qcom_dot8_acc(x4.z,q.z,a4_4); a4_4=qcom_dot8_acc(x4.w,q.w,a4_4);
    a4_5=qcom_dot8_acc(x5.x,q.x,a4_5); a4_5=qcom_dot8_acc(x5.y,q.y,a4_5); a4_5=qcom_dot8_acc(x5.z,q.z,a4_5); a4_5=qcom_dot8_acc(x5.w,q.w,a4_5);
    a4_6=qcom_dot8_acc(x6.x,q.x,a4_6); a4_6=qcom_dot8_acc(x6.y,q.y,a4_6); a4_6=qcom_dot8_acc(x6.z,q.z,a4_6); a4_6=qcom_dot8_acc(x6.w,q.w,a4_6);
    a4_7=qcom_dot8_acc(x7.x,q.x,a4_7); a4_7=qcom_dot8_acc(x7.y,q.y,a4_7); a4_7=qcom_dot8_acc(x7.z,q.z,a4_7); a4_7=qcom_dot8_acc(x7.w,q.w,a4_7);
  }
  { uint4 q=(v5_1>>4)&(uint4)0x0F0F0F0Fu;
    a5_0=qcom_dot8_acc(x0.x,q.x,a5_0); a5_0=qcom_dot8_acc(x0.y,q.y,a5_0); a5_0=qcom_dot8_acc(x0.z,q.z,a5_0); a5_0=qcom_dot8_acc(x0.w,q.w,a5_0);
    a5_1=qcom_dot8_acc(x1.x,q.x,a5_1); a5_1=qcom_dot8_acc(x1.y,q.y,a5_1); a5_1=qcom_dot8_acc(x1.z,q.z,a5_1); a5_1=qcom_dot8_acc(x1.w,q.w,a5_1);
    a5_2=qcom_dot8_acc(x2.x,q.x,a5_2); a5_2=qcom_dot8_acc(x2.y,q.y,a5_2); a5_2=qcom_dot8_acc(x2.z,q.z,a5_2); a5_2=qcom_dot8_acc(x2.w,q.w,a5_2);
    a5_3=qcom_dot8_acc(x3.x,q.x,a5_3); a5_3=qcom_dot8_acc(x3.y,q.y,a5_3); a5_3=qcom_dot8_acc(x3.z,q.z,a5_3); a5_3=qcom_dot8_acc(x3.w,q.w,a5_3);
    a5_4=qcom_dot8_acc(x4.x,q.x,a5_4); a5_4=qcom_dot8_acc(x4.y,q.y,a5_4); a5_4=qcom_dot8_acc(x4.z,q.z,a5_4); a5_4=qcom_dot8_acc(x4.w,q.w,a5_4);
    a5_5=qcom_dot8_acc(x5.x,q.x,a5_5); a5_5=qcom_dot8_acc(x5.y,q.y,a5_5); a5_5=qcom_dot8_acc(x5.z,q.z,a5_5); a5_5=qcom_dot8_acc(x5.w,q.w,a5_5);
    a5_6=qcom_dot8_acc(x6.x,q.x,a5_6); a5_6=qcom_dot8_acc(x6.y,q.y,a5_6); a5_6=qcom_dot8_acc(x6.z,q.z,a5_6); a5_6=qcom_dot8_acc(x6.w,q.w,a5_6);
    a5_7=qcom_dot8_acc(x7.x,q.x,a5_7); a5_7=qcom_dot8_acc(x7.y,q.y,a5_7); a5_7=qcom_dot8_acc(x7.z,q.z,a5_7); a5_7=qcom_dot8_acc(x7.w,q.w,a5_7);
  }
  { uint4 q=(v6_1>>4)&(uint4)0x0F0F0F0Fu;
    a6_0=qcom_dot8_acc(x0.x,q.x,a6_0); a6_0=qcom_dot8_acc(x0.y,q.y,a6_0); a6_0=qcom_dot8_acc(x0.z,q.z,a6_0); a6_0=qcom_dot8_acc(x0.w,q.w,a6_0);
    a6_1=qcom_dot8_acc(x1.x,q.x,a6_1); a6_1=qcom_dot8_acc(x1.y,q.y,a6_1); a6_1=qcom_dot8_acc(x1.z,q.z,a6_1); a6_1=qcom_dot8_acc(x1.w,q.w,a6_1);
    a6_2=qcom_dot8_acc(x2.x,q.x,a6_2); a6_2=qcom_dot8_acc(x2.y,q.y,a6_2); a6_2=qcom_dot8_acc(x2.z,q.z,a6_2); a6_2=qcom_dot8_acc(x2.w,q.w,a6_2);
    a6_3=qcom_dot8_acc(x3.x,q.x,a6_3); a6_3=qcom_dot8_acc(x3.y,q.y,a6_3); a6_3=qcom_dot8_acc(x3.z,q.z,a6_3); a6_3=qcom_dot8_acc(x3.w,q.w,a6_3);
    a6_4=qcom_dot8_acc(x4.x,q.x,a6_4); a6_4=qcom_dot8_acc(x4.y,q.y,a6_4); a6_4=qcom_dot8_acc(x4.z,q.z,a6_4); a6_4=qcom_dot8_acc(x4.w,q.w,a6_4);
    a6_5=qcom_dot8_acc(x5.x,q.x,a6_5); a6_5=qcom_dot8_acc(x5.y,q.y,a6_5); a6_5=qcom_dot8_acc(x5.z,q.z,a6_5); a6_5=qcom_dot8_acc(x5.w,q.w,a6_5);
    a6_6=qcom_dot8_acc(x6.x,q.x,a6_6); a6_6=qcom_dot8_acc(x6.y,q.y,a6_6); a6_6=qcom_dot8_acc(x6.z,q.z,a6_6); a6_6=qcom_dot8_acc(x6.w,q.w,a6_6);
    a6_7=qcom_dot8_acc(x7.x,q.x,a6_7); a6_7=qcom_dot8_acc(x7.y,q.y,a6_7); a6_7=qcom_dot8_acc(x7.z,q.z,a6_7); a6_7=qcom_dot8_acc(x7.w,q.w,a6_7);
  }
  { uint4 q=(v7_1>>4)&(uint4)0x0F0F0F0Fu;
    a7_0=qcom_dot8_acc(x0.x,q.x,a7_0); a7_0=qcom_dot8_acc(x0.y,q.y,a7_0); a7_0=qcom_dot8_acc(x0.z,q.z,a7_0); a7_0=qcom_dot8_acc(x0.w,q.w,a7_0);
    a7_1=qcom_dot8_acc(x1.x,q.x,a7_1); a7_1=qcom_dot8_acc(x1.y,q.y,a7_1); a7_1=qcom_dot8_acc(x1.z,q.z,a7_1); a7_1=qcom_dot8_acc(x1.w,q.w,a7_1);
    a7_2=qcom_dot8_acc(x2.x,q.x,a7_2); a7_2=qcom_dot8_acc(x2.y,q.y,a7_2); a7_2=qcom_dot8_acc(x2.z,q.z,a7_2); a7_2=qcom_dot8_acc(x2.w,q.w,a7_2);
    a7_3=qcom_dot8_acc(x3.x,q.x,a7_3); a7_3=qcom_dot8_acc(x3.y,q.y,a7_3); a7_3=qcom_dot8_acc(x3.z,q.z,a7_3); a7_3=qcom_dot8_acc(x3.w,q.w,a7_3);
    a7_4=qcom_dot8_acc(x4.x,q.x,a7_4); a7_4=qcom_dot8_acc(x4.y,q.y,a7_4); a7_4=qcom_dot8_acc(x4.z,q.z,a7_4); a7_4=qcom_dot8_acc(x4.w,q.w,a7_4);
    a7_5=qcom_dot8_acc(x5.x,q.x,a7_5); a7_5=qcom_dot8_acc(x5.y,q.y,a7_5); a7_5=qcom_dot8_acc(x5.z,q.z,a7_5); a7_5=qcom_dot8_acc(x5.w,q.w,a7_5);
    a7_6=qcom_dot8_acc(x6.x,q.x,a7_6); a7_6=qcom_dot8_acc(x6.y,q.y,a7_6); a7_6=qcom_dot8_acc(x6.z,q.z,a7_6); a7_6=qcom_dot8_acc(x6.w,q.w,a7_6);
    a7_7=qcom_dot8_acc(x7.x,q.x,a7_7); a7_7=qcom_dot8_acc(x7.y,q.y,a7_7); a7_7=qcom_dot8_acc(x7.z,q.z,a7_7); a7_7=qcom_dot8_acc(x7.w,q.w,a7_7);
  }
  }
  float2 xd0=XD[0*(K/64)+b];
  float2 xd1=XD[1*(K/64)+b];
  float2 xd2=XD[2*(K/64)+b];
  float2 xd3=XD[3*(K/64)+b];
  float2 xd4=XD[4*(K/64)+b];
  float2 xd5=XD[5*(K/64)+b];
  float2 xd6=XD[6*(K/64)+b];
  float2 xd7=XD[7*(K/64)+b];
  { float2 dm=convert_float2(DM[b*M+0*MR+t]);
    f0_0=mad(dm.x*xd0.x,(float)a0_0,mad(dm.y,xd0.y,f0_0));
    f0_1=mad(dm.x*xd1.x,(float)a0_1,mad(dm.y,xd1.y,f0_1));
    f0_2=mad(dm.x*xd2.x,(float)a0_2,mad(dm.y,xd2.y,f0_2));
    f0_3=mad(dm.x*xd3.x,(float)a0_3,mad(dm.y,xd3.y,f0_3));
    f0_4=mad(dm.x*xd4.x,(float)a0_4,mad(dm.y,xd4.y,f0_4));
    f0_5=mad(dm.x*xd5.x,(float)a0_5,mad(dm.y,xd5.y,f0_5));
    f0_6=mad(dm.x*xd6.x,(float)a0_6,mad(dm.y,xd6.y,f0_6));
    f0_7=mad(dm.x*xd7.x,(float)a0_7,mad(dm.y,xd7.y,f0_7));
  }
  { float2 dm=convert_float2(DM[b*M+1*MR+t]);
    f1_0=mad(dm.x*xd0.x,(float)a1_0,mad(dm.y,xd0.y,f1_0));
    f1_1=mad(dm.x*xd1.x,(float)a1_1,mad(dm.y,xd1.y,f1_1));
    f1_2=mad(dm.x*xd2.x,(float)a1_2,mad(dm.y,xd2.y,f1_2));
    f1_3=mad(dm.x*xd3.x,(float)a1_3,mad(dm.y,xd3.y,f1_3));
    f1_4=mad(dm.x*xd4.x,(float)a1_4,mad(dm.y,xd4.y,f1_4));
    f1_5=mad(dm.x*xd5.x,(float)a1_5,mad(dm.y,xd5.y,f1_5));
    f1_6=mad(dm.x*xd6.x,(float)a1_6,mad(dm.y,xd6.y,f1_6));
    f1_7=mad(dm.x*xd7.x,(float)a1_7,mad(dm.y,xd7.y,f1_7));
  }
  { float2 dm=convert_float2(DM[b*M+2*MR+t]);
    f2_0=mad(dm.x*xd0.x,(float)a2_0,mad(dm.y,xd0.y,f2_0));
    f2_1=mad(dm.x*xd1.x,(float)a2_1,mad(dm.y,xd1.y,f2_1));
    f2_2=mad(dm.x*xd2.x,(float)a2_2,mad(dm.y,xd2.y,f2_2));
    f2_3=mad(dm.x*xd3.x,(float)a2_3,mad(dm.y,xd3.y,f2_3));
    f2_4=mad(dm.x*xd4.x,(float)a2_4,mad(dm.y,xd4.y,f2_4));
    f2_5=mad(dm.x*xd5.x,(float)a2_5,mad(dm.y,xd5.y,f2_5));
    f2_6=mad(dm.x*xd6.x,(float)a2_6,mad(dm.y,xd6.y,f2_6));
    f2_7=mad(dm.x*xd7.x,(float)a2_7,mad(dm.y,xd7.y,f2_7));
  }
  { float2 dm=convert_float2(DM[b*M+3*MR+t]);
    f3_0=mad(dm.x*xd0.x,(float)a3_0,mad(dm.y,xd0.y,f3_0));
    f3_1=mad(dm.x*xd1.x,(float)a3_1,mad(dm.y,xd1.y,f3_1));
    f3_2=mad(dm.x*xd2.x,(float)a3_2,mad(dm.y,xd2.y,f3_2));
    f3_3=mad(dm.x*xd3.x,(float)a3_3,mad(dm.y,xd3.y,f3_3));
    f3_4=mad(dm.x*xd4.x,(float)a3_4,mad(dm.y,xd4.y,f3_4));
    f3_5=mad(dm.x*xd5.x,(float)a3_5,mad(dm.y,xd5.y,f3_5));
    f3_6=mad(dm.x*xd6.x,(float)a3_6,mad(dm.y,xd6.y,f3_6));
    f3_7=mad(dm.x*xd7.x,(float)a3_7,mad(dm.y,xd7.y,f3_7));
  }
  { float2 dm=convert_float2(DM[b*M+4*MR+t]);
    f4_0=mad(dm.x*xd0.x,(float)a4_0,mad(dm.y,xd0.y,f4_0));
    f4_1=mad(dm.x*xd1.x,(float)a4_1,mad(dm.y,xd1.y,f4_1));
    f4_2=mad(dm.x*xd2.x,(float)a4_2,mad(dm.y,xd2.y,f4_2));
    f4_3=mad(dm.x*xd3.x,(float)a4_3,mad(dm.y,xd3.y,f4_3));
    f4_4=mad(dm.x*xd4.x,(float)a4_4,mad(dm.y,xd4.y,f4_4));
    f4_5=mad(dm.x*xd5.x,(float)a4_5,mad(dm.y,xd5.y,f4_5));
    f4_6=mad(dm.x*xd6.x,(float)a4_6,mad(dm.y,xd6.y,f4_6));
    f4_7=mad(dm.x*xd7.x,(float)a4_7,mad(dm.y,xd7.y,f4_7));
  }
  { float2 dm=convert_float2(DM[b*M+5*MR+t]);
    f5_0=mad(dm.x*xd0.x,(float)a5_0,mad(dm.y,xd0.y,f5_0));
    f5_1=mad(dm.x*xd1.x,(float)a5_1,mad(dm.y,xd1.y,f5_1));
    f5_2=mad(dm.x*xd2.x,(float)a5_2,mad(dm.y,xd2.y,f5_2));
    f5_3=mad(dm.x*xd3.x,(float)a5_3,mad(dm.y,xd3.y,f5_3));
    f5_4=mad(dm.x*xd4.x,(float)a5_4,mad(dm.y,xd4.y,f5_4));
    f5_5=mad(dm.x*xd5.x,(float)a5_5,mad(dm.y,xd5.y,f5_5));
    f5_6=mad(dm.x*xd6.x,(float)a5_6,mad(dm.y,xd6.y,f5_6));
    f5_7=mad(dm.x*xd7.x,(float)a5_7,mad(dm.y,xd7.y,f5_7));
  }
  { float2 dm=convert_float2(DM[b*M+6*MR+t]);
    f6_0=mad(dm.x*xd0.x,(float)a6_0,mad(dm.y,xd0.y,f6_0));
    f6_1=mad(dm.x*xd1.x,(float)a6_1,mad(dm.y,xd1.y,f6_1));
    f6_2=mad(dm.x*xd2.x,(float)a6_2,mad(dm.y,xd2.y,f6_2));
    f6_3=mad(dm.x*xd3.x,(float)a6_3,mad(dm.y,xd3.y,f6_3));
    f6_4=mad(dm.x*xd4.x,(float)a6_4,mad(dm.y,xd4.y,f6_4));
    f6_5=mad(dm.x*xd5.x,(float)a6_5,mad(dm.y,xd5.y,f6_5));
    f6_6=mad(dm.x*xd6.x,(float)a6_6,mad(dm.y,xd6.y,f6_6));
    f6_7=mad(dm.x*xd7.x,(float)a6_7,mad(dm.y,xd7.y,f6_7));
  }
  { float2 dm=convert_float2(DM[b*M+7*MR+t]);
    f7_0=mad(dm.x*xd0.x,(float)a7_0,mad(dm.y,xd0.y,f7_0));
    f7_1=mad(dm.x*xd1.x,(float)a7_1,mad(dm.y,xd1.y,f7_1));
    f7_2=mad(dm.x*xd2.x,(float)a7_2,mad(dm.y,xd2.y,f7_2));
    f7_3=mad(dm.x*xd3.x,(float)a7_3,mad(dm.y,xd3.y,f7_3));
    f7_4=mad(dm.x*xd4.x,(float)a7_4,mad(dm.y,xd4.y,f7_4));
    f7_5=mad(dm.x*xd5.x,(float)a7_5,mad(dm.y,xd5.y,f7_5));
    f7_6=mad(dm.x*xd6.x,(float)a7_6,mad(dm.y,xd6.y,f7_6));
    f7_7=mad(dm.x*xd7.x,(float)a7_7,mad(dm.y,xd7.y,f7_7));
  }
 }
 Y[0*M+0*MR+t]=f0_0;
 Y[1*M+0*MR+t]=f0_1;
 Y[2*M+0*MR+t]=f0_2;
 Y[3*M+0*MR+t]=f0_3;
 Y[4*M+0*MR+t]=f0_4;
 Y[5*M+0*MR+t]=f0_5;
 Y[6*M+0*MR+t]=f0_6;
 Y[7*M+0*MR+t]=f0_7;
 Y[0*M+1*MR+t]=f1_0;
 Y[1*M+1*MR+t]=f1_1;
 Y[2*M+1*MR+t]=f1_2;
 Y[3*M+1*MR+t]=f1_3;
 Y[4*M+1*MR+t]=f1_4;
 Y[5*M+1*MR+t]=f1_5;
 Y[6*M+1*MR+t]=f1_6;
 Y[7*M+1*MR+t]=f1_7;
 Y[0*M+2*MR+t]=f2_0;
 Y[1*M+2*MR+t]=f2_1;
 Y[2*M+2*MR+t]=f2_2;
 Y[3*M+2*MR+t]=f2_3;
 Y[4*M+2*MR+t]=f2_4;
 Y[5*M+2*MR+t]=f2_5;
 Y[6*M+2*MR+t]=f2_6;
 Y[7*M+2*MR+t]=f2_7;
 Y[0*M+3*MR+t]=f3_0;
 Y[1*M+3*MR+t]=f3_1;
 Y[2*M+3*MR+t]=f3_2;
 Y[3*M+3*MR+t]=f3_3;
 Y[4*M+3*MR+t]=f3_4;
 Y[5*M+3*MR+t]=f3_5;
 Y[6*M+3*MR+t]=f3_6;
 Y[7*M+3*MR+t]=f3_7;
 Y[0*M+4*MR+t]=f4_0;
 Y[1*M+4*MR+t]=f4_1;
 Y[2*M+4*MR+t]=f4_2;
 Y[3*M+4*MR+t]=f4_3;
 Y[4*M+4*MR+t]=f4_4;
 Y[5*M+4*MR+t]=f4_5;
 Y[6*M+4*MR+t]=f4_6;
 Y[7*M+4*MR+t]=f4_7;
 Y[0*M+5*MR+t]=f5_0;
 Y[1*M+5*MR+t]=f5_1;
 Y[2*M+5*MR+t]=f5_2;
 Y[3*M+5*MR+t]=f5_3;
 Y[4*M+5*MR+t]=f5_4;
 Y[5*M+5*MR+t]=f5_5;
 Y[6*M+5*MR+t]=f5_6;
 Y[7*M+5*MR+t]=f5_7;
 Y[0*M+6*MR+t]=f6_0;
 Y[1*M+6*MR+t]=f6_1;
 Y[2*M+6*MR+t]=f6_2;
 Y[3*M+6*MR+t]=f6_3;
 Y[4*M+6*MR+t]=f6_4;
 Y[5*M+6*MR+t]=f6_5;
 Y[6*M+6*MR+t]=f6_6;
 Y[7*M+6*MR+t]=f6_7;
 Y[0*M+7*MR+t]=f7_0;
 Y[1*M+7*MR+t]=f7_1;
 Y[2*M+7*MR+t]=f7_2;
 Y[3*M+7*MR+t]=f7_3;
 Y[4*M+7*MR+t]=f7_4;
 Y[5*M+7*MR+t]=f7_5;
 Y[6*M+7*MR+t]=f7_6;
 Y[7*M+7*MR+t]=f7_7;
}
__kernel void empty(__global float* y){}
__kernel void stream(__global const uint4* restrict W, __global uint* restrict Y, int C){ const int t=get_global_id(0),T=get_global_size(0); uint4 s=(uint4)0; for(int c=0;c<C;c++) s^=W[c*T+t]; Y[t]=s.x^s.y^s.z^s.w; }
