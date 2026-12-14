#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_qcom_dot_product8 : enable
#define MR (M/1)
#define NGR (N/16)
__kernel __attribute__((reqd_work_group_size(WGS,1,1))) void gemm(__global const uint4* restrict W, __global const uint4* restrict X, __global const half2* restrict DM, __global float* restrict Y, __global const float2* restrict XD){
 const int ng=get_global_id(0)%NGR, t=get_global_id(0)/NGR; X+=ng*16*(K/64)*4; XD+=ng*16*(K/64); Y+=ng*16*M;
 float f0_0=0.f,f0_1=0.f,f0_2=0.f,f0_3=0.f,f0_4=0.f,f0_5=0.f,f0_6=0.f,f0_7=0.f,f0_8=0.f,f0_9=0.f,f0_10=0.f,f0_11=0.f,f0_12=0.f,f0_13=0.f,f0_14=0.f,f0_15=0.f;
 for(int b=0;b<K/64;b++){
  uint4 v0_0=W[(b*M+0*MR+t)*2];
  uint4 v0_1=W[(b*M+0*MR+t)*2+1];
  int a0_0=0,a0_1=0,a0_2=0,a0_3=0,a0_4=0,a0_5=0,a0_6=0,a0_7=0,a0_8=0,a0_9=0,a0_10=0,a0_11=0,a0_12=0,a0_13=0,a0_14=0,a0_15=0;
  {
  uint4 x0=X[(0*(K/64)+b)*4+0];
  uint4 x1=X[(1*(K/64)+b)*4+0];
  uint4 x2=X[(2*(K/64)+b)*4+0];
  uint4 x3=X[(3*(K/64)+b)*4+0];
  uint4 x4=X[(4*(K/64)+b)*4+0];
  uint4 x5=X[(5*(K/64)+b)*4+0];
  uint4 x6=X[(6*(K/64)+b)*4+0];
  uint4 x7=X[(7*(K/64)+b)*4+0];
  uint4 x8=X[(8*(K/64)+b)*4+0];
  uint4 x9=X[(9*(K/64)+b)*4+0];
  uint4 x10=X[(10*(K/64)+b)*4+0];
  uint4 x11=X[(11*(K/64)+b)*4+0];
  uint4 x12=X[(12*(K/64)+b)*4+0];
  uint4 x13=X[(13*(K/64)+b)*4+0];
  uint4 x14=X[(14*(K/64)+b)*4+0];
  uint4 x15=X[(15*(K/64)+b)*4+0];
  { uint4 q=v0_0&(uint4)0x0F0F0F0Fu;
    a0_0=qcom_dot8_acc(x0.x,q.x,a0_0); a0_0=qcom_dot8_acc(x0.y,q.y,a0_0); a0_0=qcom_dot8_acc(x0.z,q.z,a0_0); a0_0=qcom_dot8_acc(x0.w,q.w,a0_0);
    a0_1=qcom_dot8_acc(x1.x,q.x,a0_1); a0_1=qcom_dot8_acc(x1.y,q.y,a0_1); a0_1=qcom_dot8_acc(x1.z,q.z,a0_1); a0_1=qcom_dot8_acc(x1.w,q.w,a0_1);
    a0_2=qcom_dot8_acc(x2.x,q.x,a0_2); a0_2=qcom_dot8_acc(x2.y,q.y,a0_2); a0_2=qcom_dot8_acc(x2.z,q.z,a0_2); a0_2=qcom_dot8_acc(x2.w,q.w,a0_2);
    a0_3=qcom_dot8_acc(x3.x,q.x,a0_3); a0_3=qcom_dot8_acc(x3.y,q.y,a0_3); a0_3=qcom_dot8_acc(x3.z,q.z,a0_3); a0_3=qcom_dot8_acc(x3.w,q.w,a0_3);
    a0_4=qcom_dot8_acc(x4.x,q.x,a0_4); a0_4=qcom_dot8_acc(x4.y,q.y,a0_4); a0_4=qcom_dot8_acc(x4.z,q.z,a0_4); a0_4=qcom_dot8_acc(x4.w,q.w,a0_4);
    a0_5=qcom_dot8_acc(x5.x,q.x,a0_5); a0_5=qcom_dot8_acc(x5.y,q.y,a0_5); a0_5=qcom_dot8_acc(x5.z,q.z,a0_5); a0_5=qcom_dot8_acc(x5.w,q.w,a0_5);
    a0_6=qcom_dot8_acc(x6.x,q.x,a0_6); a0_6=qcom_dot8_acc(x6.y,q.y,a0_6); a0_6=qcom_dot8_acc(x6.z,q.z,a0_6); a0_6=qcom_dot8_acc(x6.w,q.w,a0_6);
    a0_7=qcom_dot8_acc(x7.x,q.x,a0_7); a0_7=qcom_dot8_acc(x7.y,q.y,a0_7); a0_7=qcom_dot8_acc(x7.z,q.z,a0_7); a0_7=qcom_dot8_acc(x7.w,q.w,a0_7);
    a0_8=qcom_dot8_acc(x8.x,q.x,a0_8); a0_8=qcom_dot8_acc(x8.y,q.y,a0_8); a0_8=qcom_dot8_acc(x8.z,q.z,a0_8); a0_8=qcom_dot8_acc(x8.w,q.w,a0_8);
    a0_9=qcom_dot8_acc(x9.x,q.x,a0_9); a0_9=qcom_dot8_acc(x9.y,q.y,a0_9); a0_9=qcom_dot8_acc(x9.z,q.z,a0_9); a0_9=qcom_dot8_acc(x9.w,q.w,a0_9);
    a0_10=qcom_dot8_acc(x10.x,q.x,a0_10); a0_10=qcom_dot8_acc(x10.y,q.y,a0_10); a0_10=qcom_dot8_acc(x10.z,q.z,a0_10); a0_10=qcom_dot8_acc(x10.w,q.w,a0_10);
    a0_11=qcom_dot8_acc(x11.x,q.x,a0_11); a0_11=qcom_dot8_acc(x11.y,q.y,a0_11); a0_11=qcom_dot8_acc(x11.z,q.z,a0_11); a0_11=qcom_dot8_acc(x11.w,q.w,a0_11);
    a0_12=qcom_dot8_acc(x12.x,q.x,a0_12); a0_12=qcom_dot8_acc(x12.y,q.y,a0_12); a0_12=qcom_dot8_acc(x12.z,q.z,a0_12); a0_12=qcom_dot8_acc(x12.w,q.w,a0_12);
    a0_13=qcom_dot8_acc(x13.x,q.x,a0_13); a0_13=qcom_dot8_acc(x13.y,q.y,a0_13); a0_13=qcom_dot8_acc(x13.z,q.z,a0_13); a0_13=qcom_dot8_acc(x13.w,q.w,a0_13);
    a0_14=qcom_dot8_acc(x14.x,q.x,a0_14); a0_14=qcom_dot8_acc(x14.y,q.y,a0_14); a0_14=qcom_dot8_acc(x14.z,q.z,a0_14); a0_14=qcom_dot8_acc(x14.w,q.w,a0_14);
    a0_15=qcom_dot8_acc(x15.x,q.x,a0_15); a0_15=qcom_dot8_acc(x15.y,q.y,a0_15); a0_15=qcom_dot8_acc(x15.z,q.z,a0_15); a0_15=qcom_dot8_acc(x15.w,q.w,a0_15);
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
  uint4 x8=X[(8*(K/64)+b)*4+1];
  uint4 x9=X[(9*(K/64)+b)*4+1];
  uint4 x10=X[(10*(K/64)+b)*4+1];
  uint4 x11=X[(11*(K/64)+b)*4+1];
  uint4 x12=X[(12*(K/64)+b)*4+1];
  uint4 x13=X[(13*(K/64)+b)*4+1];
  uint4 x14=X[(14*(K/64)+b)*4+1];
  uint4 x15=X[(15*(K/64)+b)*4+1];
  { uint4 q=(v0_0>>4)&(uint4)0x0F0F0F0Fu;
    a0_0=qcom_dot8_acc(x0.x,q.x,a0_0); a0_0=qcom_dot8_acc(x0.y,q.y,a0_0); a0_0=qcom_dot8_acc(x0.z,q.z,a0_0); a0_0=qcom_dot8_acc(x0.w,q.w,a0_0);
    a0_1=qcom_dot8_acc(x1.x,q.x,a0_1); a0_1=qcom_dot8_acc(x1.y,q.y,a0_1); a0_1=qcom_dot8_acc(x1.z,q.z,a0_1); a0_1=qcom_dot8_acc(x1.w,q.w,a0_1);
    a0_2=qcom_dot8_acc(x2.x,q.x,a0_2); a0_2=qcom_dot8_acc(x2.y,q.y,a0_2); a0_2=qcom_dot8_acc(x2.z,q.z,a0_2); a0_2=qcom_dot8_acc(x2.w,q.w,a0_2);
    a0_3=qcom_dot8_acc(x3.x,q.x,a0_3); a0_3=qcom_dot8_acc(x3.y,q.y,a0_3); a0_3=qcom_dot8_acc(x3.z,q.z,a0_3); a0_3=qcom_dot8_acc(x3.w,q.w,a0_3);
    a0_4=qcom_dot8_acc(x4.x,q.x,a0_4); a0_4=qcom_dot8_acc(x4.y,q.y,a0_4); a0_4=qcom_dot8_acc(x4.z,q.z,a0_4); a0_4=qcom_dot8_acc(x4.w,q.w,a0_4);
    a0_5=qcom_dot8_acc(x5.x,q.x,a0_5); a0_5=qcom_dot8_acc(x5.y,q.y,a0_5); a0_5=qcom_dot8_acc(x5.z,q.z,a0_5); a0_5=qcom_dot8_acc(x5.w,q.w,a0_5);
    a0_6=qcom_dot8_acc(x6.x,q.x,a0_6); a0_6=qcom_dot8_acc(x6.y,q.y,a0_6); a0_6=qcom_dot8_acc(x6.z,q.z,a0_6); a0_6=qcom_dot8_acc(x6.w,q.w,a0_6);
    a0_7=qcom_dot8_acc(x7.x,q.x,a0_7); a0_7=qcom_dot8_acc(x7.y,q.y,a0_7); a0_7=qcom_dot8_acc(x7.z,q.z,a0_7); a0_7=qcom_dot8_acc(x7.w,q.w,a0_7);
    a0_8=qcom_dot8_acc(x8.x,q.x,a0_8); a0_8=qcom_dot8_acc(x8.y,q.y,a0_8); a0_8=qcom_dot8_acc(x8.z,q.z,a0_8); a0_8=qcom_dot8_acc(x8.w,q.w,a0_8);
    a0_9=qcom_dot8_acc(x9.x,q.x,a0_9); a0_9=qcom_dot8_acc(x9.y,q.y,a0_9); a0_9=qcom_dot8_acc(x9.z,q.z,a0_9); a0_9=qcom_dot8_acc(x9.w,q.w,a0_9);
    a0_10=qcom_dot8_acc(x10.x,q.x,a0_10); a0_10=qcom_dot8_acc(x10.y,q.y,a0_10); a0_10=qcom_dot8_acc(x10.z,q.z,a0_10); a0_10=qcom_dot8_acc(x10.w,q.w,a0_10);
    a0_11=qcom_dot8_acc(x11.x,q.x,a0_11); a0_11=qcom_dot8_acc(x11.y,q.y,a0_11); a0_11=qcom_dot8_acc(x11.z,q.z,a0_11); a0_11=qcom_dot8_acc(x11.w,q.w,a0_11);
    a0_12=qcom_dot8_acc(x12.x,q.x,a0_12); a0_12=qcom_dot8_acc(x12.y,q.y,a0_12); a0_12=qcom_dot8_acc(x12.z,q.z,a0_12); a0_12=qcom_dot8_acc(x12.w,q.w,a0_12);
    a0_13=qcom_dot8_acc(x13.x,q.x,a0_13); a0_13=qcom_dot8_acc(x13.y,q.y,a0_13); a0_13=qcom_dot8_acc(x13.z,q.z,a0_13); a0_13=qcom_dot8_acc(x13.w,q.w,a0_13);
    a0_14=qcom_dot8_acc(x14.x,q.x,a0_14); a0_14=qcom_dot8_acc(x14.y,q.y,a0_14); a0_14=qcom_dot8_acc(x14.z,q.z,a0_14); a0_14=qcom_dot8_acc(x14.w,q.w,a0_14);
    a0_15=qcom_dot8_acc(x15.x,q.x,a0_15); a0_15=qcom_dot8_acc(x15.y,q.y,a0_15); a0_15=qcom_dot8_acc(x15.z,q.z,a0_15); a0_15=qcom_dot8_acc(x15.w,q.w,a0_15);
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
  uint4 x8=X[(8*(K/64)+b)*4+2];
  uint4 x9=X[(9*(K/64)+b)*4+2];
  uint4 x10=X[(10*(K/64)+b)*4+2];
  uint4 x11=X[(11*(K/64)+b)*4+2];
  uint4 x12=X[(12*(K/64)+b)*4+2];
  uint4 x13=X[(13*(K/64)+b)*4+2];
  uint4 x14=X[(14*(K/64)+b)*4+2];
  uint4 x15=X[(15*(K/64)+b)*4+2];
  { uint4 q=v0_1&(uint4)0x0F0F0F0Fu;
    a0_0=qcom_dot8_acc(x0.x,q.x,a0_0); a0_0=qcom_dot8_acc(x0.y,q.y,a0_0); a0_0=qcom_dot8_acc(x0.z,q.z,a0_0); a0_0=qcom_dot8_acc(x0.w,q.w,a0_0);
    a0_1=qcom_dot8_acc(x1.x,q.x,a0_1); a0_1=qcom_dot8_acc(x1.y,q.y,a0_1); a0_1=qcom_dot8_acc(x1.z,q.z,a0_1); a0_1=qcom_dot8_acc(x1.w,q.w,a0_1);
    a0_2=qcom_dot8_acc(x2.x,q.x,a0_2); a0_2=qcom_dot8_acc(x2.y,q.y,a0_2); a0_2=qcom_dot8_acc(x2.z,q.z,a0_2); a0_2=qcom_dot8_acc(x2.w,q.w,a0_2);
    a0_3=qcom_dot8_acc(x3.x,q.x,a0_3); a0_3=qcom_dot8_acc(x3.y,q.y,a0_3); a0_3=qcom_dot8_acc(x3.z,q.z,a0_3); a0_3=qcom_dot8_acc(x3.w,q.w,a0_3);
    a0_4=qcom_dot8_acc(x4.x,q.x,a0_4); a0_4=qcom_dot8_acc(x4.y,q.y,a0_4); a0_4=qcom_dot8_acc(x4.z,q.z,a0_4); a0_4=qcom_dot8_acc(x4.w,q.w,a0_4);
    a0_5=qcom_dot8_acc(x5.x,q.x,a0_5); a0_5=qcom_dot8_acc(x5.y,q.y,a0_5); a0_5=qcom_dot8_acc(x5.z,q.z,a0_5); a0_5=qcom_dot8_acc(x5.w,q.w,a0_5);
    a0_6=qcom_dot8_acc(x6.x,q.x,a0_6); a0_6=qcom_dot8_acc(x6.y,q.y,a0_6); a0_6=qcom_dot8_acc(x6.z,q.z,a0_6); a0_6=qcom_dot8_acc(x6.w,q.w,a0_6);
    a0_7=qcom_dot8_acc(x7.x,q.x,a0_7); a0_7=qcom_dot8_acc(x7.y,q.y,a0_7); a0_7=qcom_dot8_acc(x7.z,q.z,a0_7); a0_7=qcom_dot8_acc(x7.w,q.w,a0_7);
    a0_8=qcom_dot8_acc(x8.x,q.x,a0_8); a0_8=qcom_dot8_acc(x8.y,q.y,a0_8); a0_8=qcom_dot8_acc(x8.z,q.z,a0_8); a0_8=qcom_dot8_acc(x8.w,q.w,a0_8);
    a0_9=qcom_dot8_acc(x9.x,q.x,a0_9); a0_9=qcom_dot8_acc(x9.y,q.y,a0_9); a0_9=qcom_dot8_acc(x9.z,q.z,a0_9); a0_9=qcom_dot8_acc(x9.w,q.w,a0_9);
    a0_10=qcom_dot8_acc(x10.x,q.x,a0_10); a0_10=qcom_dot8_acc(x10.y,q.y,a0_10); a0_10=qcom_dot8_acc(x10.z,q.z,a0_10); a0_10=qcom_dot8_acc(x10.w,q.w,a0_10);
    a0_11=qcom_dot8_acc(x11.x,q.x,a0_11); a0_11=qcom_dot8_acc(x11.y,q.y,a0_11); a0_11=qcom_dot8_acc(x11.z,q.z,a0_11); a0_11=qcom_dot8_acc(x11.w,q.w,a0_11);
    a0_12=qcom_dot8_acc(x12.x,q.x,a0_12); a0_12=qcom_dot8_acc(x12.y,q.y,a0_12); a0_12=qcom_dot8_acc(x12.z,q.z,a0_12); a0_12=qcom_dot8_acc(x12.w,q.w,a0_12);
    a0_13=qcom_dot8_acc(x13.x,q.x,a0_13); a0_13=qcom_dot8_acc(x13.y,q.y,a0_13); a0_13=qcom_dot8_acc(x13.z,q.z,a0_13); a0_13=qcom_dot8_acc(x13.w,q.w,a0_13);
    a0_14=qcom_dot8_acc(x14.x,q.x,a0_14); a0_14=qcom_dot8_acc(x14.y,q.y,a0_14); a0_14=qcom_dot8_acc(x14.z,q.z,a0_14); a0_14=qcom_dot8_acc(x14.w,q.w,a0_14);
    a0_15=qcom_dot8_acc(x15.x,q.x,a0_15); a0_15=qcom_dot8_acc(x15.y,q.y,a0_15); a0_15=qcom_dot8_acc(x15.z,q.z,a0_15); a0_15=qcom_dot8_acc(x15.w,q.w,a0_15);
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
  uint4 x8=X[(8*(K/64)+b)*4+3];
  uint4 x9=X[(9*(K/64)+b)*4+3];
  uint4 x10=X[(10*(K/64)+b)*4+3];
  uint4 x11=X[(11*(K/64)+b)*4+3];
  uint4 x12=X[(12*(K/64)+b)*4+3];
  uint4 x13=X[(13*(K/64)+b)*4+3];
  uint4 x14=X[(14*(K/64)+b)*4+3];
  uint4 x15=X[(15*(K/64)+b)*4+3];
  { uint4 q=(v0_1>>4)&(uint4)0x0F0F0F0Fu;
    a0_0=qcom_dot8_acc(x0.x,q.x,a0_0); a0_0=qcom_dot8_acc(x0.y,q.y,a0_0); a0_0=qcom_dot8_acc(x0.z,q.z,a0_0); a0_0=qcom_dot8_acc(x0.w,q.w,a0_0);
    a0_1=qcom_dot8_acc(x1.x,q.x,a0_1); a0_1=qcom_dot8_acc(x1.y,q.y,a0_1); a0_1=qcom_dot8_acc(x1.z,q.z,a0_1); a0_1=qcom_dot8_acc(x1.w,q.w,a0_1);
    a0_2=qcom_dot8_acc(x2.x,q.x,a0_2); a0_2=qcom_dot8_acc(x2.y,q.y,a0_2); a0_2=qcom_dot8_acc(x2.z,q.z,a0_2); a0_2=qcom_dot8_acc(x2.w,q.w,a0_2);
    a0_3=qcom_dot8_acc(x3.x,q.x,a0_3); a0_3=qcom_dot8_acc(x3.y,q.y,a0_3); a0_3=qcom_dot8_acc(x3.z,q.z,a0_3); a0_3=qcom_dot8_acc(x3.w,q.w,a0_3);
    a0_4=qcom_dot8_acc(x4.x,q.x,a0_4); a0_4=qcom_dot8_acc(x4.y,q.y,a0_4); a0_4=qcom_dot8_acc(x4.z,q.z,a0_4); a0_4=qcom_dot8_acc(x4.w,q.w,a0_4);
    a0_5=qcom_dot8_acc(x5.x,q.x,a0_5); a0_5=qcom_dot8_acc(x5.y,q.y,a0_5); a0_5=qcom_dot8_acc(x5.z,q.z,a0_5); a0_5=qcom_dot8_acc(x5.w,q.w,a0_5);
    a0_6=qcom_dot8_acc(x6.x,q.x,a0_6); a0_6=qcom_dot8_acc(x6.y,q.y,a0_6); a0_6=qcom_dot8_acc(x6.z,q.z,a0_6); a0_6=qcom_dot8_acc(x6.w,q.w,a0_6);
    a0_7=qcom_dot8_acc(x7.x,q.x,a0_7); a0_7=qcom_dot8_acc(x7.y,q.y,a0_7); a0_7=qcom_dot8_acc(x7.z,q.z,a0_7); a0_7=qcom_dot8_acc(x7.w,q.w,a0_7);
    a0_8=qcom_dot8_acc(x8.x,q.x,a0_8); a0_8=qcom_dot8_acc(x8.y,q.y,a0_8); a0_8=qcom_dot8_acc(x8.z,q.z,a0_8); a0_8=qcom_dot8_acc(x8.w,q.w,a0_8);
    a0_9=qcom_dot8_acc(x9.x,q.x,a0_9); a0_9=qcom_dot8_acc(x9.y,q.y,a0_9); a0_9=qcom_dot8_acc(x9.z,q.z,a0_9); a0_9=qcom_dot8_acc(x9.w,q.w,a0_9);
    a0_10=qcom_dot8_acc(x10.x,q.x,a0_10); a0_10=qcom_dot8_acc(x10.y,q.y,a0_10); a0_10=qcom_dot8_acc(x10.z,q.z,a0_10); a0_10=qcom_dot8_acc(x10.w,q.w,a0_10);
    a0_11=qcom_dot8_acc(x11.x,q.x,a0_11); a0_11=qcom_dot8_acc(x11.y,q.y,a0_11); a0_11=qcom_dot8_acc(x11.z,q.z,a0_11); a0_11=qcom_dot8_acc(x11.w,q.w,a0_11);
    a0_12=qcom_dot8_acc(x12.x,q.x,a0_12); a0_12=qcom_dot8_acc(x12.y,q.y,a0_12); a0_12=qcom_dot8_acc(x12.z,q.z,a0_12); a0_12=qcom_dot8_acc(x12.w,q.w,a0_12);
    a0_13=qcom_dot8_acc(x13.x,q.x,a0_13); a0_13=qcom_dot8_acc(x13.y,q.y,a0_13); a0_13=qcom_dot8_acc(x13.z,q.z,a0_13); a0_13=qcom_dot8_acc(x13.w,q.w,a0_13);
    a0_14=qcom_dot8_acc(x14.x,q.x,a0_14); a0_14=qcom_dot8_acc(x14.y,q.y,a0_14); a0_14=qcom_dot8_acc(x14.z,q.z,a0_14); a0_14=qcom_dot8_acc(x14.w,q.w,a0_14);
    a0_15=qcom_dot8_acc(x15.x,q.x,a0_15); a0_15=qcom_dot8_acc(x15.y,q.y,a0_15); a0_15=qcom_dot8_acc(x15.z,q.z,a0_15); a0_15=qcom_dot8_acc(x15.w,q.w,a0_15);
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
  float2 xd8=XD[8*(K/64)+b];
  float2 xd9=XD[9*(K/64)+b];
  float2 xd10=XD[10*(K/64)+b];
  float2 xd11=XD[11*(K/64)+b];
  float2 xd12=XD[12*(K/64)+b];
  float2 xd13=XD[13*(K/64)+b];
  float2 xd14=XD[14*(K/64)+b];
  float2 xd15=XD[15*(K/64)+b];
  { float2 dm=convert_float2(DM[b*M+0*MR+t]);
    f0_0=mad(dm.x*xd0.x,(float)a0_0,mad(dm.y,xd0.y,f0_0));
    f0_1=mad(dm.x*xd1.x,(float)a0_1,mad(dm.y,xd1.y,f0_1));
    f0_2=mad(dm.x*xd2.x,(float)a0_2,mad(dm.y,xd2.y,f0_2));
    f0_3=mad(dm.x*xd3.x,(float)a0_3,mad(dm.y,xd3.y,f0_3));
    f0_4=mad(dm.x*xd4.x,(float)a0_4,mad(dm.y,xd4.y,f0_4));
    f0_5=mad(dm.x*xd5.x,(float)a0_5,mad(dm.y,xd5.y,f0_5));
    f0_6=mad(dm.x*xd6.x,(float)a0_6,mad(dm.y,xd6.y,f0_6));
    f0_7=mad(dm.x*xd7.x,(float)a0_7,mad(dm.y,xd7.y,f0_7));
    f0_8=mad(dm.x*xd8.x,(float)a0_8,mad(dm.y,xd8.y,f0_8));
    f0_9=mad(dm.x*xd9.x,(float)a0_9,mad(dm.y,xd9.y,f0_9));
    f0_10=mad(dm.x*xd10.x,(float)a0_10,mad(dm.y,xd10.y,f0_10));
    f0_11=mad(dm.x*xd11.x,(float)a0_11,mad(dm.y,xd11.y,f0_11));
    f0_12=mad(dm.x*xd12.x,(float)a0_12,mad(dm.y,xd12.y,f0_12));
    f0_13=mad(dm.x*xd13.x,(float)a0_13,mad(dm.y,xd13.y,f0_13));
    f0_14=mad(dm.x*xd14.x,(float)a0_14,mad(dm.y,xd14.y,f0_14));
    f0_15=mad(dm.x*xd15.x,(float)a0_15,mad(dm.y,xd15.y,f0_15));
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
