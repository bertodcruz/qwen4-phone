#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_qcom_dot_product8 : enable
#ifndef XQ
#define XQ __constant
#endif
#define MR (M/2)
__kernel __attribute__((reqd_work_group_size(WGS,1,1))) void gemm(__global const uint4* restrict W, XQ const uint4* restrict X, __global const half2* restrict DM, __global float* restrict Y, XQ const float2* restrict XD){
 const int ng=get_global_id(0)%2, t=get_global_id(0)/2; X+=ng*8*(K/64)*4; Y+=ng*8*M; XD+=ng*8*(K/64);
 float acc0_0=0.f,acc0_1=0.f,acc0_2=0.f,acc0_3=0.f,acc0_4=0.f,acc0_5=0.f,acc0_6=0.f,acc0_7=0.f;
 float acc1_0=0.f,acc1_1=0.f,acc1_2=0.f,acc1_3=0.f,acc1_4=0.f,acc1_5=0.f,acc1_6=0.f,acc1_7=0.f;
 for(int b=0;b<K/64;b++){
  float2 dm0=convert_float2(DM[b*M+0*MR+t]);
  uint4 v0_0=W[(b*M+0*MR+t)*2];
  uint4 v0_1=W[(b*M+0*MR+t)*2+1];
  float2 dm1=convert_float2(DM[b*M+1*MR+t]);
  uint4 v1_0=W[(b*M+1*MR+t)*2];
  uint4 v1_1=W[(b*M+1*MR+t)*2+1];
  uint4 q0_0=v0_0&(uint4)0x0F0F0F0Fu, q0_1=(v0_0>>4)&(uint4)0x0F0F0F0Fu, q0_2=v0_1&(uint4)0x0F0F0F0Fu, q0_3=(v0_1>>4)&(uint4)0x0F0F0F0Fu;
  uint4 q1_0=v1_0&(uint4)0x0F0F0F0Fu, q1_1=(v1_0>>4)&(uint4)0x0F0F0F0Fu, q1_2=v1_1&(uint4)0x0F0F0F0Fu, q1_3=(v1_1>>4)&(uint4)0x0F0F0F0Fu;
  { XQ const uint4* xp=X+(0*(K/64)+b)*4; uint4 x0=xp[0],x1=xp[1],x2=xp[2],x3=xp[3]; float2 xd=XD[0*(K/64)+b];
    { int t0=0,t1=0; t0=qcom_dot8_acc(x0.x,q0_0.x,t0); t1=qcom_dot8_acc(x0.y,q0_0.y,t1); t0=qcom_dot8_acc(x0.z,q0_0.z,t0); t1=qcom_dot8_acc(x0.w,q0_0.w,t1); t0=qcom_dot8_acc(x1.x,q0_1.x,t0); t1=qcom_dot8_acc(x1.y,q0_1.y,t1); t0=qcom_dot8_acc(x1.z,q0_1.z,t0); t1=qcom_dot8_acc(x1.w,q0_1.w,t1); t0=qcom_dot8_acc(x2.x,q0_2.x,t0); t1=qcom_dot8_acc(x2.y,q0_2.y,t1); t0=qcom_dot8_acc(x2.z,q0_2.z,t0); t1=qcom_dot8_acc(x2.w,q0_2.w,t1); t0=qcom_dot8_acc(x3.x,q0_3.x,t0); t1=qcom_dot8_acc(x3.y,q0_3.y,t1); t0=qcom_dot8_acc(x3.z,q0_3.z,t0); t1=qcom_dot8_acc(x3.w,q0_3.w,t1); acc0_0=mad(dm0.x*xd.x,(float)(t0+t1),mad(dm0.y,xd.y,acc0_0)); }
    { int t0=0,t1=0; t0=qcom_dot8_acc(x0.x,q1_0.x,t0); t1=qcom_dot8_acc(x0.y,q1_0.y,t1); t0=qcom_dot8_acc(x0.z,q1_0.z,t0); t1=qcom_dot8_acc(x0.w,q1_0.w,t1); t0=qcom_dot8_acc(x1.x,q1_1.x,t0); t1=qcom_dot8_acc(x1.y,q1_1.y,t1); t0=qcom_dot8_acc(x1.z,q1_1.z,t0); t1=qcom_dot8_acc(x1.w,q1_1.w,t1); t0=qcom_dot8_acc(x2.x,q1_2.x,t0); t1=qcom_dot8_acc(x2.y,q1_2.y,t1); t0=qcom_dot8_acc(x2.z,q1_2.z,t0); t1=qcom_dot8_acc(x2.w,q1_2.w,t1); t0=qcom_dot8_acc(x3.x,q1_3.x,t0); t1=qcom_dot8_acc(x3.y,q1_3.y,t1); t0=qcom_dot8_acc(x3.z,q1_3.z,t0); t1=qcom_dot8_acc(x3.w,q1_3.w,t1); acc1_0=mad(dm1.x*xd.x,(float)(t0+t1),mad(dm1.y,xd.y,acc1_0)); }
  }
  { XQ const uint4* xp=X+(1*(K/64)+b)*4; uint4 x0=xp[0],x1=xp[1],x2=xp[2],x3=xp[3]; float2 xd=XD[1*(K/64)+b];
    { int t0=0,t1=0; t0=qcom_dot8_acc(x0.x,q0_0.x,t0); t1=qcom_dot8_acc(x0.y,q0_0.y,t1); t0=qcom_dot8_acc(x0.z,q0_0.z,t0); t1=qcom_dot8_acc(x0.w,q0_0.w,t1); t0=qcom_dot8_acc(x1.x,q0_1.x,t0); t1=qcom_dot8_acc(x1.y,q0_1.y,t1); t0=qcom_dot8_acc(x1.z,q0_1.z,t0); t1=qcom_dot8_acc(x1.w,q0_1.w,t1); t0=qcom_dot8_acc(x2.x,q0_2.x,t0); t1=qcom_dot8_acc(x2.y,q0_2.y,t1); t0=qcom_dot8_acc(x2.z,q0_2.z,t0); t1=qcom_dot8_acc(x2.w,q0_2.w,t1); t0=qcom_dot8_acc(x3.x,q0_3.x,t0); t1=qcom_dot8_acc(x3.y,q0_3.y,t1); t0=qcom_dot8_acc(x3.z,q0_3.z,t0); t1=qcom_dot8_acc(x3.w,q0_3.w,t1); acc0_1=mad(dm0.x*xd.x,(float)(t0+t1),mad(dm0.y,xd.y,acc0_1)); }
    { int t0=0,t1=0; t0=qcom_dot8_acc(x0.x,q1_0.x,t0); t1=qcom_dot8_acc(x0.y,q1_0.y,t1); t0=qcom_dot8_acc(x0.z,q1_0.z,t0); t1=qcom_dot8_acc(x0.w,q1_0.w,t1); t0=qcom_dot8_acc(x1.x,q1_1.x,t0); t1=qcom_dot8_acc(x1.y,q1_1.y,t1); t0=qcom_dot8_acc(x1.z,q1_1.z,t0); t1=qcom_dot8_acc(x1.w,q1_1.w,t1); t0=qcom_dot8_acc(x2.x,q1_2.x,t0); t1=qcom_dot8_acc(x2.y,q1_2.y,t1); t0=qcom_dot8_acc(x2.z,q1_2.z,t0); t1=qcom_dot8_acc(x2.w,q1_2.w,t1); t0=qcom_dot8_acc(x3.x,q1_3.x,t0); t1=qcom_dot8_acc(x3.y,q1_3.y,t1); t0=qcom_dot8_acc(x3.z,q1_3.z,t0); t1=qcom_dot8_acc(x3.w,q1_3.w,t1); acc1_1=mad(dm1.x*xd.x,(float)(t0+t1),mad(dm1.y,xd.y,acc1_1)); }
  }
  { XQ const uint4* xp=X+(2*(K/64)+b)*4; uint4 x0=xp[0],x1=xp[1],x2=xp[2],x3=xp[3]; float2 xd=XD[2*(K/64)+b];
    { int t0=0,t1=0; t0=qcom_dot8_acc(x0.x,q0_0.x,t0); t1=qcom_dot8_acc(x0.y,q0_0.y,t1); t0=qcom_dot8_acc(x0.z,q0_0.z,t0); t1=qcom_dot8_acc(x0.w,q0_0.w,t1); t0=qcom_dot8_acc(x1.x,q0_1.x,t0); t1=qcom_dot8_acc(x1.y,q0_1.y,t1); t0=qcom_dot8_acc(x1.z,q0_1.z,t0); t1=qcom_dot8_acc(x1.w,q0_1.w,t1); t0=qcom_dot8_acc(x2.x,q0_2.x,t0); t1=qcom_dot8_acc(x2.y,q0_2.y,t1); t0=qcom_dot8_acc(x2.z,q0_2.z,t0); t1=qcom_dot8_acc(x2.w,q0_2.w,t1); t0=qcom_dot8_acc(x3.x,q0_3.x,t0); t1=qcom_dot8_acc(x3.y,q0_3.y,t1); t0=qcom_dot8_acc(x3.z,q0_3.z,t0); t1=qcom_dot8_acc(x3.w,q0_3.w,t1); acc0_2=mad(dm0.x*xd.x,(float)(t0+t1),mad(dm0.y,xd.y,acc0_2)); }
    { int t0=0,t1=0; t0=qcom_dot8_acc(x0.x,q1_0.x,t0); t1=qcom_dot8_acc(x0.y,q1_0.y,t1); t0=qcom_dot8_acc(x0.z,q1_0.z,t0); t1=qcom_dot8_acc(x0.w,q1_0.w,t1); t0=qcom_dot8_acc(x1.x,q1_1.x,t0); t1=qcom_dot8_acc(x1.y,q1_1.y,t1); t0=qcom_dot8_acc(x1.z,q1_1.z,t0); t1=qcom_dot8_acc(x1.w,q1_1.w,t1); t0=qcom_dot8_acc(x2.x,q1_2.x,t0); t1=qcom_dot8_acc(x2.y,q1_2.y,t1); t0=qcom_dot8_acc(x2.z,q1_2.z,t0); t1=qcom_dot8_acc(x2.w,q1_2.w,t1); t0=qcom_dot8_acc(x3.x,q1_3.x,t0); t1=qcom_dot8_acc(x3.y,q1_3.y,t1); t0=qcom_dot8_acc(x3.z,q1_3.z,t0); t1=qcom_dot8_acc(x3.w,q1_3.w,t1); acc1_2=mad(dm1.x*xd.x,(float)(t0+t1),mad(dm1.y,xd.y,acc1_2)); }
  }
  { XQ const uint4* xp=X+(3*(K/64)+b)*4; uint4 x0=xp[0],x1=xp[1],x2=xp[2],x3=xp[3]; float2 xd=XD[3*(K/64)+b];
    { int t0=0,t1=0; t0=qcom_dot8_acc(x0.x,q0_0.x,t0); t1=qcom_dot8_acc(x0.y,q0_0.y,t1); t0=qcom_dot8_acc(x0.z,q0_0.z,t0); t1=qcom_dot8_acc(x0.w,q0_0.w,t1); t0=qcom_dot8_acc(x1.x,q0_1.x,t0); t1=qcom_dot8_acc(x1.y,q0_1.y,t1); t0=qcom_dot8_acc(x1.z,q0_1.z,t0); t1=qcom_dot8_acc(x1.w,q0_1.w,t1); t0=qcom_dot8_acc(x2.x,q0_2.x,t0); t1=qcom_dot8_acc(x2.y,q0_2.y,t1); t0=qcom_dot8_acc(x2.z,q0_2.z,t0); t1=qcom_dot8_acc(x2.w,q0_2.w,t1); t0=qcom_dot8_acc(x3.x,q0_3.x,t0); t1=qcom_dot8_acc(x3.y,q0_3.y,t1); t0=qcom_dot8_acc(x3.z,q0_3.z,t0); t1=qcom_dot8_acc(x3.w,q0_3.w,t1); acc0_3=mad(dm0.x*xd.x,(float)(t0+t1),mad(dm0.y,xd.y,acc0_3)); }
    { int t0=0,t1=0; t0=qcom_dot8_acc(x0.x,q1_0.x,t0); t1=qcom_dot8_acc(x0.y,q1_0.y,t1); t0=qcom_dot8_acc(x0.z,q1_0.z,t0); t1=qcom_dot8_acc(x0.w,q1_0.w,t1); t0=qcom_dot8_acc(x1.x,q1_1.x,t0); t1=qcom_dot8_acc(x1.y,q1_1.y,t1); t0=qcom_dot8_acc(x1.z,q1_1.z,t0); t1=qcom_dot8_acc(x1.w,q1_1.w,t1); t0=qcom_dot8_acc(x2.x,q1_2.x,t0); t1=qcom_dot8_acc(x2.y,q1_2.y,t1); t0=qcom_dot8_acc(x2.z,q1_2.z,t0); t1=qcom_dot8_acc(x2.w,q1_2.w,t1); t0=qcom_dot8_acc(x3.x,q1_3.x,t0); t1=qcom_dot8_acc(x3.y,q1_3.y,t1); t0=qcom_dot8_acc(x3.z,q1_3.z,t0); t1=qcom_dot8_acc(x3.w,q1_3.w,t1); acc1_3=mad(dm1.x*xd.x,(float)(t0+t1),mad(dm1.y,xd.y,acc1_3)); }
  }
  { XQ const uint4* xp=X+(4*(K/64)+b)*4; uint4 x0=xp[0],x1=xp[1],x2=xp[2],x3=xp[3]; float2 xd=XD[4*(K/64)+b];
    { int t0=0,t1=0; t0=qcom_dot8_acc(x0.x,q0_0.x,t0); t1=qcom_dot8_acc(x0.y,q0_0.y,t1); t0=qcom_dot8_acc(x0.z,q0_0.z,t0); t1=qcom_dot8_acc(x0.w,q0_0.w,t1); t0=qcom_dot8_acc(x1.x,q0_1.x,t0); t1=qcom_dot8_acc(x1.y,q0_1.y,t1); t0=qcom_dot8_acc(x1.z,q0_1.z,t0); t1=qcom_dot8_acc(x1.w,q0_1.w,t1); t0=qcom_dot8_acc(x2.x,q0_2.x,t0); t1=qcom_dot8_acc(x2.y,q0_2.y,t1); t0=qcom_dot8_acc(x2.z,q0_2.z,t0); t1=qcom_dot8_acc(x2.w,q0_2.w,t1); t0=qcom_dot8_acc(x3.x,q0_3.x,t0); t1=qcom_dot8_acc(x3.y,q0_3.y,t1); t0=qcom_dot8_acc(x3.z,q0_3.z,t0); t1=qcom_dot8_acc(x3.w,q0_3.w,t1); acc0_4=mad(dm0.x*xd.x,(float)(t0+t1),mad(dm0.y,xd.y,acc0_4)); }
    { int t0=0,t1=0; t0=qcom_dot8_acc(x0.x,q1_0.x,t0); t1=qcom_dot8_acc(x0.y,q1_0.y,t1); t0=qcom_dot8_acc(x0.z,q1_0.z,t0); t1=qcom_dot8_acc(x0.w,q1_0.w,t1); t0=qcom_dot8_acc(x1.x,q1_1.x,t0); t1=qcom_dot8_acc(x1.y,q1_1.y,t1); t0=qcom_dot8_acc(x1.z,q1_1.z,t0); t1=qcom_dot8_acc(x1.w,q1_1.w,t1); t0=qcom_dot8_acc(x2.x,q1_2.x,t0); t1=qcom_dot8_acc(x2.y,q1_2.y,t1); t0=qcom_dot8_acc(x2.z,q1_2.z,t0); t1=qcom_dot8_acc(x2.w,q1_2.w,t1); t0=qcom_dot8_acc(x3.x,q1_3.x,t0); t1=qcom_dot8_acc(x3.y,q1_3.y,t1); t0=qcom_dot8_acc(x3.z,q1_3.z,t0); t1=qcom_dot8_acc(x3.w,q1_3.w,t1); acc1_4=mad(dm1.x*xd.x,(float)(t0+t1),mad(dm1.y,xd.y,acc1_4)); }
  }
  { XQ const uint4* xp=X+(5*(K/64)+b)*4; uint4 x0=xp[0],x1=xp[1],x2=xp[2],x3=xp[3]; float2 xd=XD[5*(K/64)+b];
    { int t0=0,t1=0; t0=qcom_dot8_acc(x0.x,q0_0.x,t0); t1=qcom_dot8_acc(x0.y,q0_0.y,t1); t0=qcom_dot8_acc(x0.z,q0_0.z,t0); t1=qcom_dot8_acc(x0.w,q0_0.w,t1); t0=qcom_dot8_acc(x1.x,q0_1.x,t0); t1=qcom_dot8_acc(x1.y,q0_1.y,t1); t0=qcom_dot8_acc(x1.z,q0_1.z,t0); t1=qcom_dot8_acc(x1.w,q0_1.w,t1); t0=qcom_dot8_acc(x2.x,q0_2.x,t0); t1=qcom_dot8_acc(x2.y,q0_2.y,t1); t0=qcom_dot8_acc(x2.z,q0_2.z,t0); t1=qcom_dot8_acc(x2.w,q0_2.w,t1); t0=qcom_dot8_acc(x3.x,q0_3.x,t0); t1=qcom_dot8_acc(x3.y,q0_3.y,t1); t0=qcom_dot8_acc(x3.z,q0_3.z,t0); t1=qcom_dot8_acc(x3.w,q0_3.w,t1); acc0_5=mad(dm0.x*xd.x,(float)(t0+t1),mad(dm0.y,xd.y,acc0_5)); }
    { int t0=0,t1=0; t0=qcom_dot8_acc(x0.x,q1_0.x,t0); t1=qcom_dot8_acc(x0.y,q1_0.y,t1); t0=qcom_dot8_acc(x0.z,q1_0.z,t0); t1=qcom_dot8_acc(x0.w,q1_0.w,t1); t0=qcom_dot8_acc(x1.x,q1_1.x,t0); t1=qcom_dot8_acc(x1.y,q1_1.y,t1); t0=qcom_dot8_acc(x1.z,q1_1.z,t0); t1=qcom_dot8_acc(x1.w,q1_1.w,t1); t0=qcom_dot8_acc(x2.x,q1_2.x,t0); t1=qcom_dot8_acc(x2.y,q1_2.y,t1); t0=qcom_dot8_acc(x2.z,q1_2.z,t0); t1=qcom_dot8_acc(x2.w,q1_2.w,t1); t0=qcom_dot8_acc(x3.x,q1_3.x,t0); t1=qcom_dot8_acc(x3.y,q1_3.y,t1); t0=qcom_dot8_acc(x3.z,q1_3.z,t0); t1=qcom_dot8_acc(x3.w,q1_3.w,t1); acc1_5=mad(dm1.x*xd.x,(float)(t0+t1),mad(dm1.y,xd.y,acc1_5)); }
  }
  { XQ const uint4* xp=X+(6*(K/64)+b)*4; uint4 x0=xp[0],x1=xp[1],x2=xp[2],x3=xp[3]; float2 xd=XD[6*(K/64)+b];
    { int t0=0,t1=0; t0=qcom_dot8_acc(x0.x,q0_0.x,t0); t1=qcom_dot8_acc(x0.y,q0_0.y,t1); t0=qcom_dot8_acc(x0.z,q0_0.z,t0); t1=qcom_dot8_acc(x0.w,q0_0.w,t1); t0=qcom_dot8_acc(x1.x,q0_1.x,t0); t1=qcom_dot8_acc(x1.y,q0_1.y,t1); t0=qcom_dot8_acc(x1.z,q0_1.z,t0); t1=qcom_dot8_acc(x1.w,q0_1.w,t1); t0=qcom_dot8_acc(x2.x,q0_2.x,t0); t1=qcom_dot8_acc(x2.y,q0_2.y,t1); t0=qcom_dot8_acc(x2.z,q0_2.z,t0); t1=qcom_dot8_acc(x2.w,q0_2.w,t1); t0=qcom_dot8_acc(x3.x,q0_3.x,t0); t1=qcom_dot8_acc(x3.y,q0_3.y,t1); t0=qcom_dot8_acc(x3.z,q0_3.z,t0); t1=qcom_dot8_acc(x3.w,q0_3.w,t1); acc0_6=mad(dm0.x*xd.x,(float)(t0+t1),mad(dm0.y,xd.y,acc0_6)); }
    { int t0=0,t1=0; t0=qcom_dot8_acc(x0.x,q1_0.x,t0); t1=qcom_dot8_acc(x0.y,q1_0.y,t1); t0=qcom_dot8_acc(x0.z,q1_0.z,t0); t1=qcom_dot8_acc(x0.w,q1_0.w,t1); t0=qcom_dot8_acc(x1.x,q1_1.x,t0); t1=qcom_dot8_acc(x1.y,q1_1.y,t1); t0=qcom_dot8_acc(x1.z,q1_1.z,t0); t1=qcom_dot8_acc(x1.w,q1_1.w,t1); t0=qcom_dot8_acc(x2.x,q1_2.x,t0); t1=qcom_dot8_acc(x2.y,q1_2.y,t1); t0=qcom_dot8_acc(x2.z,q1_2.z,t0); t1=qcom_dot8_acc(x2.w,q1_2.w,t1); t0=qcom_dot8_acc(x3.x,q1_3.x,t0); t1=qcom_dot8_acc(x3.y,q1_3.y,t1); t0=qcom_dot8_acc(x3.z,q1_3.z,t0); t1=qcom_dot8_acc(x3.w,q1_3.w,t1); acc1_6=mad(dm1.x*xd.x,(float)(t0+t1),mad(dm1.y,xd.y,acc1_6)); }
  }
  { XQ const uint4* xp=X+(7*(K/64)+b)*4; uint4 x0=xp[0],x1=xp[1],x2=xp[2],x3=xp[3]; float2 xd=XD[7*(K/64)+b];
    { int t0=0,t1=0; t0=qcom_dot8_acc(x0.x,q0_0.x,t0); t1=qcom_dot8_acc(x0.y,q0_0.y,t1); t0=qcom_dot8_acc(x0.z,q0_0.z,t0); t1=qcom_dot8_acc(x0.w,q0_0.w,t1); t0=qcom_dot8_acc(x1.x,q0_1.x,t0); t1=qcom_dot8_acc(x1.y,q0_1.y,t1); t0=qcom_dot8_acc(x1.z,q0_1.z,t0); t1=qcom_dot8_acc(x1.w,q0_1.w,t1); t0=qcom_dot8_acc(x2.x,q0_2.x,t0); t1=qcom_dot8_acc(x2.y,q0_2.y,t1); t0=qcom_dot8_acc(x2.z,q0_2.z,t0); t1=qcom_dot8_acc(x2.w,q0_2.w,t1); t0=qcom_dot8_acc(x3.x,q0_3.x,t0); t1=qcom_dot8_acc(x3.y,q0_3.y,t1); t0=qcom_dot8_acc(x3.z,q0_3.z,t0); t1=qcom_dot8_acc(x3.w,q0_3.w,t1); acc0_7=mad(dm0.x*xd.x,(float)(t0+t1),mad(dm0.y,xd.y,acc0_7)); }
    { int t0=0,t1=0; t0=qcom_dot8_acc(x0.x,q1_0.x,t0); t1=qcom_dot8_acc(x0.y,q1_0.y,t1); t0=qcom_dot8_acc(x0.z,q1_0.z,t0); t1=qcom_dot8_acc(x0.w,q1_0.w,t1); t0=qcom_dot8_acc(x1.x,q1_1.x,t0); t1=qcom_dot8_acc(x1.y,q1_1.y,t1); t0=qcom_dot8_acc(x1.z,q1_1.z,t0); t1=qcom_dot8_acc(x1.w,q1_1.w,t1); t0=qcom_dot8_acc(x2.x,q1_2.x,t0); t1=qcom_dot8_acc(x2.y,q1_2.y,t1); t0=qcom_dot8_acc(x2.z,q1_2.z,t0); t1=qcom_dot8_acc(x2.w,q1_2.w,t1); t0=qcom_dot8_acc(x3.x,q1_3.x,t0); t1=qcom_dot8_acc(x3.y,q1_3.y,t1); t0=qcom_dot8_acc(x3.z,q1_3.z,t0); t1=qcom_dot8_acc(x3.w,q1_3.w,t1); acc1_7=mad(dm1.x*xd.x,(float)(t0+t1),mad(dm1.y,xd.y,acc1_7)); }
  }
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
}
__kernel void empty(__global float* y){}
__kernel void stream(__global const uint4* restrict W, __global uint* restrict Y, int C){ const int t=get_global_id(0),T=get_global_size(0); uint4 s=(uint4)0; for(int c=0;c<C;c++) s^=W[c*T+t]; Y[t]=s.x^s.y^s.z^s.w; }
