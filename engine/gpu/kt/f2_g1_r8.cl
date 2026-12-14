#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_qcom_dot_product8 : enable
#define MR (M/8)
#define NGR (N/1)
__kernel __attribute__((reqd_work_group_size(WGS,1,1))) void gemm(__global const uint4* restrict W, __global const uint4* restrict X, __global const half2* restrict DM, __global float* restrict Y, __global const float2* restrict XD){
 const int ng=get_global_id(0)%NGR, t=get_global_id(0)/NGR; X+=ng*1*(K/64)*4; XD+=ng*1*(K/64); Y+=ng*1*M;
 float f0_0=0.f;
 float f1_0=0.f;
 float f2_0=0.f;
 float f3_0=0.f;
 float f4_0=0.f;
 float f5_0=0.f;
 float f6_0=0.f;
 float f7_0=0.f;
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
  int a0_0=0;
  int a1_0=0;
  int a2_0=0;
  int a3_0=0;
  int a4_0=0;
  int a5_0=0;
  int a6_0=0;
  int a7_0=0;
  {
  uint4 x0=X[(0*(K/64)+b)*4+0];
  { uint4 q=v0_0&(uint4)0x0F0F0F0Fu;
    a0_0=qcom_dot8_acc(x0.x,q.x,a0_0); a0_0=qcom_dot8_acc(x0.y,q.y,a0_0); a0_0=qcom_dot8_acc(x0.z,q.z,a0_0); a0_0=qcom_dot8_acc(x0.w,q.w,a0_0);
  }
  { uint4 q=v1_0&(uint4)0x0F0F0F0Fu;
    a1_0=qcom_dot8_acc(x0.x,q.x,a1_0); a1_0=qcom_dot8_acc(x0.y,q.y,a1_0); a1_0=qcom_dot8_acc(x0.z,q.z,a1_0); a1_0=qcom_dot8_acc(x0.w,q.w,a1_0);
  }
  { uint4 q=v2_0&(uint4)0x0F0F0F0Fu;
    a2_0=qcom_dot8_acc(x0.x,q.x,a2_0); a2_0=qcom_dot8_acc(x0.y,q.y,a2_0); a2_0=qcom_dot8_acc(x0.z,q.z,a2_0); a2_0=qcom_dot8_acc(x0.w,q.w,a2_0);
  }
  { uint4 q=v3_0&(uint4)0x0F0F0F0Fu;
    a3_0=qcom_dot8_acc(x0.x,q.x,a3_0); a3_0=qcom_dot8_acc(x0.y,q.y,a3_0); a3_0=qcom_dot8_acc(x0.z,q.z,a3_0); a3_0=qcom_dot8_acc(x0.w,q.w,a3_0);
  }
  { uint4 q=v4_0&(uint4)0x0F0F0F0Fu;
    a4_0=qcom_dot8_acc(x0.x,q.x,a4_0); a4_0=qcom_dot8_acc(x0.y,q.y,a4_0); a4_0=qcom_dot8_acc(x0.z,q.z,a4_0); a4_0=qcom_dot8_acc(x0.w,q.w,a4_0);
  }
  { uint4 q=v5_0&(uint4)0x0F0F0F0Fu;
    a5_0=qcom_dot8_acc(x0.x,q.x,a5_0); a5_0=qcom_dot8_acc(x0.y,q.y,a5_0); a5_0=qcom_dot8_acc(x0.z,q.z,a5_0); a5_0=qcom_dot8_acc(x0.w,q.w,a5_0);
  }
  { uint4 q=v6_0&(uint4)0x0F0F0F0Fu;
    a6_0=qcom_dot8_acc(x0.x,q.x,a6_0); a6_0=qcom_dot8_acc(x0.y,q.y,a6_0); a6_0=qcom_dot8_acc(x0.z,q.z,a6_0); a6_0=qcom_dot8_acc(x0.w,q.w,a6_0);
  }
  { uint4 q=v7_0&(uint4)0x0F0F0F0Fu;
    a7_0=qcom_dot8_acc(x0.x,q.x,a7_0); a7_0=qcom_dot8_acc(x0.y,q.y,a7_0); a7_0=qcom_dot8_acc(x0.z,q.z,a7_0); a7_0=qcom_dot8_acc(x0.w,q.w,a7_0);
  }
  }
  {
  uint4 x0=X[(0*(K/64)+b)*4+1];
  { uint4 q=(v0_0>>4)&(uint4)0x0F0F0F0Fu;
    a0_0=qcom_dot8_acc(x0.x,q.x,a0_0); a0_0=qcom_dot8_acc(x0.y,q.y,a0_0); a0_0=qcom_dot8_acc(x0.z,q.z,a0_0); a0_0=qcom_dot8_acc(x0.w,q.w,a0_0);
  }
  { uint4 q=(v1_0>>4)&(uint4)0x0F0F0F0Fu;
    a1_0=qcom_dot8_acc(x0.x,q.x,a1_0); a1_0=qcom_dot8_acc(x0.y,q.y,a1_0); a1_0=qcom_dot8_acc(x0.z,q.z,a1_0); a1_0=qcom_dot8_acc(x0.w,q.w,a1_0);
  }
  { uint4 q=(v2_0>>4)&(uint4)0x0F0F0F0Fu;
    a2_0=qcom_dot8_acc(x0.x,q.x,a2_0); a2_0=qcom_dot8_acc(x0.y,q.y,a2_0); a2_0=qcom_dot8_acc(x0.z,q.z,a2_0); a2_0=qcom_dot8_acc(x0.w,q.w,a2_0);
  }
  { uint4 q=(v3_0>>4)&(uint4)0x0F0F0F0Fu;
    a3_0=qcom_dot8_acc(x0.x,q.x,a3_0); a3_0=qcom_dot8_acc(x0.y,q.y,a3_0); a3_0=qcom_dot8_acc(x0.z,q.z,a3_0); a3_0=qcom_dot8_acc(x0.w,q.w,a3_0);
  }
  { uint4 q=(v4_0>>4)&(uint4)0x0F0F0F0Fu;
    a4_0=qcom_dot8_acc(x0.x,q.x,a4_0); a4_0=qcom_dot8_acc(x0.y,q.y,a4_0); a4_0=qcom_dot8_acc(x0.z,q.z,a4_0); a4_0=qcom_dot8_acc(x0.w,q.w,a4_0);
  }
  { uint4 q=(v5_0>>4)&(uint4)0x0F0F0F0Fu;
    a5_0=qcom_dot8_acc(x0.x,q.x,a5_0); a5_0=qcom_dot8_acc(x0.y,q.y,a5_0); a5_0=qcom_dot8_acc(x0.z,q.z,a5_0); a5_0=qcom_dot8_acc(x0.w,q.w,a5_0);
  }
  { uint4 q=(v6_0>>4)&(uint4)0x0F0F0F0Fu;
    a6_0=qcom_dot8_acc(x0.x,q.x,a6_0); a6_0=qcom_dot8_acc(x0.y,q.y,a6_0); a6_0=qcom_dot8_acc(x0.z,q.z,a6_0); a6_0=qcom_dot8_acc(x0.w,q.w,a6_0);
  }
  { uint4 q=(v7_0>>4)&(uint4)0x0F0F0F0Fu;
    a7_0=qcom_dot8_acc(x0.x,q.x,a7_0); a7_0=qcom_dot8_acc(x0.y,q.y,a7_0); a7_0=qcom_dot8_acc(x0.z,q.z,a7_0); a7_0=qcom_dot8_acc(x0.w,q.w,a7_0);
  }
  }
  {
  uint4 x0=X[(0*(K/64)+b)*4+2];
  { uint4 q=v0_1&(uint4)0x0F0F0F0Fu;
    a0_0=qcom_dot8_acc(x0.x,q.x,a0_0); a0_0=qcom_dot8_acc(x0.y,q.y,a0_0); a0_0=qcom_dot8_acc(x0.z,q.z,a0_0); a0_0=qcom_dot8_acc(x0.w,q.w,a0_0);
  }
  { uint4 q=v1_1&(uint4)0x0F0F0F0Fu;
    a1_0=qcom_dot8_acc(x0.x,q.x,a1_0); a1_0=qcom_dot8_acc(x0.y,q.y,a1_0); a1_0=qcom_dot8_acc(x0.z,q.z,a1_0); a1_0=qcom_dot8_acc(x0.w,q.w,a1_0);
  }
  { uint4 q=v2_1&(uint4)0x0F0F0F0Fu;
    a2_0=qcom_dot8_acc(x0.x,q.x,a2_0); a2_0=qcom_dot8_acc(x0.y,q.y,a2_0); a2_0=qcom_dot8_acc(x0.z,q.z,a2_0); a2_0=qcom_dot8_acc(x0.w,q.w,a2_0);
  }
  { uint4 q=v3_1&(uint4)0x0F0F0F0Fu;
    a3_0=qcom_dot8_acc(x0.x,q.x,a3_0); a3_0=qcom_dot8_acc(x0.y,q.y,a3_0); a3_0=qcom_dot8_acc(x0.z,q.z,a3_0); a3_0=qcom_dot8_acc(x0.w,q.w,a3_0);
  }
  { uint4 q=v4_1&(uint4)0x0F0F0F0Fu;
    a4_0=qcom_dot8_acc(x0.x,q.x,a4_0); a4_0=qcom_dot8_acc(x0.y,q.y,a4_0); a4_0=qcom_dot8_acc(x0.z,q.z,a4_0); a4_0=qcom_dot8_acc(x0.w,q.w,a4_0);
  }
  { uint4 q=v5_1&(uint4)0x0F0F0F0Fu;
    a5_0=qcom_dot8_acc(x0.x,q.x,a5_0); a5_0=qcom_dot8_acc(x0.y,q.y,a5_0); a5_0=qcom_dot8_acc(x0.z,q.z,a5_0); a5_0=qcom_dot8_acc(x0.w,q.w,a5_0);
  }
  { uint4 q=v6_1&(uint4)0x0F0F0F0Fu;
    a6_0=qcom_dot8_acc(x0.x,q.x,a6_0); a6_0=qcom_dot8_acc(x0.y,q.y,a6_0); a6_0=qcom_dot8_acc(x0.z,q.z,a6_0); a6_0=qcom_dot8_acc(x0.w,q.w,a6_0);
  }
  { uint4 q=v7_1&(uint4)0x0F0F0F0Fu;
    a7_0=qcom_dot8_acc(x0.x,q.x,a7_0); a7_0=qcom_dot8_acc(x0.y,q.y,a7_0); a7_0=qcom_dot8_acc(x0.z,q.z,a7_0); a7_0=qcom_dot8_acc(x0.w,q.w,a7_0);
  }
  }
  {
  uint4 x0=X[(0*(K/64)+b)*4+3];
  { uint4 q=(v0_1>>4)&(uint4)0x0F0F0F0Fu;
    a0_0=qcom_dot8_acc(x0.x,q.x,a0_0); a0_0=qcom_dot8_acc(x0.y,q.y,a0_0); a0_0=qcom_dot8_acc(x0.z,q.z,a0_0); a0_0=qcom_dot8_acc(x0.w,q.w,a0_0);
  }
  { uint4 q=(v1_1>>4)&(uint4)0x0F0F0F0Fu;
    a1_0=qcom_dot8_acc(x0.x,q.x,a1_0); a1_0=qcom_dot8_acc(x0.y,q.y,a1_0); a1_0=qcom_dot8_acc(x0.z,q.z,a1_0); a1_0=qcom_dot8_acc(x0.w,q.w,a1_0);
  }
  { uint4 q=(v2_1>>4)&(uint4)0x0F0F0F0Fu;
    a2_0=qcom_dot8_acc(x0.x,q.x,a2_0); a2_0=qcom_dot8_acc(x0.y,q.y,a2_0); a2_0=qcom_dot8_acc(x0.z,q.z,a2_0); a2_0=qcom_dot8_acc(x0.w,q.w,a2_0);
  }
  { uint4 q=(v3_1>>4)&(uint4)0x0F0F0F0Fu;
    a3_0=qcom_dot8_acc(x0.x,q.x,a3_0); a3_0=qcom_dot8_acc(x0.y,q.y,a3_0); a3_0=qcom_dot8_acc(x0.z,q.z,a3_0); a3_0=qcom_dot8_acc(x0.w,q.w,a3_0);
  }
  { uint4 q=(v4_1>>4)&(uint4)0x0F0F0F0Fu;
    a4_0=qcom_dot8_acc(x0.x,q.x,a4_0); a4_0=qcom_dot8_acc(x0.y,q.y,a4_0); a4_0=qcom_dot8_acc(x0.z,q.z,a4_0); a4_0=qcom_dot8_acc(x0.w,q.w,a4_0);
  }
  { uint4 q=(v5_1>>4)&(uint4)0x0F0F0F0Fu;
    a5_0=qcom_dot8_acc(x0.x,q.x,a5_0); a5_0=qcom_dot8_acc(x0.y,q.y,a5_0); a5_0=qcom_dot8_acc(x0.z,q.z,a5_0); a5_0=qcom_dot8_acc(x0.w,q.w,a5_0);
  }
  { uint4 q=(v6_1>>4)&(uint4)0x0F0F0F0Fu;
    a6_0=qcom_dot8_acc(x0.x,q.x,a6_0); a6_0=qcom_dot8_acc(x0.y,q.y,a6_0); a6_0=qcom_dot8_acc(x0.z,q.z,a6_0); a6_0=qcom_dot8_acc(x0.w,q.w,a6_0);
  }
  { uint4 q=(v7_1>>4)&(uint4)0x0F0F0F0Fu;
    a7_0=qcom_dot8_acc(x0.x,q.x,a7_0); a7_0=qcom_dot8_acc(x0.y,q.y,a7_0); a7_0=qcom_dot8_acc(x0.z,q.z,a7_0); a7_0=qcom_dot8_acc(x0.w,q.w,a7_0);
  }
  }
  float2 xd0=XD[0*(K/64)+b];
  { float2 dm=convert_float2(DM[b*M+0*MR+t]);
    f0_0=mad(dm.x*xd0.x,(float)a0_0,mad(dm.y,xd0.y,f0_0));
  }
  { float2 dm=convert_float2(DM[b*M+1*MR+t]);
    f1_0=mad(dm.x*xd0.x,(float)a1_0,mad(dm.y,xd0.y,f1_0));
  }
  { float2 dm=convert_float2(DM[b*M+2*MR+t]);
    f2_0=mad(dm.x*xd0.x,(float)a2_0,mad(dm.y,xd0.y,f2_0));
  }
  { float2 dm=convert_float2(DM[b*M+3*MR+t]);
    f3_0=mad(dm.x*xd0.x,(float)a3_0,mad(dm.y,xd0.y,f3_0));
  }
  { float2 dm=convert_float2(DM[b*M+4*MR+t]);
    f4_0=mad(dm.x*xd0.x,(float)a4_0,mad(dm.y,xd0.y,f4_0));
  }
  { float2 dm=convert_float2(DM[b*M+5*MR+t]);
    f5_0=mad(dm.x*xd0.x,(float)a5_0,mad(dm.y,xd0.y,f5_0));
  }
  { float2 dm=convert_float2(DM[b*M+6*MR+t]);
    f6_0=mad(dm.x*xd0.x,(float)a6_0,mad(dm.y,xd0.y,f6_0));
  }
  { float2 dm=convert_float2(DM[b*M+7*MR+t]);
    f7_0=mad(dm.x*xd0.x,(float)a7_0,mad(dm.y,xd0.y,f7_0));
  }
 }
 Y[0*M+0*MR+t]=f0_0;
 Y[0*M+1*MR+t]=f1_0;
 Y[0*M+2*MR+t]=f2_0;
 Y[0*M+3*MR+t]=f3_0;
 Y[0*M+4*MR+t]=f4_0;
 Y[0*M+5*MR+t]=f5_0;
 Y[0*M+6*MR+t]=f6_0;
 Y[0*M+7*MR+t]=f7_0;
}
__kernel void empty(__global float* y){}
__kernel void stream(__global const uint4* restrict W, __global uint* restrict Y, int C){ const int t=get_global_id(0),T=get_global_size(0); uint4 s=(uint4)0; for(int c=0;c<C;c++) s^=W[c*T+t]; Y[t]=s.x^s.y^s.z^s.w; }
