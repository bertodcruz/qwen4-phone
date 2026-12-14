#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_qcom_dot_product8 : enable
#ifndef XQ
#define XQ __constant
#endif
#define MR (M/2)
__kernel __attribute__((reqd_work_group_size(WGS,1,1))) void gemm(__global const uint4* restrict W, XQ const uint4* restrict X, __global const half2* restrict DM, __global float* restrict Y, XQ const float2* restrict XD){
 const int ng=get_global_id(0)%4, t=get_global_id(0)/4; X+=ng*2*(K/64)*4; Y+=ng*2*M; XD+=ng*2*(K/64);
 float acc0_0=0.f,acc0_1=0.f;
 float acc1_0=0.f,acc1_1=0.f;
 for(int b=0;b<K/64;b++){
  float2 dm0=convert_float2(DM[b*M+0*MR+t]);
  uint4 v0_0=W[(b*M+0*MR+t)*2];
  uint4 v0_1=W[(b*M+0*MR+t)*2+1];
  float2 dm1=convert_float2(DM[b*M+1*MR+t]);
  uint4 v1_0=W[(b*M+1*MR+t)*2];
  uint4 v1_1=W[(b*M+1*MR+t)*2+1];
  uint4 q0_0=v0_0&(uint4)0x0F0F0F0Fu, q0_1=(v0_0>>4)&(uint4)0x0F0F0F0Fu, q0_2=v0_1&(uint4)0x0F0F0F0Fu, q0_3=(v0_1>>4)&(uint4)0x0F0F0F0Fu;
  uint4 q1_0=v1_0&(uint4)0x0F0F0F0Fu, q1_1=(v1_0>>4)&(uint4)0x0F0F0F0Fu, q1_2=v1_1&(uint4)0x0F0F0F0Fu, q1_3=(v1_1>>4)&(uint4)0x0F0F0F0Fu;
  XQ const uint* xs=(XQ const uint*)X;
  int i0_0=0,i0_1=0;
  int i1_0=0,i1_1=0;
  i0_0=qcom_dot8_acc(xs[(0*(K/64)+b)*16+0],q0_0.x,i0_0);
  i1_0=qcom_dot8_acc(xs[(0*(K/64)+b)*16+0],q1_0.x,i1_0);
  i0_1=qcom_dot8_acc(xs[(1*(K/64)+b)*16+0],q0_0.x,i0_1);
  i1_1=qcom_dot8_acc(xs[(1*(K/64)+b)*16+0],q1_0.x,i1_1);
  i0_0=qcom_dot8_acc(xs[(0*(K/64)+b)*16+1],q0_0.y,i0_0);
  i1_0=qcom_dot8_acc(xs[(0*(K/64)+b)*16+1],q1_0.y,i1_0);
  i0_1=qcom_dot8_acc(xs[(1*(K/64)+b)*16+1],q0_0.y,i0_1);
  i1_1=qcom_dot8_acc(xs[(1*(K/64)+b)*16+1],q1_0.y,i1_1);
  i0_0=qcom_dot8_acc(xs[(0*(K/64)+b)*16+2],q0_0.z,i0_0);
  i1_0=qcom_dot8_acc(xs[(0*(K/64)+b)*16+2],q1_0.z,i1_0);
  i0_1=qcom_dot8_acc(xs[(1*(K/64)+b)*16+2],q0_0.z,i0_1);
  i1_1=qcom_dot8_acc(xs[(1*(K/64)+b)*16+2],q1_0.z,i1_1);
  i0_0=qcom_dot8_acc(xs[(0*(K/64)+b)*16+3],q0_0.w,i0_0);
  i1_0=qcom_dot8_acc(xs[(0*(K/64)+b)*16+3],q1_0.w,i1_0);
  i0_1=qcom_dot8_acc(xs[(1*(K/64)+b)*16+3],q0_0.w,i0_1);
  i1_1=qcom_dot8_acc(xs[(1*(K/64)+b)*16+3],q1_0.w,i1_1);
  i0_0=qcom_dot8_acc(xs[(0*(K/64)+b)*16+4],q0_1.x,i0_0);
  i1_0=qcom_dot8_acc(xs[(0*(K/64)+b)*16+4],q1_1.x,i1_0);
  i0_1=qcom_dot8_acc(xs[(1*(K/64)+b)*16+4],q0_1.x,i0_1);
  i1_1=qcom_dot8_acc(xs[(1*(K/64)+b)*16+4],q1_1.x,i1_1);
  i0_0=qcom_dot8_acc(xs[(0*(K/64)+b)*16+5],q0_1.y,i0_0);
  i1_0=qcom_dot8_acc(xs[(0*(K/64)+b)*16+5],q1_1.y,i1_0);
  i0_1=qcom_dot8_acc(xs[(1*(K/64)+b)*16+5],q0_1.y,i0_1);
  i1_1=qcom_dot8_acc(xs[(1*(K/64)+b)*16+5],q1_1.y,i1_1);
  i0_0=qcom_dot8_acc(xs[(0*(K/64)+b)*16+6],q0_1.z,i0_0);
  i1_0=qcom_dot8_acc(xs[(0*(K/64)+b)*16+6],q1_1.z,i1_0);
  i0_1=qcom_dot8_acc(xs[(1*(K/64)+b)*16+6],q0_1.z,i0_1);
  i1_1=qcom_dot8_acc(xs[(1*(K/64)+b)*16+6],q1_1.z,i1_1);
  i0_0=qcom_dot8_acc(xs[(0*(K/64)+b)*16+7],q0_1.w,i0_0);
  i1_0=qcom_dot8_acc(xs[(0*(K/64)+b)*16+7],q1_1.w,i1_0);
  i0_1=qcom_dot8_acc(xs[(1*(K/64)+b)*16+7],q0_1.w,i0_1);
  i1_1=qcom_dot8_acc(xs[(1*(K/64)+b)*16+7],q1_1.w,i1_1);
  i0_0=qcom_dot8_acc(xs[(0*(K/64)+b)*16+8],q0_2.x,i0_0);
  i1_0=qcom_dot8_acc(xs[(0*(K/64)+b)*16+8],q1_2.x,i1_0);
  i0_1=qcom_dot8_acc(xs[(1*(K/64)+b)*16+8],q0_2.x,i0_1);
  i1_1=qcom_dot8_acc(xs[(1*(K/64)+b)*16+8],q1_2.x,i1_1);
  i0_0=qcom_dot8_acc(xs[(0*(K/64)+b)*16+9],q0_2.y,i0_0);
  i1_0=qcom_dot8_acc(xs[(0*(K/64)+b)*16+9],q1_2.y,i1_0);
  i0_1=qcom_dot8_acc(xs[(1*(K/64)+b)*16+9],q0_2.y,i0_1);
  i1_1=qcom_dot8_acc(xs[(1*(K/64)+b)*16+9],q1_2.y,i1_1);
  i0_0=qcom_dot8_acc(xs[(0*(K/64)+b)*16+10],q0_2.z,i0_0);
  i1_0=qcom_dot8_acc(xs[(0*(K/64)+b)*16+10],q1_2.z,i1_0);
  i0_1=qcom_dot8_acc(xs[(1*(K/64)+b)*16+10],q0_2.z,i0_1);
  i1_1=qcom_dot8_acc(xs[(1*(K/64)+b)*16+10],q1_2.z,i1_1);
  i0_0=qcom_dot8_acc(xs[(0*(K/64)+b)*16+11],q0_2.w,i0_0);
  i1_0=qcom_dot8_acc(xs[(0*(K/64)+b)*16+11],q1_2.w,i1_0);
  i0_1=qcom_dot8_acc(xs[(1*(K/64)+b)*16+11],q0_2.w,i0_1);
  i1_1=qcom_dot8_acc(xs[(1*(K/64)+b)*16+11],q1_2.w,i1_1);
  i0_0=qcom_dot8_acc(xs[(0*(K/64)+b)*16+12],q0_3.x,i0_0);
  i1_0=qcom_dot8_acc(xs[(0*(K/64)+b)*16+12],q1_3.x,i1_0);
  i0_1=qcom_dot8_acc(xs[(1*(K/64)+b)*16+12],q0_3.x,i0_1);
  i1_1=qcom_dot8_acc(xs[(1*(K/64)+b)*16+12],q1_3.x,i1_1);
  i0_0=qcom_dot8_acc(xs[(0*(K/64)+b)*16+13],q0_3.y,i0_0);
  i1_0=qcom_dot8_acc(xs[(0*(K/64)+b)*16+13],q1_3.y,i1_0);
  i0_1=qcom_dot8_acc(xs[(1*(K/64)+b)*16+13],q0_3.y,i0_1);
  i1_1=qcom_dot8_acc(xs[(1*(K/64)+b)*16+13],q1_3.y,i1_1);
  i0_0=qcom_dot8_acc(xs[(0*(K/64)+b)*16+14],q0_3.z,i0_0);
  i1_0=qcom_dot8_acc(xs[(0*(K/64)+b)*16+14],q1_3.z,i1_0);
  i0_1=qcom_dot8_acc(xs[(1*(K/64)+b)*16+14],q0_3.z,i0_1);
  i1_1=qcom_dot8_acc(xs[(1*(K/64)+b)*16+14],q1_3.z,i1_1);
  i0_0=qcom_dot8_acc(xs[(0*(K/64)+b)*16+15],q0_3.w,i0_0);
  i1_0=qcom_dot8_acc(xs[(0*(K/64)+b)*16+15],q1_3.w,i1_0);
  i0_1=qcom_dot8_acc(xs[(1*(K/64)+b)*16+15],q0_3.w,i0_1);
  i1_1=qcom_dot8_acc(xs[(1*(K/64)+b)*16+15],q1_3.w,i1_1);
  { float2 xd=XD[0*(K/64)+b];
    acc0_0=mad(dm0.x*xd.x,(float)i0_0,mad(dm0.y,xd.y,acc0_0));
    acc1_0=mad(dm1.x*xd.x,(float)i1_0,mad(dm1.y,xd.y,acc1_0));
  }
  { float2 xd=XD[1*(K/64)+b];
    acc0_1=mad(dm0.x*xd.x,(float)i0_1,mad(dm0.y,xd.y,acc0_1));
    acc1_1=mad(dm1.x*xd.x,(float)i1_1,mad(dm1.y,xd.y,acc1_1));
  }
 }
 Y[0*M+0*MR+t]=acc0_0;
 Y[1*M+0*MR+t]=acc0_1;
 Y[0*M+1*MR+t]=acc1_0;
 Y[1*M+1*MR+t]=acc1_1;
}
__kernel void empty(__global float* y){}
__kernel void stream(__global const uint4* restrict W, __global uint* restrict Y, int C){ const int t=get_global_id(0),T=get_global_size(0); uint4 s=(uint4)0; for(int c=0;c<C;c++) s^=W[c*T+t]; Y[t]=s.x^s.y^s.z^s.w; }
