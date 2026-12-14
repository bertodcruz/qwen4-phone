#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_qcom_dot_product8 : enable
#define MR (M/2)
#define NGR (N/4)
__kernel __attribute__((reqd_work_group_size(WGS,1,1))) void gemm(__global const uint4* restrict W, __global const uint4* restrict X, __global const half2* restrict DM, __global float* restrict Y, __global const float2* restrict XD){
 const int ng=get_global_id(0)%NGR, t=get_global_id(0)/NGR; X+=ng*4*(K/64)*4; XD+=ng*4*(K/64); Y+=ng*4*M;
 float f0_0=0.f,f0_1=0.f,f0_2=0.f,f0_3=0.f;
 float f1_0=0.f,f1_1=0.f,f1_2=0.f,f1_3=0.f;
 for(int b=0;b<K/64;b++){
  uint4 v0_0=W[(b*M+0*MR+t)*2];
  uint4 v0_1=W[(b*M+0*MR+t)*2+1];
  uint4 v1_0=W[(b*M+1*MR+t)*2];
  uint4 v1_1=W[(b*M+1*MR+t)*2+1];
  int a0_0=0,a0_1=0,a0_2=0,a0_3=0;
  int a1_0=0,a1_1=0,a1_2=0,a1_3=0;
  {
  uint4 x0=X[(0*(K/64)+b)*4+0];
  uint4 x1=X[(1*(K/64)+b)*4+0];
  uint4 x2=X[(2*(K/64)+b)*4+0];
  uint4 x3=X[(3*(K/64)+b)*4+0];
  { uint4 q=v0_0&(uint4)0x0F0F0F0Fu;
    a0_0=qcom_dot8_acc(x0.x,q.x,a0_0); a0_0=qcom_dot8_acc(x0.y,q.y,a0_0); a0_0=qcom_dot8_acc(x0.z,q.z,a0_0); a0_0=qcom_dot8_acc(x0.w,q.w,a0_0);
    a0_1=qcom_dot8_acc(x1.x,q.x,a0_1); a0_1=qcom_dot8_acc(x1.y,q.y,a0_1); a0_1=qcom_dot8_acc(x1.z,q.z,a0_1); a0_1=qcom_dot8_acc(x1.w,q.w,a0_1);
    a0_2=qcom_dot8_acc(x2.x,q.x,a0_2); a0_2=qcom_dot8_acc(x2.y,q.y,a0_2); a0_2=qcom_dot8_acc(x2.z,q.z,a0_2); a0_2=qcom_dot8_acc(x2.w,q.w,a0_2);
    a0_3=qcom_dot8_acc(x3.x,q.x,a0_3); a0_3=qcom_dot8_acc(x3.y,q.y,a0_3); a0_3=qcom_dot8_acc(x3.z,q.z,a0_3); a0_3=qcom_dot8_acc(x3.w,q.w,a0_3);
  }
  { uint4 q=v1_0&(uint4)0x0F0F0F0Fu;
    a1_0=qcom_dot8_acc(x0.x,q.x,a1_0); a1_0=qcom_dot8_acc(x0.y,q.y,a1_0); a1_0=qcom_dot8_acc(x0.z,q.z,a1_0); a1_0=qcom_dot8_acc(x0.w,q.w,a1_0);
    a1_1=qcom_dot8_acc(x1.x,q.x,a1_1); a1_1=qcom_dot8_acc(x1.y,q.y,a1_1); a1_1=qcom_dot8_acc(x1.z,q.z,a1_1); a1_1=qcom_dot8_acc(x1.w,q.w,a1_1);
    a1_2=qcom_dot8_acc(x2.x,q.x,a1_2); a1_2=qcom_dot8_acc(x2.y,q.y,a1_2); a1_2=qcom_dot8_acc(x2.z,q.z,a1_2); a1_2=qcom_dot8_acc(x2.w,q.w,a1_2);
    a1_3=qcom_dot8_acc(x3.x,q.x,a1_3); a1_3=qcom_dot8_acc(x3.y,q.y,a1_3); a1_3=qcom_dot8_acc(x3.z,q.z,a1_3); a1_3=qcom_dot8_acc(x3.w,q.w,a1_3);
  }
  }
  {
  uint4 x0=X[(0*(K/64)+b)*4+1];
  uint4 x1=X[(1*(K/64)+b)*4+1];
  uint4 x2=X[(2*(K/64)+b)*4+1];
  uint4 x3=X[(3*(K/64)+b)*4+1];
  { uint4 q=(v0_0>>4)&(uint4)0x0F0F0F0Fu;
    a0_0=qcom_dot8_acc(x0.x,q.x,a0_0); a0_0=qcom_dot8_acc(x0.y,q.y,a0_0); a0_0=qcom_dot8_acc(x0.z,q.z,a0_0); a0_0=qcom_dot8_acc(x0.w,q.w,a0_0);
    a0_1=qcom_dot8_acc(x1.x,q.x,a0_1); a0_1=qcom_dot8_acc(x1.y,q.y,a0_1); a0_1=qcom_dot8_acc(x1.z,q.z,a0_1); a0_1=qcom_dot8_acc(x1.w,q.w,a0_1);
    a0_2=qcom_dot8_acc(x2.x,q.x,a0_2); a0_2=qcom_dot8_acc(x2.y,q.y,a0_2); a0_2=qcom_dot8_acc(x2.z,q.z,a0_2); a0_2=qcom_dot8_acc(x2.w,q.w,a0_2);
    a0_3=qcom_dot8_acc(x3.x,q.x,a0_3); a0_3=qcom_dot8_acc(x3.y,q.y,a0_3); a0_3=qcom_dot8_acc(x3.z,q.z,a0_3); a0_3=qcom_dot8_acc(x3.w,q.w,a0_3);
  }
  { uint4 q=(v1_0>>4)&(uint4)0x0F0F0F0Fu;
    a1_0=qcom_dot8_acc(x0.x,q.x,a1_0); a1_0=qcom_dot8_acc(x0.y,q.y,a1_0); a1_0=qcom_dot8_acc(x0.z,q.z,a1_0); a1_0=qcom_dot8_acc(x0.w,q.w,a1_0);
    a1_1=qcom_dot8_acc(x1.x,q.x,a1_1); a1_1=qcom_dot8_acc(x1.y,q.y,a1_1); a1_1=qcom_dot8_acc(x1.z,q.z,a1_1); a1_1=qcom_dot8_acc(x1.w,q.w,a1_1);
    a1_2=qcom_dot8_acc(x2.x,q.x,a1_2); a1_2=qcom_dot8_acc(x2.y,q.y,a1_2); a1_2=qcom_dot8_acc(x2.z,q.z,a1_2); a1_2=qcom_dot8_acc(x2.w,q.w,a1_2);
    a1_3=qcom_dot8_acc(x3.x,q.x,a1_3); a1_3=qcom_dot8_acc(x3.y,q.y,a1_3); a1_3=qcom_dot8_acc(x3.z,q.z,a1_3); a1_3=qcom_dot8_acc(x3.w,q.w,a1_3);
  }
  }
  {
  uint4 x0=X[(0*(K/64)+b)*4+2];
  uint4 x1=X[(1*(K/64)+b)*4+2];
  uint4 x2=X[(2*(K/64)+b)*4+2];
  uint4 x3=X[(3*(K/64)+b)*4+2];
  { uint4 q=v0_1&(uint4)0x0F0F0F0Fu;
    a0_0=qcom_dot8_acc(x0.x,q.x,a0_0); a0_0=qcom_dot8_acc(x0.y,q.y,a0_0); a0_0=qcom_dot8_acc(x0.z,q.z,a0_0); a0_0=qcom_dot8_acc(x0.w,q.w,a0_0);
    a0_1=qcom_dot8_acc(x1.x,q.x,a0_1); a0_1=qcom_dot8_acc(x1.y,q.y,a0_1); a0_1=qcom_dot8_acc(x1.z,q.z,a0_1); a0_1=qcom_dot8_acc(x1.w,q.w,a0_1);
    a0_2=qcom_dot8_acc(x2.x,q.x,a0_2); a0_2=qcom_dot8_acc(x2.y,q.y,a0_2); a0_2=qcom_dot8_acc(x2.z,q.z,a0_2); a0_2=qcom_dot8_acc(x2.w,q.w,a0_2);
    a0_3=qcom_dot8_acc(x3.x,q.x,a0_3); a0_3=qcom_dot8_acc(x3.y,q.y,a0_3); a0_3=qcom_dot8_acc(x3.z,q.z,a0_3); a0_3=qcom_dot8_acc(x3.w,q.w,a0_3);
  }
  { uint4 q=v1_1&(uint4)0x0F0F0F0Fu;
    a1_0=qcom_dot8_acc(x0.x,q.x,a1_0); a1_0=qcom_dot8_acc(x0.y,q.y,a1_0); a1_0=qcom_dot8_acc(x0.z,q.z,a1_0); a1_0=qcom_dot8_acc(x0.w,q.w,a1_0);
    a1_1=qcom_dot8_acc(x1.x,q.x,a1_1); a1_1=qcom_dot8_acc(x1.y,q.y,a1_1); a1_1=qcom_dot8_acc(x1.z,q.z,a1_1); a1_1=qcom_dot8_acc(x1.w,q.w,a1_1);
    a1_2=qcom_dot8_acc(x2.x,q.x,a1_2); a1_2=qcom_dot8_acc(x2.y,q.y,a1_2); a1_2=qcom_dot8_acc(x2.z,q.z,a1_2); a1_2=qcom_dot8_acc(x2.w,q.w,a1_2);
    a1_3=qcom_dot8_acc(x3.x,q.x,a1_3); a1_3=qcom_dot8_acc(x3.y,q.y,a1_3); a1_3=qcom_dot8_acc(x3.z,q.z,a1_3); a1_3=qcom_dot8_acc(x3.w,q.w,a1_3);
  }
  }
  {
  uint4 x0=X[(0*(K/64)+b)*4+3];
  uint4 x1=X[(1*(K/64)+b)*4+3];
  uint4 x2=X[(2*(K/64)+b)*4+3];
  uint4 x3=X[(3*(K/64)+b)*4+3];
  { uint4 q=(v0_1>>4)&(uint4)0x0F0F0F0Fu;
    a0_0=qcom_dot8_acc(x0.x,q.x,a0_0); a0_0=qcom_dot8_acc(x0.y,q.y,a0_0); a0_0=qcom_dot8_acc(x0.z,q.z,a0_0); a0_0=qcom_dot8_acc(x0.w,q.w,a0_0);
    a0_1=qcom_dot8_acc(x1.x,q.x,a0_1); a0_1=qcom_dot8_acc(x1.y,q.y,a0_1); a0_1=qcom_dot8_acc(x1.z,q.z,a0_1); a0_1=qcom_dot8_acc(x1.w,q.w,a0_1);
    a0_2=qcom_dot8_acc(x2.x,q.x,a0_2); a0_2=qcom_dot8_acc(x2.y,q.y,a0_2); a0_2=qcom_dot8_acc(x2.z,q.z,a0_2); a0_2=qcom_dot8_acc(x2.w,q.w,a0_2);
    a0_3=qcom_dot8_acc(x3.x,q.x,a0_3); a0_3=qcom_dot8_acc(x3.y,q.y,a0_3); a0_3=qcom_dot8_acc(x3.z,q.z,a0_3); a0_3=qcom_dot8_acc(x3.w,q.w,a0_3);
  }
  { uint4 q=(v1_1>>4)&(uint4)0x0F0F0F0Fu;
    a1_0=qcom_dot8_acc(x0.x,q.x,a1_0); a1_0=qcom_dot8_acc(x0.y,q.y,a1_0); a1_0=qcom_dot8_acc(x0.z,q.z,a1_0); a1_0=qcom_dot8_acc(x0.w,q.w,a1_0);
    a1_1=qcom_dot8_acc(x1.x,q.x,a1_1); a1_1=qcom_dot8_acc(x1.y,q.y,a1_1); a1_1=qcom_dot8_acc(x1.z,q.z,a1_1); a1_1=qcom_dot8_acc(x1.w,q.w,a1_1);
    a1_2=qcom_dot8_acc(x2.x,q.x,a1_2); a1_2=qcom_dot8_acc(x2.y,q.y,a1_2); a1_2=qcom_dot8_acc(x2.z,q.z,a1_2); a1_2=qcom_dot8_acc(x2.w,q.w,a1_2);
    a1_3=qcom_dot8_acc(x3.x,q.x,a1_3); a1_3=qcom_dot8_acc(x3.y,q.y,a1_3); a1_3=qcom_dot8_acc(x3.z,q.z,a1_3); a1_3=qcom_dot8_acc(x3.w,q.w,a1_3);
  }
  }
  float2 xd0=XD[0*(K/64)+b];
  float2 xd1=XD[1*(K/64)+b];
  float2 xd2=XD[2*(K/64)+b];
  float2 xd3=XD[3*(K/64)+b];
  { float2 dm=convert_float2(DM[b*M+0*MR+t]);
    f0_0=mad(dm.x*xd0.x,(float)a0_0,mad(dm.y,xd0.y,f0_0));
    f0_1=mad(dm.x*xd1.x,(float)a0_1,mad(dm.y,xd1.y,f0_1));
    f0_2=mad(dm.x*xd2.x,(float)a0_2,mad(dm.y,xd2.y,f0_2));
    f0_3=mad(dm.x*xd3.x,(float)a0_3,mad(dm.y,xd3.y,f0_3));
  }
  { float2 dm=convert_float2(DM[b*M+1*MR+t]);
    f1_0=mad(dm.x*xd0.x,(float)a1_0,mad(dm.y,xd0.y,f1_0));
    f1_1=mad(dm.x*xd1.x,(float)a1_1,mad(dm.y,xd1.y,f1_1));
    f1_2=mad(dm.x*xd2.x,(float)a1_2,mad(dm.y,xd2.y,f1_2));
    f1_3=mad(dm.x*xd3.x,(float)a1_3,mad(dm.y,xd3.y,f1_3));
  }
 }
 Y[0*M+0*MR+t]=f0_0;
 Y[1*M+0*MR+t]=f0_1;
 Y[2*M+0*MR+t]=f0_2;
 Y[3*M+0*MR+t]=f0_3;
 Y[0*M+1*MR+t]=f1_0;
 Y[1*M+1*MR+t]=f1_1;
 Y[2*M+1*MR+t]=f1_2;
 Y[3*M+1*MR+t]=f1_3;
}
__kernel void empty(__global float* y){}
__kernel void stream(__global const uint4* restrict W, __global uint* restrict Y, int C){ const int t=get_global_id(0),T=get_global_size(0); uint4 s=(uint4)0; for(int c=0;c<C;c++) s^=W[c*T+t]; Y[t]=s.x^s.y^s.z^s.w; }
