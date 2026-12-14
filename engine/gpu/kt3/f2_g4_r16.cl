#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_qcom_dot_product8 : enable
#define MR (M/16)
#define NGR (N/4)
__kernel __attribute__((reqd_work_group_size(WGS,1,1))) void gemm(__global const uint4* restrict W, __global const uint4* restrict X, __global const half2* restrict DM, __global float* restrict Y, __global const float2* restrict XD){
 const int ng=get_global_id(0)%NGR, t=get_global_id(0)/NGR; X+=ng*4*(K/64)*4; XD+=ng*4*(K/64); Y+=ng*4*M;
 float f0_0=0.f,f0_1=0.f,f0_2=0.f,f0_3=0.f;
 float f1_0=0.f,f1_1=0.f,f1_2=0.f,f1_3=0.f;
 float f2_0=0.f,f2_1=0.f,f2_2=0.f,f2_3=0.f;
 float f3_0=0.f,f3_1=0.f,f3_2=0.f,f3_3=0.f;
 float f4_0=0.f,f4_1=0.f,f4_2=0.f,f4_3=0.f;
 float f5_0=0.f,f5_1=0.f,f5_2=0.f,f5_3=0.f;
 float f6_0=0.f,f6_1=0.f,f6_2=0.f,f6_3=0.f;
 float f7_0=0.f,f7_1=0.f,f7_2=0.f,f7_3=0.f;
 float f8_0=0.f,f8_1=0.f,f8_2=0.f,f8_3=0.f;
 float f9_0=0.f,f9_1=0.f,f9_2=0.f,f9_3=0.f;
 float f10_0=0.f,f10_1=0.f,f10_2=0.f,f10_3=0.f;
 float f11_0=0.f,f11_1=0.f,f11_2=0.f,f11_3=0.f;
 float f12_0=0.f,f12_1=0.f,f12_2=0.f,f12_3=0.f;
 float f13_0=0.f,f13_1=0.f,f13_2=0.f,f13_3=0.f;
 float f14_0=0.f,f14_1=0.f,f14_2=0.f,f14_3=0.f;
 float f15_0=0.f,f15_1=0.f,f15_2=0.f,f15_3=0.f;
 for(int b=0;b<K/64;b++){
  uint4 x0_0=X[(0*(K/64)+b)*4+0];
  uint4 x0_1=X[(0*(K/64)+b)*4+1];
  uint4 x0_2=X[(0*(K/64)+b)*4+2];
  uint4 x0_3=X[(0*(K/64)+b)*4+3];
  float2 xd0=XD[0*(K/64)+b];
  uint4 x1_0=X[(1*(K/64)+b)*4+0];
  uint4 x1_1=X[(1*(K/64)+b)*4+1];
  uint4 x1_2=X[(1*(K/64)+b)*4+2];
  uint4 x1_3=X[(1*(K/64)+b)*4+3];
  float2 xd1=XD[1*(K/64)+b];
  uint4 x2_0=X[(2*(K/64)+b)*4+0];
  uint4 x2_1=X[(2*(K/64)+b)*4+1];
  uint4 x2_2=X[(2*(K/64)+b)*4+2];
  uint4 x2_3=X[(2*(K/64)+b)*4+3];
  float2 xd2=XD[2*(K/64)+b];
  uint4 x3_0=X[(3*(K/64)+b)*4+0];
  uint4 x3_1=X[(3*(K/64)+b)*4+1];
  uint4 x3_2=X[(3*(K/64)+b)*4+2];
  uint4 x3_3=X[(3*(K/64)+b)*4+3];
  float2 xd3=XD[3*(K/64)+b];
  { uint4 v0=W[(b*M+0*MR+t)*2]; uint4 v1=W[(b*M+0*MR+t)*2+1]; float2 dm=convert_float2(DM[b*M+0*MR+t]);
    int a0=0,a1=0,a2=0,a3=0;
    { uint4 q=v0&(uint4)0x0F0F0F0Fu;
      a0=qcom_dot8_acc(x0_0.x,q.x,a0); a0=qcom_dot8_acc(x0_0.y,q.y,a0); a0=qcom_dot8_acc(x0_0.z,q.z,a0); a0=qcom_dot8_acc(x0_0.w,q.w,a0);
      a1=qcom_dot8_acc(x1_0.x,q.x,a1); a1=qcom_dot8_acc(x1_0.y,q.y,a1); a1=qcom_dot8_acc(x1_0.z,q.z,a1); a1=qcom_dot8_acc(x1_0.w,q.w,a1);
      a2=qcom_dot8_acc(x2_0.x,q.x,a2); a2=qcom_dot8_acc(x2_0.y,q.y,a2); a2=qcom_dot8_acc(x2_0.z,q.z,a2); a2=qcom_dot8_acc(x2_0.w,q.w,a2);
      a3=qcom_dot8_acc(x3_0.x,q.x,a3); a3=qcom_dot8_acc(x3_0.y,q.y,a3); a3=qcom_dot8_acc(x3_0.z,q.z,a3); a3=qcom_dot8_acc(x3_0.w,q.w,a3);
    }
    { uint4 q=(v0>>4)&(uint4)0x0F0F0F0Fu;
      a0=qcom_dot8_acc(x0_1.x,q.x,a0); a0=qcom_dot8_acc(x0_1.y,q.y,a0); a0=qcom_dot8_acc(x0_1.z,q.z,a0); a0=qcom_dot8_acc(x0_1.w,q.w,a0);
      a1=qcom_dot8_acc(x1_1.x,q.x,a1); a1=qcom_dot8_acc(x1_1.y,q.y,a1); a1=qcom_dot8_acc(x1_1.z,q.z,a1); a1=qcom_dot8_acc(x1_1.w,q.w,a1);
      a2=qcom_dot8_acc(x2_1.x,q.x,a2); a2=qcom_dot8_acc(x2_1.y,q.y,a2); a2=qcom_dot8_acc(x2_1.z,q.z,a2); a2=qcom_dot8_acc(x2_1.w,q.w,a2);
      a3=qcom_dot8_acc(x3_1.x,q.x,a3); a3=qcom_dot8_acc(x3_1.y,q.y,a3); a3=qcom_dot8_acc(x3_1.z,q.z,a3); a3=qcom_dot8_acc(x3_1.w,q.w,a3);
    }
    { uint4 q=v1&(uint4)0x0F0F0F0Fu;
      a0=qcom_dot8_acc(x0_2.x,q.x,a0); a0=qcom_dot8_acc(x0_2.y,q.y,a0); a0=qcom_dot8_acc(x0_2.z,q.z,a0); a0=qcom_dot8_acc(x0_2.w,q.w,a0);
      a1=qcom_dot8_acc(x1_2.x,q.x,a1); a1=qcom_dot8_acc(x1_2.y,q.y,a1); a1=qcom_dot8_acc(x1_2.z,q.z,a1); a1=qcom_dot8_acc(x1_2.w,q.w,a1);
      a2=qcom_dot8_acc(x2_2.x,q.x,a2); a2=qcom_dot8_acc(x2_2.y,q.y,a2); a2=qcom_dot8_acc(x2_2.z,q.z,a2); a2=qcom_dot8_acc(x2_2.w,q.w,a2);
      a3=qcom_dot8_acc(x3_2.x,q.x,a3); a3=qcom_dot8_acc(x3_2.y,q.y,a3); a3=qcom_dot8_acc(x3_2.z,q.z,a3); a3=qcom_dot8_acc(x3_2.w,q.w,a3);
    }
    { uint4 q=(v1>>4)&(uint4)0x0F0F0F0Fu;
      a0=qcom_dot8_acc(x0_3.x,q.x,a0); a0=qcom_dot8_acc(x0_3.y,q.y,a0); a0=qcom_dot8_acc(x0_3.z,q.z,a0); a0=qcom_dot8_acc(x0_3.w,q.w,a0);
      a1=qcom_dot8_acc(x1_3.x,q.x,a1); a1=qcom_dot8_acc(x1_3.y,q.y,a1); a1=qcom_dot8_acc(x1_3.z,q.z,a1); a1=qcom_dot8_acc(x1_3.w,q.w,a1);
      a2=qcom_dot8_acc(x2_3.x,q.x,a2); a2=qcom_dot8_acc(x2_3.y,q.y,a2); a2=qcom_dot8_acc(x2_3.z,q.z,a2); a2=qcom_dot8_acc(x2_3.w,q.w,a2);
      a3=qcom_dot8_acc(x3_3.x,q.x,a3); a3=qcom_dot8_acc(x3_3.y,q.y,a3); a3=qcom_dot8_acc(x3_3.z,q.z,a3); a3=qcom_dot8_acc(x3_3.w,q.w,a3);
    }
    f0_0=mad(dm.x*xd0.x,(float)a0,mad(dm.y,xd0.y,f0_0));
    f0_1=mad(dm.x*xd1.x,(float)a1,mad(dm.y,xd1.y,f0_1));
    f0_2=mad(dm.x*xd2.x,(float)a2,mad(dm.y,xd2.y,f0_2));
    f0_3=mad(dm.x*xd3.x,(float)a3,mad(dm.y,xd3.y,f0_3));
  }
  mem_fence(CLK_GLOBAL_MEM_FENCE);
  { uint4 v0=W[(b*M+1*MR+t)*2]; uint4 v1=W[(b*M+1*MR+t)*2+1]; float2 dm=convert_float2(DM[b*M+1*MR+t]);
    int a0=0,a1=0,a2=0,a3=0;
    { uint4 q=v0&(uint4)0x0F0F0F0Fu;
      a0=qcom_dot8_acc(x0_0.x,q.x,a0); a0=qcom_dot8_acc(x0_0.y,q.y,a0); a0=qcom_dot8_acc(x0_0.z,q.z,a0); a0=qcom_dot8_acc(x0_0.w,q.w,a0);
      a1=qcom_dot8_acc(x1_0.x,q.x,a1); a1=qcom_dot8_acc(x1_0.y,q.y,a1); a1=qcom_dot8_acc(x1_0.z,q.z,a1); a1=qcom_dot8_acc(x1_0.w,q.w,a1);
      a2=qcom_dot8_acc(x2_0.x,q.x,a2); a2=qcom_dot8_acc(x2_0.y,q.y,a2); a2=qcom_dot8_acc(x2_0.z,q.z,a2); a2=qcom_dot8_acc(x2_0.w,q.w,a2);
      a3=qcom_dot8_acc(x3_0.x,q.x,a3); a3=qcom_dot8_acc(x3_0.y,q.y,a3); a3=qcom_dot8_acc(x3_0.z,q.z,a3); a3=qcom_dot8_acc(x3_0.w,q.w,a3);
    }
    { uint4 q=(v0>>4)&(uint4)0x0F0F0F0Fu;
      a0=qcom_dot8_acc(x0_1.x,q.x,a0); a0=qcom_dot8_acc(x0_1.y,q.y,a0); a0=qcom_dot8_acc(x0_1.z,q.z,a0); a0=qcom_dot8_acc(x0_1.w,q.w,a0);
      a1=qcom_dot8_acc(x1_1.x,q.x,a1); a1=qcom_dot8_acc(x1_1.y,q.y,a1); a1=qcom_dot8_acc(x1_1.z,q.z,a1); a1=qcom_dot8_acc(x1_1.w,q.w,a1);
      a2=qcom_dot8_acc(x2_1.x,q.x,a2); a2=qcom_dot8_acc(x2_1.y,q.y,a2); a2=qcom_dot8_acc(x2_1.z,q.z,a2); a2=qcom_dot8_acc(x2_1.w,q.w,a2);
      a3=qcom_dot8_acc(x3_1.x,q.x,a3); a3=qcom_dot8_acc(x3_1.y,q.y,a3); a3=qcom_dot8_acc(x3_1.z,q.z,a3); a3=qcom_dot8_acc(x3_1.w,q.w,a3);
    }
    { uint4 q=v1&(uint4)0x0F0F0F0Fu;
      a0=qcom_dot8_acc(x0_2.x,q.x,a0); a0=qcom_dot8_acc(x0_2.y,q.y,a0); a0=qcom_dot8_acc(x0_2.z,q.z,a0); a0=qcom_dot8_acc(x0_2.w,q.w,a0);
      a1=qcom_dot8_acc(x1_2.x,q.x,a1); a1=qcom_dot8_acc(x1_2.y,q.y,a1); a1=qcom_dot8_acc(x1_2.z,q.z,a1); a1=qcom_dot8_acc(x1_2.w,q.w,a1);
      a2=qcom_dot8_acc(x2_2.x,q.x,a2); a2=qcom_dot8_acc(x2_2.y,q.y,a2); a2=qcom_dot8_acc(x2_2.z,q.z,a2); a2=qcom_dot8_acc(x2_2.w,q.w,a2);
      a3=qcom_dot8_acc(x3_2.x,q.x,a3); a3=qcom_dot8_acc(x3_2.y,q.y,a3); a3=qcom_dot8_acc(x3_2.z,q.z,a3); a3=qcom_dot8_acc(x3_2.w,q.w,a3);
    }
    { uint4 q=(v1>>4)&(uint4)0x0F0F0F0Fu;
      a0=qcom_dot8_acc(x0_3.x,q.x,a0); a0=qcom_dot8_acc(x0_3.y,q.y,a0); a0=qcom_dot8_acc(x0_3.z,q.z,a0); a0=qcom_dot8_acc(x0_3.w,q.w,a0);
      a1=qcom_dot8_acc(x1_3.x,q.x,a1); a1=qcom_dot8_acc(x1_3.y,q.y,a1); a1=qcom_dot8_acc(x1_3.z,q.z,a1); a1=qcom_dot8_acc(x1_3.w,q.w,a1);
      a2=qcom_dot8_acc(x2_3.x,q.x,a2); a2=qcom_dot8_acc(x2_3.y,q.y,a2); a2=qcom_dot8_acc(x2_3.z,q.z,a2); a2=qcom_dot8_acc(x2_3.w,q.w,a2);
      a3=qcom_dot8_acc(x3_3.x,q.x,a3); a3=qcom_dot8_acc(x3_3.y,q.y,a3); a3=qcom_dot8_acc(x3_3.z,q.z,a3); a3=qcom_dot8_acc(x3_3.w,q.w,a3);
    }
    f1_0=mad(dm.x*xd0.x,(float)a0,mad(dm.y,xd0.y,f1_0));
    f1_1=mad(dm.x*xd1.x,(float)a1,mad(dm.y,xd1.y,f1_1));
    f1_2=mad(dm.x*xd2.x,(float)a2,mad(dm.y,xd2.y,f1_2));
    f1_3=mad(dm.x*xd3.x,(float)a3,mad(dm.y,xd3.y,f1_3));
  }
  mem_fence(CLK_GLOBAL_MEM_FENCE);
  { uint4 v0=W[(b*M+2*MR+t)*2]; uint4 v1=W[(b*M+2*MR+t)*2+1]; float2 dm=convert_float2(DM[b*M+2*MR+t]);
    int a0=0,a1=0,a2=0,a3=0;
    { uint4 q=v0&(uint4)0x0F0F0F0Fu;
      a0=qcom_dot8_acc(x0_0.x,q.x,a0); a0=qcom_dot8_acc(x0_0.y,q.y,a0); a0=qcom_dot8_acc(x0_0.z,q.z,a0); a0=qcom_dot8_acc(x0_0.w,q.w,a0);
      a1=qcom_dot8_acc(x1_0.x,q.x,a1); a1=qcom_dot8_acc(x1_0.y,q.y,a1); a1=qcom_dot8_acc(x1_0.z,q.z,a1); a1=qcom_dot8_acc(x1_0.w,q.w,a1);
      a2=qcom_dot8_acc(x2_0.x,q.x,a2); a2=qcom_dot8_acc(x2_0.y,q.y,a2); a2=qcom_dot8_acc(x2_0.z,q.z,a2); a2=qcom_dot8_acc(x2_0.w,q.w,a2);
      a3=qcom_dot8_acc(x3_0.x,q.x,a3); a3=qcom_dot8_acc(x3_0.y,q.y,a3); a3=qcom_dot8_acc(x3_0.z,q.z,a3); a3=qcom_dot8_acc(x3_0.w,q.w,a3);
    }
    { uint4 q=(v0>>4)&(uint4)0x0F0F0F0Fu;
      a0=qcom_dot8_acc(x0_1.x,q.x,a0); a0=qcom_dot8_acc(x0_1.y,q.y,a0); a0=qcom_dot8_acc(x0_1.z,q.z,a0); a0=qcom_dot8_acc(x0_1.w,q.w,a0);
      a1=qcom_dot8_acc(x1_1.x,q.x,a1); a1=qcom_dot8_acc(x1_1.y,q.y,a1); a1=qcom_dot8_acc(x1_1.z,q.z,a1); a1=qcom_dot8_acc(x1_1.w,q.w,a1);
      a2=qcom_dot8_acc(x2_1.x,q.x,a2); a2=qcom_dot8_acc(x2_1.y,q.y,a2); a2=qcom_dot8_acc(x2_1.z,q.z,a2); a2=qcom_dot8_acc(x2_1.w,q.w,a2);
      a3=qcom_dot8_acc(x3_1.x,q.x,a3); a3=qcom_dot8_acc(x3_1.y,q.y,a3); a3=qcom_dot8_acc(x3_1.z,q.z,a3); a3=qcom_dot8_acc(x3_1.w,q.w,a3);
    }
    { uint4 q=v1&(uint4)0x0F0F0F0Fu;
      a0=qcom_dot8_acc(x0_2.x,q.x,a0); a0=qcom_dot8_acc(x0_2.y,q.y,a0); a0=qcom_dot8_acc(x0_2.z,q.z,a0); a0=qcom_dot8_acc(x0_2.w,q.w,a0);
      a1=qcom_dot8_acc(x1_2.x,q.x,a1); a1=qcom_dot8_acc(x1_2.y,q.y,a1); a1=qcom_dot8_acc(x1_2.z,q.z,a1); a1=qcom_dot8_acc(x1_2.w,q.w,a1);
      a2=qcom_dot8_acc(x2_2.x,q.x,a2); a2=qcom_dot8_acc(x2_2.y,q.y,a2); a2=qcom_dot8_acc(x2_2.z,q.z,a2); a2=qcom_dot8_acc(x2_2.w,q.w,a2);
      a3=qcom_dot8_acc(x3_2.x,q.x,a3); a3=qcom_dot8_acc(x3_2.y,q.y,a3); a3=qcom_dot8_acc(x3_2.z,q.z,a3); a3=qcom_dot8_acc(x3_2.w,q.w,a3);
    }
    { uint4 q=(v1>>4)&(uint4)0x0F0F0F0Fu;
      a0=qcom_dot8_acc(x0_3.x,q.x,a0); a0=qcom_dot8_acc(x0_3.y,q.y,a0); a0=qcom_dot8_acc(x0_3.z,q.z,a0); a0=qcom_dot8_acc(x0_3.w,q.w,a0);
      a1=qcom_dot8_acc(x1_3.x,q.x,a1); a1=qcom_dot8_acc(x1_3.y,q.y,a1); a1=qcom_dot8_acc(x1_3.z,q.z,a1); a1=qcom_dot8_acc(x1_3.w,q.w,a1);
      a2=qcom_dot8_acc(x2_3.x,q.x,a2); a2=qcom_dot8_acc(x2_3.y,q.y,a2); a2=qcom_dot8_acc(x2_3.z,q.z,a2); a2=qcom_dot8_acc(x2_3.w,q.w,a2);
      a3=qcom_dot8_acc(x3_3.x,q.x,a3); a3=qcom_dot8_acc(x3_3.y,q.y,a3); a3=qcom_dot8_acc(x3_3.z,q.z,a3); a3=qcom_dot8_acc(x3_3.w,q.w,a3);
    }
    f2_0=mad(dm.x*xd0.x,(float)a0,mad(dm.y,xd0.y,f2_0));
    f2_1=mad(dm.x*xd1.x,(float)a1,mad(dm.y,xd1.y,f2_1));
    f2_2=mad(dm.x*xd2.x,(float)a2,mad(dm.y,xd2.y,f2_2));
    f2_3=mad(dm.x*xd3.x,(float)a3,mad(dm.y,xd3.y,f2_3));
  }
  mem_fence(CLK_GLOBAL_MEM_FENCE);
  { uint4 v0=W[(b*M+3*MR+t)*2]; uint4 v1=W[(b*M+3*MR+t)*2+1]; float2 dm=convert_float2(DM[b*M+3*MR+t]);
    int a0=0,a1=0,a2=0,a3=0;
    { uint4 q=v0&(uint4)0x0F0F0F0Fu;
      a0=qcom_dot8_acc(x0_0.x,q.x,a0); a0=qcom_dot8_acc(x0_0.y,q.y,a0); a0=qcom_dot8_acc(x0_0.z,q.z,a0); a0=qcom_dot8_acc(x0_0.w,q.w,a0);
      a1=qcom_dot8_acc(x1_0.x,q.x,a1); a1=qcom_dot8_acc(x1_0.y,q.y,a1); a1=qcom_dot8_acc(x1_0.z,q.z,a1); a1=qcom_dot8_acc(x1_0.w,q.w,a1);
      a2=qcom_dot8_acc(x2_0.x,q.x,a2); a2=qcom_dot8_acc(x2_0.y,q.y,a2); a2=qcom_dot8_acc(x2_0.z,q.z,a2); a2=qcom_dot8_acc(x2_0.w,q.w,a2);
      a3=qcom_dot8_acc(x3_0.x,q.x,a3); a3=qcom_dot8_acc(x3_0.y,q.y,a3); a3=qcom_dot8_acc(x3_0.z,q.z,a3); a3=qcom_dot8_acc(x3_0.w,q.w,a3);
    }
    { uint4 q=(v0>>4)&(uint4)0x0F0F0F0Fu;
      a0=qcom_dot8_acc(x0_1.x,q.x,a0); a0=qcom_dot8_acc(x0_1.y,q.y,a0); a0=qcom_dot8_acc(x0_1.z,q.z,a0); a0=qcom_dot8_acc(x0_1.w,q.w,a0);
      a1=qcom_dot8_acc(x1_1.x,q.x,a1); a1=qcom_dot8_acc(x1_1.y,q.y,a1); a1=qcom_dot8_acc(x1_1.z,q.z,a1); a1=qcom_dot8_acc(x1_1.w,q.w,a1);
      a2=qcom_dot8_acc(x2_1.x,q.x,a2); a2=qcom_dot8_acc(x2_1.y,q.y,a2); a2=qcom_dot8_acc(x2_1.z,q.z,a2); a2=qcom_dot8_acc(x2_1.w,q.w,a2);
      a3=qcom_dot8_acc(x3_1.x,q.x,a3); a3=qcom_dot8_acc(x3_1.y,q.y,a3); a3=qcom_dot8_acc(x3_1.z,q.z,a3); a3=qcom_dot8_acc(x3_1.w,q.w,a3);
    }
    { uint4 q=v1&(uint4)0x0F0F0F0Fu;
      a0=qcom_dot8_acc(x0_2.x,q.x,a0); a0=qcom_dot8_acc(x0_2.y,q.y,a0); a0=qcom_dot8_acc(x0_2.z,q.z,a0); a0=qcom_dot8_acc(x0_2.w,q.w,a0);
      a1=qcom_dot8_acc(x1_2.x,q.x,a1); a1=qcom_dot8_acc(x1_2.y,q.y,a1); a1=qcom_dot8_acc(x1_2.z,q.z,a1); a1=qcom_dot8_acc(x1_2.w,q.w,a1);
      a2=qcom_dot8_acc(x2_2.x,q.x,a2); a2=qcom_dot8_acc(x2_2.y,q.y,a2); a2=qcom_dot8_acc(x2_2.z,q.z,a2); a2=qcom_dot8_acc(x2_2.w,q.w,a2);
      a3=qcom_dot8_acc(x3_2.x,q.x,a3); a3=qcom_dot8_acc(x3_2.y,q.y,a3); a3=qcom_dot8_acc(x3_2.z,q.z,a3); a3=qcom_dot8_acc(x3_2.w,q.w,a3);
    }
    { uint4 q=(v1>>4)&(uint4)0x0F0F0F0Fu;
      a0=qcom_dot8_acc(x0_3.x,q.x,a0); a0=qcom_dot8_acc(x0_3.y,q.y,a0); a0=qcom_dot8_acc(x0_3.z,q.z,a0); a0=qcom_dot8_acc(x0_3.w,q.w,a0);
      a1=qcom_dot8_acc(x1_3.x,q.x,a1); a1=qcom_dot8_acc(x1_3.y,q.y,a1); a1=qcom_dot8_acc(x1_3.z,q.z,a1); a1=qcom_dot8_acc(x1_3.w,q.w,a1);
      a2=qcom_dot8_acc(x2_3.x,q.x,a2); a2=qcom_dot8_acc(x2_3.y,q.y,a2); a2=qcom_dot8_acc(x2_3.z,q.z,a2); a2=qcom_dot8_acc(x2_3.w,q.w,a2);
      a3=qcom_dot8_acc(x3_3.x,q.x,a3); a3=qcom_dot8_acc(x3_3.y,q.y,a3); a3=qcom_dot8_acc(x3_3.z,q.z,a3); a3=qcom_dot8_acc(x3_3.w,q.w,a3);
    }
    f3_0=mad(dm.x*xd0.x,(float)a0,mad(dm.y,xd0.y,f3_0));
    f3_1=mad(dm.x*xd1.x,(float)a1,mad(dm.y,xd1.y,f3_1));
    f3_2=mad(dm.x*xd2.x,(float)a2,mad(dm.y,xd2.y,f3_2));
    f3_3=mad(dm.x*xd3.x,(float)a3,mad(dm.y,xd3.y,f3_3));
  }
  mem_fence(CLK_GLOBAL_MEM_FENCE);
  { uint4 v0=W[(b*M+4*MR+t)*2]; uint4 v1=W[(b*M+4*MR+t)*2+1]; float2 dm=convert_float2(DM[b*M+4*MR+t]);
    int a0=0,a1=0,a2=0,a3=0;
    { uint4 q=v0&(uint4)0x0F0F0F0Fu;
      a0=qcom_dot8_acc(x0_0.x,q.x,a0); a0=qcom_dot8_acc(x0_0.y,q.y,a0); a0=qcom_dot8_acc(x0_0.z,q.z,a0); a0=qcom_dot8_acc(x0_0.w,q.w,a0);
      a1=qcom_dot8_acc(x1_0.x,q.x,a1); a1=qcom_dot8_acc(x1_0.y,q.y,a1); a1=qcom_dot8_acc(x1_0.z,q.z,a1); a1=qcom_dot8_acc(x1_0.w,q.w,a1);
      a2=qcom_dot8_acc(x2_0.x,q.x,a2); a2=qcom_dot8_acc(x2_0.y,q.y,a2); a2=qcom_dot8_acc(x2_0.z,q.z,a2); a2=qcom_dot8_acc(x2_0.w,q.w,a2);
      a3=qcom_dot8_acc(x3_0.x,q.x,a3); a3=qcom_dot8_acc(x3_0.y,q.y,a3); a3=qcom_dot8_acc(x3_0.z,q.z,a3); a3=qcom_dot8_acc(x3_0.w,q.w,a3);
    }
    { uint4 q=(v0>>4)&(uint4)0x0F0F0F0Fu;
      a0=qcom_dot8_acc(x0_1.x,q.x,a0); a0=qcom_dot8_acc(x0_1.y,q.y,a0); a0=qcom_dot8_acc(x0_1.z,q.z,a0); a0=qcom_dot8_acc(x0_1.w,q.w,a0);
      a1=qcom_dot8_acc(x1_1.x,q.x,a1); a1=qcom_dot8_acc(x1_1.y,q.y,a1); a1=qcom_dot8_acc(x1_1.z,q.z,a1); a1=qcom_dot8_acc(x1_1.w,q.w,a1);
      a2=qcom_dot8_acc(x2_1.x,q.x,a2); a2=qcom_dot8_acc(x2_1.y,q.y,a2); a2=qcom_dot8_acc(x2_1.z,q.z,a2); a2=qcom_dot8_acc(x2_1.w,q.w,a2);
      a3=qcom_dot8_acc(x3_1.x,q.x,a3); a3=qcom_dot8_acc(x3_1.y,q.y,a3); a3=qcom_dot8_acc(x3_1.z,q.z,a3); a3=qcom_dot8_acc(x3_1.w,q.w,a3);
    }
    { uint4 q=v1&(uint4)0x0F0F0F0Fu;
      a0=qcom_dot8_acc(x0_2.x,q.x,a0); a0=qcom_dot8_acc(x0_2.y,q.y,a0); a0=qcom_dot8_acc(x0_2.z,q.z,a0); a0=qcom_dot8_acc(x0_2.w,q.w,a0);
      a1=qcom_dot8_acc(x1_2.x,q.x,a1); a1=qcom_dot8_acc(x1_2.y,q.y,a1); a1=qcom_dot8_acc(x1_2.z,q.z,a1); a1=qcom_dot8_acc(x1_2.w,q.w,a1);
      a2=qcom_dot8_acc(x2_2.x,q.x,a2); a2=qcom_dot8_acc(x2_2.y,q.y,a2); a2=qcom_dot8_acc(x2_2.z,q.z,a2); a2=qcom_dot8_acc(x2_2.w,q.w,a2);
      a3=qcom_dot8_acc(x3_2.x,q.x,a3); a3=qcom_dot8_acc(x3_2.y,q.y,a3); a3=qcom_dot8_acc(x3_2.z,q.z,a3); a3=qcom_dot8_acc(x3_2.w,q.w,a3);
    }
    { uint4 q=(v1>>4)&(uint4)0x0F0F0F0Fu;
      a0=qcom_dot8_acc(x0_3.x,q.x,a0); a0=qcom_dot8_acc(x0_3.y,q.y,a0); a0=qcom_dot8_acc(x0_3.z,q.z,a0); a0=qcom_dot8_acc(x0_3.w,q.w,a0);
      a1=qcom_dot8_acc(x1_3.x,q.x,a1); a1=qcom_dot8_acc(x1_3.y,q.y,a1); a1=qcom_dot8_acc(x1_3.z,q.z,a1); a1=qcom_dot8_acc(x1_3.w,q.w,a1);
      a2=qcom_dot8_acc(x2_3.x,q.x,a2); a2=qcom_dot8_acc(x2_3.y,q.y,a2); a2=qcom_dot8_acc(x2_3.z,q.z,a2); a2=qcom_dot8_acc(x2_3.w,q.w,a2);
      a3=qcom_dot8_acc(x3_3.x,q.x,a3); a3=qcom_dot8_acc(x3_3.y,q.y,a3); a3=qcom_dot8_acc(x3_3.z,q.z,a3); a3=qcom_dot8_acc(x3_3.w,q.w,a3);
    }
    f4_0=mad(dm.x*xd0.x,(float)a0,mad(dm.y,xd0.y,f4_0));
    f4_1=mad(dm.x*xd1.x,(float)a1,mad(dm.y,xd1.y,f4_1));
    f4_2=mad(dm.x*xd2.x,(float)a2,mad(dm.y,xd2.y,f4_2));
    f4_3=mad(dm.x*xd3.x,(float)a3,mad(dm.y,xd3.y,f4_3));
  }
  mem_fence(CLK_GLOBAL_MEM_FENCE);
  { uint4 v0=W[(b*M+5*MR+t)*2]; uint4 v1=W[(b*M+5*MR+t)*2+1]; float2 dm=convert_float2(DM[b*M+5*MR+t]);
    int a0=0,a1=0,a2=0,a3=0;
    { uint4 q=v0&(uint4)0x0F0F0F0Fu;
      a0=qcom_dot8_acc(x0_0.x,q.x,a0); a0=qcom_dot8_acc(x0_0.y,q.y,a0); a0=qcom_dot8_acc(x0_0.z,q.z,a0); a0=qcom_dot8_acc(x0_0.w,q.w,a0);
      a1=qcom_dot8_acc(x1_0.x,q.x,a1); a1=qcom_dot8_acc(x1_0.y,q.y,a1); a1=qcom_dot8_acc(x1_0.z,q.z,a1); a1=qcom_dot8_acc(x1_0.w,q.w,a1);
      a2=qcom_dot8_acc(x2_0.x,q.x,a2); a2=qcom_dot8_acc(x2_0.y,q.y,a2); a2=qcom_dot8_acc(x2_0.z,q.z,a2); a2=qcom_dot8_acc(x2_0.w,q.w,a2);
      a3=qcom_dot8_acc(x3_0.x,q.x,a3); a3=qcom_dot8_acc(x3_0.y,q.y,a3); a3=qcom_dot8_acc(x3_0.z,q.z,a3); a3=qcom_dot8_acc(x3_0.w,q.w,a3);
    }
    { uint4 q=(v0>>4)&(uint4)0x0F0F0F0Fu;
      a0=qcom_dot8_acc(x0_1.x,q.x,a0); a0=qcom_dot8_acc(x0_1.y,q.y,a0); a0=qcom_dot8_acc(x0_1.z,q.z,a0); a0=qcom_dot8_acc(x0_1.w,q.w,a0);
      a1=qcom_dot8_acc(x1_1.x,q.x,a1); a1=qcom_dot8_acc(x1_1.y,q.y,a1); a1=qcom_dot8_acc(x1_1.z,q.z,a1); a1=qcom_dot8_acc(x1_1.w,q.w,a1);
      a2=qcom_dot8_acc(x2_1.x,q.x,a2); a2=qcom_dot8_acc(x2_1.y,q.y,a2); a2=qcom_dot8_acc(x2_1.z,q.z,a2); a2=qcom_dot8_acc(x2_1.w,q.w,a2);
      a3=qcom_dot8_acc(x3_1.x,q.x,a3); a3=qcom_dot8_acc(x3_1.y,q.y,a3); a3=qcom_dot8_acc(x3_1.z,q.z,a3); a3=qcom_dot8_acc(x3_1.w,q.w,a3);
    }
    { uint4 q=v1&(uint4)0x0F0F0F0Fu;
      a0=qcom_dot8_acc(x0_2.x,q.x,a0); a0=qcom_dot8_acc(x0_2.y,q.y,a0); a0=qcom_dot8_acc(x0_2.z,q.z,a0); a0=qcom_dot8_acc(x0_2.w,q.w,a0);
      a1=qcom_dot8_acc(x1_2.x,q.x,a1); a1=qcom_dot8_acc(x1_2.y,q.y,a1); a1=qcom_dot8_acc(x1_2.z,q.z,a1); a1=qcom_dot8_acc(x1_2.w,q.w,a1);
      a2=qcom_dot8_acc(x2_2.x,q.x,a2); a2=qcom_dot8_acc(x2_2.y,q.y,a2); a2=qcom_dot8_acc(x2_2.z,q.z,a2); a2=qcom_dot8_acc(x2_2.w,q.w,a2);
      a3=qcom_dot8_acc(x3_2.x,q.x,a3); a3=qcom_dot8_acc(x3_2.y,q.y,a3); a3=qcom_dot8_acc(x3_2.z,q.z,a3); a3=qcom_dot8_acc(x3_2.w,q.w,a3);
    }
    { uint4 q=(v1>>4)&(uint4)0x0F0F0F0Fu;
      a0=qcom_dot8_acc(x0_3.x,q.x,a0); a0=qcom_dot8_acc(x0_3.y,q.y,a0); a0=qcom_dot8_acc(x0_3.z,q.z,a0); a0=qcom_dot8_acc(x0_3.w,q.w,a0);
      a1=qcom_dot8_acc(x1_3.x,q.x,a1); a1=qcom_dot8_acc(x1_3.y,q.y,a1); a1=qcom_dot8_acc(x1_3.z,q.z,a1); a1=qcom_dot8_acc(x1_3.w,q.w,a1);
      a2=qcom_dot8_acc(x2_3.x,q.x,a2); a2=qcom_dot8_acc(x2_3.y,q.y,a2); a2=qcom_dot8_acc(x2_3.z,q.z,a2); a2=qcom_dot8_acc(x2_3.w,q.w,a2);
      a3=qcom_dot8_acc(x3_3.x,q.x,a3); a3=qcom_dot8_acc(x3_3.y,q.y,a3); a3=qcom_dot8_acc(x3_3.z,q.z,a3); a3=qcom_dot8_acc(x3_3.w,q.w,a3);
    }
    f5_0=mad(dm.x*xd0.x,(float)a0,mad(dm.y,xd0.y,f5_0));
    f5_1=mad(dm.x*xd1.x,(float)a1,mad(dm.y,xd1.y,f5_1));
    f5_2=mad(dm.x*xd2.x,(float)a2,mad(dm.y,xd2.y,f5_2));
    f5_3=mad(dm.x*xd3.x,(float)a3,mad(dm.y,xd3.y,f5_3));
  }
  mem_fence(CLK_GLOBAL_MEM_FENCE);
  { uint4 v0=W[(b*M+6*MR+t)*2]; uint4 v1=W[(b*M+6*MR+t)*2+1]; float2 dm=convert_float2(DM[b*M+6*MR+t]);
    int a0=0,a1=0,a2=0,a3=0;
    { uint4 q=v0&(uint4)0x0F0F0F0Fu;
      a0=qcom_dot8_acc(x0_0.x,q.x,a0); a0=qcom_dot8_acc(x0_0.y,q.y,a0); a0=qcom_dot8_acc(x0_0.z,q.z,a0); a0=qcom_dot8_acc(x0_0.w,q.w,a0);
      a1=qcom_dot8_acc(x1_0.x,q.x,a1); a1=qcom_dot8_acc(x1_0.y,q.y,a1); a1=qcom_dot8_acc(x1_0.z,q.z,a1); a1=qcom_dot8_acc(x1_0.w,q.w,a1);
      a2=qcom_dot8_acc(x2_0.x,q.x,a2); a2=qcom_dot8_acc(x2_0.y,q.y,a2); a2=qcom_dot8_acc(x2_0.z,q.z,a2); a2=qcom_dot8_acc(x2_0.w,q.w,a2);
      a3=qcom_dot8_acc(x3_0.x,q.x,a3); a3=qcom_dot8_acc(x3_0.y,q.y,a3); a3=qcom_dot8_acc(x3_0.z,q.z,a3); a3=qcom_dot8_acc(x3_0.w,q.w,a3);
    }
    { uint4 q=(v0>>4)&(uint4)0x0F0F0F0Fu;
      a0=qcom_dot8_acc(x0_1.x,q.x,a0); a0=qcom_dot8_acc(x0_1.y,q.y,a0); a0=qcom_dot8_acc(x0_1.z,q.z,a0); a0=qcom_dot8_acc(x0_1.w,q.w,a0);
      a1=qcom_dot8_acc(x1_1.x,q.x,a1); a1=qcom_dot8_acc(x1_1.y,q.y,a1); a1=qcom_dot8_acc(x1_1.z,q.z,a1); a1=qcom_dot8_acc(x1_1.w,q.w,a1);
      a2=qcom_dot8_acc(x2_1.x,q.x,a2); a2=qcom_dot8_acc(x2_1.y,q.y,a2); a2=qcom_dot8_acc(x2_1.z,q.z,a2); a2=qcom_dot8_acc(x2_1.w,q.w,a2);
      a3=qcom_dot8_acc(x3_1.x,q.x,a3); a3=qcom_dot8_acc(x3_1.y,q.y,a3); a3=qcom_dot8_acc(x3_1.z,q.z,a3); a3=qcom_dot8_acc(x3_1.w,q.w,a3);
    }
    { uint4 q=v1&(uint4)0x0F0F0F0Fu;
      a0=qcom_dot8_acc(x0_2.x,q.x,a0); a0=qcom_dot8_acc(x0_2.y,q.y,a0); a0=qcom_dot8_acc(x0_2.z,q.z,a0); a0=qcom_dot8_acc(x0_2.w,q.w,a0);
      a1=qcom_dot8_acc(x1_2.x,q.x,a1); a1=qcom_dot8_acc(x1_2.y,q.y,a1); a1=qcom_dot8_acc(x1_2.z,q.z,a1); a1=qcom_dot8_acc(x1_2.w,q.w,a1);
      a2=qcom_dot8_acc(x2_2.x,q.x,a2); a2=qcom_dot8_acc(x2_2.y,q.y,a2); a2=qcom_dot8_acc(x2_2.z,q.z,a2); a2=qcom_dot8_acc(x2_2.w,q.w,a2);
      a3=qcom_dot8_acc(x3_2.x,q.x,a3); a3=qcom_dot8_acc(x3_2.y,q.y,a3); a3=qcom_dot8_acc(x3_2.z,q.z,a3); a3=qcom_dot8_acc(x3_2.w,q.w,a3);
    }
    { uint4 q=(v1>>4)&(uint4)0x0F0F0F0Fu;
      a0=qcom_dot8_acc(x0_3.x,q.x,a0); a0=qcom_dot8_acc(x0_3.y,q.y,a0); a0=qcom_dot8_acc(x0_3.z,q.z,a0); a0=qcom_dot8_acc(x0_3.w,q.w,a0);
      a1=qcom_dot8_acc(x1_3.x,q.x,a1); a1=qcom_dot8_acc(x1_3.y,q.y,a1); a1=qcom_dot8_acc(x1_3.z,q.z,a1); a1=qcom_dot8_acc(x1_3.w,q.w,a1);
      a2=qcom_dot8_acc(x2_3.x,q.x,a2); a2=qcom_dot8_acc(x2_3.y,q.y,a2); a2=qcom_dot8_acc(x2_3.z,q.z,a2); a2=qcom_dot8_acc(x2_3.w,q.w,a2);
      a3=qcom_dot8_acc(x3_3.x,q.x,a3); a3=qcom_dot8_acc(x3_3.y,q.y,a3); a3=qcom_dot8_acc(x3_3.z,q.z,a3); a3=qcom_dot8_acc(x3_3.w,q.w,a3);
    }
    f6_0=mad(dm.x*xd0.x,(float)a0,mad(dm.y,xd0.y,f6_0));
    f6_1=mad(dm.x*xd1.x,(float)a1,mad(dm.y,xd1.y,f6_1));
    f6_2=mad(dm.x*xd2.x,(float)a2,mad(dm.y,xd2.y,f6_2));
    f6_3=mad(dm.x*xd3.x,(float)a3,mad(dm.y,xd3.y,f6_3));
  }
  mem_fence(CLK_GLOBAL_MEM_FENCE);
  { uint4 v0=W[(b*M+7*MR+t)*2]; uint4 v1=W[(b*M+7*MR+t)*2+1]; float2 dm=convert_float2(DM[b*M+7*MR+t]);
    int a0=0,a1=0,a2=0,a3=0;
    { uint4 q=v0&(uint4)0x0F0F0F0Fu;
      a0=qcom_dot8_acc(x0_0.x,q.x,a0); a0=qcom_dot8_acc(x0_0.y,q.y,a0); a0=qcom_dot8_acc(x0_0.z,q.z,a0); a0=qcom_dot8_acc(x0_0.w,q.w,a0);
      a1=qcom_dot8_acc(x1_0.x,q.x,a1); a1=qcom_dot8_acc(x1_0.y,q.y,a1); a1=qcom_dot8_acc(x1_0.z,q.z,a1); a1=qcom_dot8_acc(x1_0.w,q.w,a1);
      a2=qcom_dot8_acc(x2_0.x,q.x,a2); a2=qcom_dot8_acc(x2_0.y,q.y,a2); a2=qcom_dot8_acc(x2_0.z,q.z,a2); a2=qcom_dot8_acc(x2_0.w,q.w,a2);
      a3=qcom_dot8_acc(x3_0.x,q.x,a3); a3=qcom_dot8_acc(x3_0.y,q.y,a3); a3=qcom_dot8_acc(x3_0.z,q.z,a3); a3=qcom_dot8_acc(x3_0.w,q.w,a3);
    }
    { uint4 q=(v0>>4)&(uint4)0x0F0F0F0Fu;
      a0=qcom_dot8_acc(x0_1.x,q.x,a0); a0=qcom_dot8_acc(x0_1.y,q.y,a0); a0=qcom_dot8_acc(x0_1.z,q.z,a0); a0=qcom_dot8_acc(x0_1.w,q.w,a0);
      a1=qcom_dot8_acc(x1_1.x,q.x,a1); a1=qcom_dot8_acc(x1_1.y,q.y,a1); a1=qcom_dot8_acc(x1_1.z,q.z,a1); a1=qcom_dot8_acc(x1_1.w,q.w,a1);
      a2=qcom_dot8_acc(x2_1.x,q.x,a2); a2=qcom_dot8_acc(x2_1.y,q.y,a2); a2=qcom_dot8_acc(x2_1.z,q.z,a2); a2=qcom_dot8_acc(x2_1.w,q.w,a2);
      a3=qcom_dot8_acc(x3_1.x,q.x,a3); a3=qcom_dot8_acc(x3_1.y,q.y,a3); a3=qcom_dot8_acc(x3_1.z,q.z,a3); a3=qcom_dot8_acc(x3_1.w,q.w,a3);
    }
    { uint4 q=v1&(uint4)0x0F0F0F0Fu;
      a0=qcom_dot8_acc(x0_2.x,q.x,a0); a0=qcom_dot8_acc(x0_2.y,q.y,a0); a0=qcom_dot8_acc(x0_2.z,q.z,a0); a0=qcom_dot8_acc(x0_2.w,q.w,a0);
      a1=qcom_dot8_acc(x1_2.x,q.x,a1); a1=qcom_dot8_acc(x1_2.y,q.y,a1); a1=qcom_dot8_acc(x1_2.z,q.z,a1); a1=qcom_dot8_acc(x1_2.w,q.w,a1);
      a2=qcom_dot8_acc(x2_2.x,q.x,a2); a2=qcom_dot8_acc(x2_2.y,q.y,a2); a2=qcom_dot8_acc(x2_2.z,q.z,a2); a2=qcom_dot8_acc(x2_2.w,q.w,a2);
      a3=qcom_dot8_acc(x3_2.x,q.x,a3); a3=qcom_dot8_acc(x3_2.y,q.y,a3); a3=qcom_dot8_acc(x3_2.z,q.z,a3); a3=qcom_dot8_acc(x3_2.w,q.w,a3);
    }
    { uint4 q=(v1>>4)&(uint4)0x0F0F0F0Fu;
      a0=qcom_dot8_acc(x0_3.x,q.x,a0); a0=qcom_dot8_acc(x0_3.y,q.y,a0); a0=qcom_dot8_acc(x0_3.z,q.z,a0); a0=qcom_dot8_acc(x0_3.w,q.w,a0);
      a1=qcom_dot8_acc(x1_3.x,q.x,a1); a1=qcom_dot8_acc(x1_3.y,q.y,a1); a1=qcom_dot8_acc(x1_3.z,q.z,a1); a1=qcom_dot8_acc(x1_3.w,q.w,a1);
      a2=qcom_dot8_acc(x2_3.x,q.x,a2); a2=qcom_dot8_acc(x2_3.y,q.y,a2); a2=qcom_dot8_acc(x2_3.z,q.z,a2); a2=qcom_dot8_acc(x2_3.w,q.w,a2);
      a3=qcom_dot8_acc(x3_3.x,q.x,a3); a3=qcom_dot8_acc(x3_3.y,q.y,a3); a3=qcom_dot8_acc(x3_3.z,q.z,a3); a3=qcom_dot8_acc(x3_3.w,q.w,a3);
    }
    f7_0=mad(dm.x*xd0.x,(float)a0,mad(dm.y,xd0.y,f7_0));
    f7_1=mad(dm.x*xd1.x,(float)a1,mad(dm.y,xd1.y,f7_1));
    f7_2=mad(dm.x*xd2.x,(float)a2,mad(dm.y,xd2.y,f7_2));
    f7_3=mad(dm.x*xd3.x,(float)a3,mad(dm.y,xd3.y,f7_3));
  }
  mem_fence(CLK_GLOBAL_MEM_FENCE);
  { uint4 v0=W[(b*M+8*MR+t)*2]; uint4 v1=W[(b*M+8*MR+t)*2+1]; float2 dm=convert_float2(DM[b*M+8*MR+t]);
    int a0=0,a1=0,a2=0,a3=0;
    { uint4 q=v0&(uint4)0x0F0F0F0Fu;
      a0=qcom_dot8_acc(x0_0.x,q.x,a0); a0=qcom_dot8_acc(x0_0.y,q.y,a0); a0=qcom_dot8_acc(x0_0.z,q.z,a0); a0=qcom_dot8_acc(x0_0.w,q.w,a0);
      a1=qcom_dot8_acc(x1_0.x,q.x,a1); a1=qcom_dot8_acc(x1_0.y,q.y,a1); a1=qcom_dot8_acc(x1_0.z,q.z,a1); a1=qcom_dot8_acc(x1_0.w,q.w,a1);
      a2=qcom_dot8_acc(x2_0.x,q.x,a2); a2=qcom_dot8_acc(x2_0.y,q.y,a2); a2=qcom_dot8_acc(x2_0.z,q.z,a2); a2=qcom_dot8_acc(x2_0.w,q.w,a2);
      a3=qcom_dot8_acc(x3_0.x,q.x,a3); a3=qcom_dot8_acc(x3_0.y,q.y,a3); a3=qcom_dot8_acc(x3_0.z,q.z,a3); a3=qcom_dot8_acc(x3_0.w,q.w,a3);
    }
    { uint4 q=(v0>>4)&(uint4)0x0F0F0F0Fu;
      a0=qcom_dot8_acc(x0_1.x,q.x,a0); a0=qcom_dot8_acc(x0_1.y,q.y,a0); a0=qcom_dot8_acc(x0_1.z,q.z,a0); a0=qcom_dot8_acc(x0_1.w,q.w,a0);
      a1=qcom_dot8_acc(x1_1.x,q.x,a1); a1=qcom_dot8_acc(x1_1.y,q.y,a1); a1=qcom_dot8_acc(x1_1.z,q.z,a1); a1=qcom_dot8_acc(x1_1.w,q.w,a1);
      a2=qcom_dot8_acc(x2_1.x,q.x,a2); a2=qcom_dot8_acc(x2_1.y,q.y,a2); a2=qcom_dot8_acc(x2_1.z,q.z,a2); a2=qcom_dot8_acc(x2_1.w,q.w,a2);
      a3=qcom_dot8_acc(x3_1.x,q.x,a3); a3=qcom_dot8_acc(x3_1.y,q.y,a3); a3=qcom_dot8_acc(x3_1.z,q.z,a3); a3=qcom_dot8_acc(x3_1.w,q.w,a3);
    }
    { uint4 q=v1&(uint4)0x0F0F0F0Fu;
      a0=qcom_dot8_acc(x0_2.x,q.x,a0); a0=qcom_dot8_acc(x0_2.y,q.y,a0); a0=qcom_dot8_acc(x0_2.z,q.z,a0); a0=qcom_dot8_acc(x0_2.w,q.w,a0);
      a1=qcom_dot8_acc(x1_2.x,q.x,a1); a1=qcom_dot8_acc(x1_2.y,q.y,a1); a1=qcom_dot8_acc(x1_2.z,q.z,a1); a1=qcom_dot8_acc(x1_2.w,q.w,a1);
      a2=qcom_dot8_acc(x2_2.x,q.x,a2); a2=qcom_dot8_acc(x2_2.y,q.y,a2); a2=qcom_dot8_acc(x2_2.z,q.z,a2); a2=qcom_dot8_acc(x2_2.w,q.w,a2);
      a3=qcom_dot8_acc(x3_2.x,q.x,a3); a3=qcom_dot8_acc(x3_2.y,q.y,a3); a3=qcom_dot8_acc(x3_2.z,q.z,a3); a3=qcom_dot8_acc(x3_2.w,q.w,a3);
    }
    { uint4 q=(v1>>4)&(uint4)0x0F0F0F0Fu;
      a0=qcom_dot8_acc(x0_3.x,q.x,a0); a0=qcom_dot8_acc(x0_3.y,q.y,a0); a0=qcom_dot8_acc(x0_3.z,q.z,a0); a0=qcom_dot8_acc(x0_3.w,q.w,a0);
      a1=qcom_dot8_acc(x1_3.x,q.x,a1); a1=qcom_dot8_acc(x1_3.y,q.y,a1); a1=qcom_dot8_acc(x1_3.z,q.z,a1); a1=qcom_dot8_acc(x1_3.w,q.w,a1);
      a2=qcom_dot8_acc(x2_3.x,q.x,a2); a2=qcom_dot8_acc(x2_3.y,q.y,a2); a2=qcom_dot8_acc(x2_3.z,q.z,a2); a2=qcom_dot8_acc(x2_3.w,q.w,a2);
      a3=qcom_dot8_acc(x3_3.x,q.x,a3); a3=qcom_dot8_acc(x3_3.y,q.y,a3); a3=qcom_dot8_acc(x3_3.z,q.z,a3); a3=qcom_dot8_acc(x3_3.w,q.w,a3);
    }
    f8_0=mad(dm.x*xd0.x,(float)a0,mad(dm.y,xd0.y,f8_0));
    f8_1=mad(dm.x*xd1.x,(float)a1,mad(dm.y,xd1.y,f8_1));
    f8_2=mad(dm.x*xd2.x,(float)a2,mad(dm.y,xd2.y,f8_2));
    f8_3=mad(dm.x*xd3.x,(float)a3,mad(dm.y,xd3.y,f8_3));
  }
  mem_fence(CLK_GLOBAL_MEM_FENCE);
  { uint4 v0=W[(b*M+9*MR+t)*2]; uint4 v1=W[(b*M+9*MR+t)*2+1]; float2 dm=convert_float2(DM[b*M+9*MR+t]);
    int a0=0,a1=0,a2=0,a3=0;
    { uint4 q=v0&(uint4)0x0F0F0F0Fu;
      a0=qcom_dot8_acc(x0_0.x,q.x,a0); a0=qcom_dot8_acc(x0_0.y,q.y,a0); a0=qcom_dot8_acc(x0_0.z,q.z,a0); a0=qcom_dot8_acc(x0_0.w,q.w,a0);
      a1=qcom_dot8_acc(x1_0.x,q.x,a1); a1=qcom_dot8_acc(x1_0.y,q.y,a1); a1=qcom_dot8_acc(x1_0.z,q.z,a1); a1=qcom_dot8_acc(x1_0.w,q.w,a1);
      a2=qcom_dot8_acc(x2_0.x,q.x,a2); a2=qcom_dot8_acc(x2_0.y,q.y,a2); a2=qcom_dot8_acc(x2_0.z,q.z,a2); a2=qcom_dot8_acc(x2_0.w,q.w,a2);
      a3=qcom_dot8_acc(x3_0.x,q.x,a3); a3=qcom_dot8_acc(x3_0.y,q.y,a3); a3=qcom_dot8_acc(x3_0.z,q.z,a3); a3=qcom_dot8_acc(x3_0.w,q.w,a3);
    }
    { uint4 q=(v0>>4)&(uint4)0x0F0F0F0Fu;
      a0=qcom_dot8_acc(x0_1.x,q.x,a0); a0=qcom_dot8_acc(x0_1.y,q.y,a0); a0=qcom_dot8_acc(x0_1.z,q.z,a0); a0=qcom_dot8_acc(x0_1.w,q.w,a0);
      a1=qcom_dot8_acc(x1_1.x,q.x,a1); a1=qcom_dot8_acc(x1_1.y,q.y,a1); a1=qcom_dot8_acc(x1_1.z,q.z,a1); a1=qcom_dot8_acc(x1_1.w,q.w,a1);
      a2=qcom_dot8_acc(x2_1.x,q.x,a2); a2=qcom_dot8_acc(x2_1.y,q.y,a2); a2=qcom_dot8_acc(x2_1.z,q.z,a2); a2=qcom_dot8_acc(x2_1.w,q.w,a2);
      a3=qcom_dot8_acc(x3_1.x,q.x,a3); a3=qcom_dot8_acc(x3_1.y,q.y,a3); a3=qcom_dot8_acc(x3_1.z,q.z,a3); a3=qcom_dot8_acc(x3_1.w,q.w,a3);
    }
    { uint4 q=v1&(uint4)0x0F0F0F0Fu;
      a0=qcom_dot8_acc(x0_2.x,q.x,a0); a0=qcom_dot8_acc(x0_2.y,q.y,a0); a0=qcom_dot8_acc(x0_2.z,q.z,a0); a0=qcom_dot8_acc(x0_2.w,q.w,a0);
      a1=qcom_dot8_acc(x1_2.x,q.x,a1); a1=qcom_dot8_acc(x1_2.y,q.y,a1); a1=qcom_dot8_acc(x1_2.z,q.z,a1); a1=qcom_dot8_acc(x1_2.w,q.w,a1);
      a2=qcom_dot8_acc(x2_2.x,q.x,a2); a2=qcom_dot8_acc(x2_2.y,q.y,a2); a2=qcom_dot8_acc(x2_2.z,q.z,a2); a2=qcom_dot8_acc(x2_2.w,q.w,a2);
      a3=qcom_dot8_acc(x3_2.x,q.x,a3); a3=qcom_dot8_acc(x3_2.y,q.y,a3); a3=qcom_dot8_acc(x3_2.z,q.z,a3); a3=qcom_dot8_acc(x3_2.w,q.w,a3);
    }
    { uint4 q=(v1>>4)&(uint4)0x0F0F0F0Fu;
      a0=qcom_dot8_acc(x0_3.x,q.x,a0); a0=qcom_dot8_acc(x0_3.y,q.y,a0); a0=qcom_dot8_acc(x0_3.z,q.z,a0); a0=qcom_dot8_acc(x0_3.w,q.w,a0);
      a1=qcom_dot8_acc(x1_3.x,q.x,a1); a1=qcom_dot8_acc(x1_3.y,q.y,a1); a1=qcom_dot8_acc(x1_3.z,q.z,a1); a1=qcom_dot8_acc(x1_3.w,q.w,a1);
      a2=qcom_dot8_acc(x2_3.x,q.x,a2); a2=qcom_dot8_acc(x2_3.y,q.y,a2); a2=qcom_dot8_acc(x2_3.z,q.z,a2); a2=qcom_dot8_acc(x2_3.w,q.w,a2);
      a3=qcom_dot8_acc(x3_3.x,q.x,a3); a3=qcom_dot8_acc(x3_3.y,q.y,a3); a3=qcom_dot8_acc(x3_3.z,q.z,a3); a3=qcom_dot8_acc(x3_3.w,q.w,a3);
    }
    f9_0=mad(dm.x*xd0.x,(float)a0,mad(dm.y,xd0.y,f9_0));
    f9_1=mad(dm.x*xd1.x,(float)a1,mad(dm.y,xd1.y,f9_1));
    f9_2=mad(dm.x*xd2.x,(float)a2,mad(dm.y,xd2.y,f9_2));
    f9_3=mad(dm.x*xd3.x,(float)a3,mad(dm.y,xd3.y,f9_3));
  }
  mem_fence(CLK_GLOBAL_MEM_FENCE);
  { uint4 v0=W[(b*M+10*MR+t)*2]; uint4 v1=W[(b*M+10*MR+t)*2+1]; float2 dm=convert_float2(DM[b*M+10*MR+t]);
    int a0=0,a1=0,a2=0,a3=0;
    { uint4 q=v0&(uint4)0x0F0F0F0Fu;
      a0=qcom_dot8_acc(x0_0.x,q.x,a0); a0=qcom_dot8_acc(x0_0.y,q.y,a0); a0=qcom_dot8_acc(x0_0.z,q.z,a0); a0=qcom_dot8_acc(x0_0.w,q.w,a0);
      a1=qcom_dot8_acc(x1_0.x,q.x,a1); a1=qcom_dot8_acc(x1_0.y,q.y,a1); a1=qcom_dot8_acc(x1_0.z,q.z,a1); a1=qcom_dot8_acc(x1_0.w,q.w,a1);
      a2=qcom_dot8_acc(x2_0.x,q.x,a2); a2=qcom_dot8_acc(x2_0.y,q.y,a2); a2=qcom_dot8_acc(x2_0.z,q.z,a2); a2=qcom_dot8_acc(x2_0.w,q.w,a2);
      a3=qcom_dot8_acc(x3_0.x,q.x,a3); a3=qcom_dot8_acc(x3_0.y,q.y,a3); a3=qcom_dot8_acc(x3_0.z,q.z,a3); a3=qcom_dot8_acc(x3_0.w,q.w,a3);
    }
    { uint4 q=(v0>>4)&(uint4)0x0F0F0F0Fu;
      a0=qcom_dot8_acc(x0_1.x,q.x,a0); a0=qcom_dot8_acc(x0_1.y,q.y,a0); a0=qcom_dot8_acc(x0_1.z,q.z,a0); a0=qcom_dot8_acc(x0_1.w,q.w,a0);
      a1=qcom_dot8_acc(x1_1.x,q.x,a1); a1=qcom_dot8_acc(x1_1.y,q.y,a1); a1=qcom_dot8_acc(x1_1.z,q.z,a1); a1=qcom_dot8_acc(x1_1.w,q.w,a1);
      a2=qcom_dot8_acc(x2_1.x,q.x,a2); a2=qcom_dot8_acc(x2_1.y,q.y,a2); a2=qcom_dot8_acc(x2_1.z,q.z,a2); a2=qcom_dot8_acc(x2_1.w,q.w,a2);
      a3=qcom_dot8_acc(x3_1.x,q.x,a3); a3=qcom_dot8_acc(x3_1.y,q.y,a3); a3=qcom_dot8_acc(x3_1.z,q.z,a3); a3=qcom_dot8_acc(x3_1.w,q.w,a3);
    }
    { uint4 q=v1&(uint4)0x0F0F0F0Fu;
      a0=qcom_dot8_acc(x0_2.x,q.x,a0); a0=qcom_dot8_acc(x0_2.y,q.y,a0); a0=qcom_dot8_acc(x0_2.z,q.z,a0); a0=qcom_dot8_acc(x0_2.w,q.w,a0);
      a1=qcom_dot8_acc(x1_2.x,q.x,a1); a1=qcom_dot8_acc(x1_2.y,q.y,a1); a1=qcom_dot8_acc(x1_2.z,q.z,a1); a1=qcom_dot8_acc(x1_2.w,q.w,a1);
      a2=qcom_dot8_acc(x2_2.x,q.x,a2); a2=qcom_dot8_acc(x2_2.y,q.y,a2); a2=qcom_dot8_acc(x2_2.z,q.z,a2); a2=qcom_dot8_acc(x2_2.w,q.w,a2);
      a3=qcom_dot8_acc(x3_2.x,q.x,a3); a3=qcom_dot8_acc(x3_2.y,q.y,a3); a3=qcom_dot8_acc(x3_2.z,q.z,a3); a3=qcom_dot8_acc(x3_2.w,q.w,a3);
    }
    { uint4 q=(v1>>4)&(uint4)0x0F0F0F0Fu;
      a0=qcom_dot8_acc(x0_3.x,q.x,a0); a0=qcom_dot8_acc(x0_3.y,q.y,a0); a0=qcom_dot8_acc(x0_3.z,q.z,a0); a0=qcom_dot8_acc(x0_3.w,q.w,a0);
      a1=qcom_dot8_acc(x1_3.x,q.x,a1); a1=qcom_dot8_acc(x1_3.y,q.y,a1); a1=qcom_dot8_acc(x1_3.z,q.z,a1); a1=qcom_dot8_acc(x1_3.w,q.w,a1);
      a2=qcom_dot8_acc(x2_3.x,q.x,a2); a2=qcom_dot8_acc(x2_3.y,q.y,a2); a2=qcom_dot8_acc(x2_3.z,q.z,a2); a2=qcom_dot8_acc(x2_3.w,q.w,a2);
      a3=qcom_dot8_acc(x3_3.x,q.x,a3); a3=qcom_dot8_acc(x3_3.y,q.y,a3); a3=qcom_dot8_acc(x3_3.z,q.z,a3); a3=qcom_dot8_acc(x3_3.w,q.w,a3);
    }
    f10_0=mad(dm.x*xd0.x,(float)a0,mad(dm.y,xd0.y,f10_0));
    f10_1=mad(dm.x*xd1.x,(float)a1,mad(dm.y,xd1.y,f10_1));
    f10_2=mad(dm.x*xd2.x,(float)a2,mad(dm.y,xd2.y,f10_2));
    f10_3=mad(dm.x*xd3.x,(float)a3,mad(dm.y,xd3.y,f10_3));
  }
  mem_fence(CLK_GLOBAL_MEM_FENCE);
  { uint4 v0=W[(b*M+11*MR+t)*2]; uint4 v1=W[(b*M+11*MR+t)*2+1]; float2 dm=convert_float2(DM[b*M+11*MR+t]);
    int a0=0,a1=0,a2=0,a3=0;
    { uint4 q=v0&(uint4)0x0F0F0F0Fu;
      a0=qcom_dot8_acc(x0_0.x,q.x,a0); a0=qcom_dot8_acc(x0_0.y,q.y,a0); a0=qcom_dot8_acc(x0_0.z,q.z,a0); a0=qcom_dot8_acc(x0_0.w,q.w,a0);
      a1=qcom_dot8_acc(x1_0.x,q.x,a1); a1=qcom_dot8_acc(x1_0.y,q.y,a1); a1=qcom_dot8_acc(x1_0.z,q.z,a1); a1=qcom_dot8_acc(x1_0.w,q.w,a1);
      a2=qcom_dot8_acc(x2_0.x,q.x,a2); a2=qcom_dot8_acc(x2_0.y,q.y,a2); a2=qcom_dot8_acc(x2_0.z,q.z,a2); a2=qcom_dot8_acc(x2_0.w,q.w,a2);
      a3=qcom_dot8_acc(x3_0.x,q.x,a3); a3=qcom_dot8_acc(x3_0.y,q.y,a3); a3=qcom_dot8_acc(x3_0.z,q.z,a3); a3=qcom_dot8_acc(x3_0.w,q.w,a3);
    }
    { uint4 q=(v0>>4)&(uint4)0x0F0F0F0Fu;
      a0=qcom_dot8_acc(x0_1.x,q.x,a0); a0=qcom_dot8_acc(x0_1.y,q.y,a0); a0=qcom_dot8_acc(x0_1.z,q.z,a0); a0=qcom_dot8_acc(x0_1.w,q.w,a0);
      a1=qcom_dot8_acc(x1_1.x,q.x,a1); a1=qcom_dot8_acc(x1_1.y,q.y,a1); a1=qcom_dot8_acc(x1_1.z,q.z,a1); a1=qcom_dot8_acc(x1_1.w,q.w,a1);
      a2=qcom_dot8_acc(x2_1.x,q.x,a2); a2=qcom_dot8_acc(x2_1.y,q.y,a2); a2=qcom_dot8_acc(x2_1.z,q.z,a2); a2=qcom_dot8_acc(x2_1.w,q.w,a2);
      a3=qcom_dot8_acc(x3_1.x,q.x,a3); a3=qcom_dot8_acc(x3_1.y,q.y,a3); a3=qcom_dot8_acc(x3_1.z,q.z,a3); a3=qcom_dot8_acc(x3_1.w,q.w,a3);
    }
    { uint4 q=v1&(uint4)0x0F0F0F0Fu;
      a0=qcom_dot8_acc(x0_2.x,q.x,a0); a0=qcom_dot8_acc(x0_2.y,q.y,a0); a0=qcom_dot8_acc(x0_2.z,q.z,a0); a0=qcom_dot8_acc(x0_2.w,q.w,a0);
      a1=qcom_dot8_acc(x1_2.x,q.x,a1); a1=qcom_dot8_acc(x1_2.y,q.y,a1); a1=qcom_dot8_acc(x1_2.z,q.z,a1); a1=qcom_dot8_acc(x1_2.w,q.w,a1);
      a2=qcom_dot8_acc(x2_2.x,q.x,a2); a2=qcom_dot8_acc(x2_2.y,q.y,a2); a2=qcom_dot8_acc(x2_2.z,q.z,a2); a2=qcom_dot8_acc(x2_2.w,q.w,a2);
      a3=qcom_dot8_acc(x3_2.x,q.x,a3); a3=qcom_dot8_acc(x3_2.y,q.y,a3); a3=qcom_dot8_acc(x3_2.z,q.z,a3); a3=qcom_dot8_acc(x3_2.w,q.w,a3);
    }
    { uint4 q=(v1>>4)&(uint4)0x0F0F0F0Fu;
      a0=qcom_dot8_acc(x0_3.x,q.x,a0); a0=qcom_dot8_acc(x0_3.y,q.y,a0); a0=qcom_dot8_acc(x0_3.z,q.z,a0); a0=qcom_dot8_acc(x0_3.w,q.w,a0);
      a1=qcom_dot8_acc(x1_3.x,q.x,a1); a1=qcom_dot8_acc(x1_3.y,q.y,a1); a1=qcom_dot8_acc(x1_3.z,q.z,a1); a1=qcom_dot8_acc(x1_3.w,q.w,a1);
      a2=qcom_dot8_acc(x2_3.x,q.x,a2); a2=qcom_dot8_acc(x2_3.y,q.y,a2); a2=qcom_dot8_acc(x2_3.z,q.z,a2); a2=qcom_dot8_acc(x2_3.w,q.w,a2);
      a3=qcom_dot8_acc(x3_3.x,q.x,a3); a3=qcom_dot8_acc(x3_3.y,q.y,a3); a3=qcom_dot8_acc(x3_3.z,q.z,a3); a3=qcom_dot8_acc(x3_3.w,q.w,a3);
    }
    f11_0=mad(dm.x*xd0.x,(float)a0,mad(dm.y,xd0.y,f11_0));
    f11_1=mad(dm.x*xd1.x,(float)a1,mad(dm.y,xd1.y,f11_1));
    f11_2=mad(dm.x*xd2.x,(float)a2,mad(dm.y,xd2.y,f11_2));
    f11_3=mad(dm.x*xd3.x,(float)a3,mad(dm.y,xd3.y,f11_3));
  }
  mem_fence(CLK_GLOBAL_MEM_FENCE);
  { uint4 v0=W[(b*M+12*MR+t)*2]; uint4 v1=W[(b*M+12*MR+t)*2+1]; float2 dm=convert_float2(DM[b*M+12*MR+t]);
    int a0=0,a1=0,a2=0,a3=0;
    { uint4 q=v0&(uint4)0x0F0F0F0Fu;
      a0=qcom_dot8_acc(x0_0.x,q.x,a0); a0=qcom_dot8_acc(x0_0.y,q.y,a0); a0=qcom_dot8_acc(x0_0.z,q.z,a0); a0=qcom_dot8_acc(x0_0.w,q.w,a0);
      a1=qcom_dot8_acc(x1_0.x,q.x,a1); a1=qcom_dot8_acc(x1_0.y,q.y,a1); a1=qcom_dot8_acc(x1_0.z,q.z,a1); a1=qcom_dot8_acc(x1_0.w,q.w,a1);
      a2=qcom_dot8_acc(x2_0.x,q.x,a2); a2=qcom_dot8_acc(x2_0.y,q.y,a2); a2=qcom_dot8_acc(x2_0.z,q.z,a2); a2=qcom_dot8_acc(x2_0.w,q.w,a2);
      a3=qcom_dot8_acc(x3_0.x,q.x,a3); a3=qcom_dot8_acc(x3_0.y,q.y,a3); a3=qcom_dot8_acc(x3_0.z,q.z,a3); a3=qcom_dot8_acc(x3_0.w,q.w,a3);
    }
    { uint4 q=(v0>>4)&(uint4)0x0F0F0F0Fu;
      a0=qcom_dot8_acc(x0_1.x,q.x,a0); a0=qcom_dot8_acc(x0_1.y,q.y,a0); a0=qcom_dot8_acc(x0_1.z,q.z,a0); a0=qcom_dot8_acc(x0_1.w,q.w,a0);
      a1=qcom_dot8_acc(x1_1.x,q.x,a1); a1=qcom_dot8_acc(x1_1.y,q.y,a1); a1=qcom_dot8_acc(x1_1.z,q.z,a1); a1=qcom_dot8_acc(x1_1.w,q.w,a1);
      a2=qcom_dot8_acc(x2_1.x,q.x,a2); a2=qcom_dot8_acc(x2_1.y,q.y,a2); a2=qcom_dot8_acc(x2_1.z,q.z,a2); a2=qcom_dot8_acc(x2_1.w,q.w,a2);
      a3=qcom_dot8_acc(x3_1.x,q.x,a3); a3=qcom_dot8_acc(x3_1.y,q.y,a3); a3=qcom_dot8_acc(x3_1.z,q.z,a3); a3=qcom_dot8_acc(x3_1.w,q.w,a3);
    }
    { uint4 q=v1&(uint4)0x0F0F0F0Fu;
      a0=qcom_dot8_acc(x0_2.x,q.x,a0); a0=qcom_dot8_acc(x0_2.y,q.y,a0); a0=qcom_dot8_acc(x0_2.z,q.z,a0); a0=qcom_dot8_acc(x0_2.w,q.w,a0);
      a1=qcom_dot8_acc(x1_2.x,q.x,a1); a1=qcom_dot8_acc(x1_2.y,q.y,a1); a1=qcom_dot8_acc(x1_2.z,q.z,a1); a1=qcom_dot8_acc(x1_2.w,q.w,a1);
      a2=qcom_dot8_acc(x2_2.x,q.x,a2); a2=qcom_dot8_acc(x2_2.y,q.y,a2); a2=qcom_dot8_acc(x2_2.z,q.z,a2); a2=qcom_dot8_acc(x2_2.w,q.w,a2);
      a3=qcom_dot8_acc(x3_2.x,q.x,a3); a3=qcom_dot8_acc(x3_2.y,q.y,a3); a3=qcom_dot8_acc(x3_2.z,q.z,a3); a3=qcom_dot8_acc(x3_2.w,q.w,a3);
    }
    { uint4 q=(v1>>4)&(uint4)0x0F0F0F0Fu;
      a0=qcom_dot8_acc(x0_3.x,q.x,a0); a0=qcom_dot8_acc(x0_3.y,q.y,a0); a0=qcom_dot8_acc(x0_3.z,q.z,a0); a0=qcom_dot8_acc(x0_3.w,q.w,a0);
      a1=qcom_dot8_acc(x1_3.x,q.x,a1); a1=qcom_dot8_acc(x1_3.y,q.y,a1); a1=qcom_dot8_acc(x1_3.z,q.z,a1); a1=qcom_dot8_acc(x1_3.w,q.w,a1);
      a2=qcom_dot8_acc(x2_3.x,q.x,a2); a2=qcom_dot8_acc(x2_3.y,q.y,a2); a2=qcom_dot8_acc(x2_3.z,q.z,a2); a2=qcom_dot8_acc(x2_3.w,q.w,a2);
      a3=qcom_dot8_acc(x3_3.x,q.x,a3); a3=qcom_dot8_acc(x3_3.y,q.y,a3); a3=qcom_dot8_acc(x3_3.z,q.z,a3); a3=qcom_dot8_acc(x3_3.w,q.w,a3);
    }
    f12_0=mad(dm.x*xd0.x,(float)a0,mad(dm.y,xd0.y,f12_0));
    f12_1=mad(dm.x*xd1.x,(float)a1,mad(dm.y,xd1.y,f12_1));
    f12_2=mad(dm.x*xd2.x,(float)a2,mad(dm.y,xd2.y,f12_2));
    f12_3=mad(dm.x*xd3.x,(float)a3,mad(dm.y,xd3.y,f12_3));
  }
  mem_fence(CLK_GLOBAL_MEM_FENCE);
  { uint4 v0=W[(b*M+13*MR+t)*2]; uint4 v1=W[(b*M+13*MR+t)*2+1]; float2 dm=convert_float2(DM[b*M+13*MR+t]);
    int a0=0,a1=0,a2=0,a3=0;
    { uint4 q=v0&(uint4)0x0F0F0F0Fu;
      a0=qcom_dot8_acc(x0_0.x,q.x,a0); a0=qcom_dot8_acc(x0_0.y,q.y,a0); a0=qcom_dot8_acc(x0_0.z,q.z,a0); a0=qcom_dot8_acc(x0_0.w,q.w,a0);
      a1=qcom_dot8_acc(x1_0.x,q.x,a1); a1=qcom_dot8_acc(x1_0.y,q.y,a1); a1=qcom_dot8_acc(x1_0.z,q.z,a1); a1=qcom_dot8_acc(x1_0.w,q.w,a1);
      a2=qcom_dot8_acc(x2_0.x,q.x,a2); a2=qcom_dot8_acc(x2_0.y,q.y,a2); a2=qcom_dot8_acc(x2_0.z,q.z,a2); a2=qcom_dot8_acc(x2_0.w,q.w,a2);
      a3=qcom_dot8_acc(x3_0.x,q.x,a3); a3=qcom_dot8_acc(x3_0.y,q.y,a3); a3=qcom_dot8_acc(x3_0.z,q.z,a3); a3=qcom_dot8_acc(x3_0.w,q.w,a3);
    }
    { uint4 q=(v0>>4)&(uint4)0x0F0F0F0Fu;
      a0=qcom_dot8_acc(x0_1.x,q.x,a0); a0=qcom_dot8_acc(x0_1.y,q.y,a0); a0=qcom_dot8_acc(x0_1.z,q.z,a0); a0=qcom_dot8_acc(x0_1.w,q.w,a0);
      a1=qcom_dot8_acc(x1_1.x,q.x,a1); a1=qcom_dot8_acc(x1_1.y,q.y,a1); a1=qcom_dot8_acc(x1_1.z,q.z,a1); a1=qcom_dot8_acc(x1_1.w,q.w,a1);
      a2=qcom_dot8_acc(x2_1.x,q.x,a2); a2=qcom_dot8_acc(x2_1.y,q.y,a2); a2=qcom_dot8_acc(x2_1.z,q.z,a2); a2=qcom_dot8_acc(x2_1.w,q.w,a2);
      a3=qcom_dot8_acc(x3_1.x,q.x,a3); a3=qcom_dot8_acc(x3_1.y,q.y,a3); a3=qcom_dot8_acc(x3_1.z,q.z,a3); a3=qcom_dot8_acc(x3_1.w,q.w,a3);
    }
    { uint4 q=v1&(uint4)0x0F0F0F0Fu;
      a0=qcom_dot8_acc(x0_2.x,q.x,a0); a0=qcom_dot8_acc(x0_2.y,q.y,a0); a0=qcom_dot8_acc(x0_2.z,q.z,a0); a0=qcom_dot8_acc(x0_2.w,q.w,a0);
      a1=qcom_dot8_acc(x1_2.x,q.x,a1); a1=qcom_dot8_acc(x1_2.y,q.y,a1); a1=qcom_dot8_acc(x1_2.z,q.z,a1); a1=qcom_dot8_acc(x1_2.w,q.w,a1);
      a2=qcom_dot8_acc(x2_2.x,q.x,a2); a2=qcom_dot8_acc(x2_2.y,q.y,a2); a2=qcom_dot8_acc(x2_2.z,q.z,a2); a2=qcom_dot8_acc(x2_2.w,q.w,a2);
      a3=qcom_dot8_acc(x3_2.x,q.x,a3); a3=qcom_dot8_acc(x3_2.y,q.y,a3); a3=qcom_dot8_acc(x3_2.z,q.z,a3); a3=qcom_dot8_acc(x3_2.w,q.w,a3);
    }
    { uint4 q=(v1>>4)&(uint4)0x0F0F0F0Fu;
      a0=qcom_dot8_acc(x0_3.x,q.x,a0); a0=qcom_dot8_acc(x0_3.y,q.y,a0); a0=qcom_dot8_acc(x0_3.z,q.z,a0); a0=qcom_dot8_acc(x0_3.w,q.w,a0);
      a1=qcom_dot8_acc(x1_3.x,q.x,a1); a1=qcom_dot8_acc(x1_3.y,q.y,a1); a1=qcom_dot8_acc(x1_3.z,q.z,a1); a1=qcom_dot8_acc(x1_3.w,q.w,a1);
      a2=qcom_dot8_acc(x2_3.x,q.x,a2); a2=qcom_dot8_acc(x2_3.y,q.y,a2); a2=qcom_dot8_acc(x2_3.z,q.z,a2); a2=qcom_dot8_acc(x2_3.w,q.w,a2);
      a3=qcom_dot8_acc(x3_3.x,q.x,a3); a3=qcom_dot8_acc(x3_3.y,q.y,a3); a3=qcom_dot8_acc(x3_3.z,q.z,a3); a3=qcom_dot8_acc(x3_3.w,q.w,a3);
    }
    f13_0=mad(dm.x*xd0.x,(float)a0,mad(dm.y,xd0.y,f13_0));
    f13_1=mad(dm.x*xd1.x,(float)a1,mad(dm.y,xd1.y,f13_1));
    f13_2=mad(dm.x*xd2.x,(float)a2,mad(dm.y,xd2.y,f13_2));
    f13_3=mad(dm.x*xd3.x,(float)a3,mad(dm.y,xd3.y,f13_3));
  }
  mem_fence(CLK_GLOBAL_MEM_FENCE);
  { uint4 v0=W[(b*M+14*MR+t)*2]; uint4 v1=W[(b*M+14*MR+t)*2+1]; float2 dm=convert_float2(DM[b*M+14*MR+t]);
    int a0=0,a1=0,a2=0,a3=0;
    { uint4 q=v0&(uint4)0x0F0F0F0Fu;
      a0=qcom_dot8_acc(x0_0.x,q.x,a0); a0=qcom_dot8_acc(x0_0.y,q.y,a0); a0=qcom_dot8_acc(x0_0.z,q.z,a0); a0=qcom_dot8_acc(x0_0.w,q.w,a0);
      a1=qcom_dot8_acc(x1_0.x,q.x,a1); a1=qcom_dot8_acc(x1_0.y,q.y,a1); a1=qcom_dot8_acc(x1_0.z,q.z,a1); a1=qcom_dot8_acc(x1_0.w,q.w,a1);
      a2=qcom_dot8_acc(x2_0.x,q.x,a2); a2=qcom_dot8_acc(x2_0.y,q.y,a2); a2=qcom_dot8_acc(x2_0.z,q.z,a2); a2=qcom_dot8_acc(x2_0.w,q.w,a2);
      a3=qcom_dot8_acc(x3_0.x,q.x,a3); a3=qcom_dot8_acc(x3_0.y,q.y,a3); a3=qcom_dot8_acc(x3_0.z,q.z,a3); a3=qcom_dot8_acc(x3_0.w,q.w,a3);
    }
    { uint4 q=(v0>>4)&(uint4)0x0F0F0F0Fu;
      a0=qcom_dot8_acc(x0_1.x,q.x,a0); a0=qcom_dot8_acc(x0_1.y,q.y,a0); a0=qcom_dot8_acc(x0_1.z,q.z,a0); a0=qcom_dot8_acc(x0_1.w,q.w,a0);
      a1=qcom_dot8_acc(x1_1.x,q.x,a1); a1=qcom_dot8_acc(x1_1.y,q.y,a1); a1=qcom_dot8_acc(x1_1.z,q.z,a1); a1=qcom_dot8_acc(x1_1.w,q.w,a1);
      a2=qcom_dot8_acc(x2_1.x,q.x,a2); a2=qcom_dot8_acc(x2_1.y,q.y,a2); a2=qcom_dot8_acc(x2_1.z,q.z,a2); a2=qcom_dot8_acc(x2_1.w,q.w,a2);
      a3=qcom_dot8_acc(x3_1.x,q.x,a3); a3=qcom_dot8_acc(x3_1.y,q.y,a3); a3=qcom_dot8_acc(x3_1.z,q.z,a3); a3=qcom_dot8_acc(x3_1.w,q.w,a3);
    }
    { uint4 q=v1&(uint4)0x0F0F0F0Fu;
      a0=qcom_dot8_acc(x0_2.x,q.x,a0); a0=qcom_dot8_acc(x0_2.y,q.y,a0); a0=qcom_dot8_acc(x0_2.z,q.z,a0); a0=qcom_dot8_acc(x0_2.w,q.w,a0);
      a1=qcom_dot8_acc(x1_2.x,q.x,a1); a1=qcom_dot8_acc(x1_2.y,q.y,a1); a1=qcom_dot8_acc(x1_2.z,q.z,a1); a1=qcom_dot8_acc(x1_2.w,q.w,a1);
      a2=qcom_dot8_acc(x2_2.x,q.x,a2); a2=qcom_dot8_acc(x2_2.y,q.y,a2); a2=qcom_dot8_acc(x2_2.z,q.z,a2); a2=qcom_dot8_acc(x2_2.w,q.w,a2);
      a3=qcom_dot8_acc(x3_2.x,q.x,a3); a3=qcom_dot8_acc(x3_2.y,q.y,a3); a3=qcom_dot8_acc(x3_2.z,q.z,a3); a3=qcom_dot8_acc(x3_2.w,q.w,a3);
    }
    { uint4 q=(v1>>4)&(uint4)0x0F0F0F0Fu;
      a0=qcom_dot8_acc(x0_3.x,q.x,a0); a0=qcom_dot8_acc(x0_3.y,q.y,a0); a0=qcom_dot8_acc(x0_3.z,q.z,a0); a0=qcom_dot8_acc(x0_3.w,q.w,a0);
      a1=qcom_dot8_acc(x1_3.x,q.x,a1); a1=qcom_dot8_acc(x1_3.y,q.y,a1); a1=qcom_dot8_acc(x1_3.z,q.z,a1); a1=qcom_dot8_acc(x1_3.w,q.w,a1);
      a2=qcom_dot8_acc(x2_3.x,q.x,a2); a2=qcom_dot8_acc(x2_3.y,q.y,a2); a2=qcom_dot8_acc(x2_3.z,q.z,a2); a2=qcom_dot8_acc(x2_3.w,q.w,a2);
      a3=qcom_dot8_acc(x3_3.x,q.x,a3); a3=qcom_dot8_acc(x3_3.y,q.y,a3); a3=qcom_dot8_acc(x3_3.z,q.z,a3); a3=qcom_dot8_acc(x3_3.w,q.w,a3);
    }
    f14_0=mad(dm.x*xd0.x,(float)a0,mad(dm.y,xd0.y,f14_0));
    f14_1=mad(dm.x*xd1.x,(float)a1,mad(dm.y,xd1.y,f14_1));
    f14_2=mad(dm.x*xd2.x,(float)a2,mad(dm.y,xd2.y,f14_2));
    f14_3=mad(dm.x*xd3.x,(float)a3,mad(dm.y,xd3.y,f14_3));
  }
  mem_fence(CLK_GLOBAL_MEM_FENCE);
  { uint4 v0=W[(b*M+15*MR+t)*2]; uint4 v1=W[(b*M+15*MR+t)*2+1]; float2 dm=convert_float2(DM[b*M+15*MR+t]);
    int a0=0,a1=0,a2=0,a3=0;
    { uint4 q=v0&(uint4)0x0F0F0F0Fu;
      a0=qcom_dot8_acc(x0_0.x,q.x,a0); a0=qcom_dot8_acc(x0_0.y,q.y,a0); a0=qcom_dot8_acc(x0_0.z,q.z,a0); a0=qcom_dot8_acc(x0_0.w,q.w,a0);
      a1=qcom_dot8_acc(x1_0.x,q.x,a1); a1=qcom_dot8_acc(x1_0.y,q.y,a1); a1=qcom_dot8_acc(x1_0.z,q.z,a1); a1=qcom_dot8_acc(x1_0.w,q.w,a1);
      a2=qcom_dot8_acc(x2_0.x,q.x,a2); a2=qcom_dot8_acc(x2_0.y,q.y,a2); a2=qcom_dot8_acc(x2_0.z,q.z,a2); a2=qcom_dot8_acc(x2_0.w,q.w,a2);
      a3=qcom_dot8_acc(x3_0.x,q.x,a3); a3=qcom_dot8_acc(x3_0.y,q.y,a3); a3=qcom_dot8_acc(x3_0.z,q.z,a3); a3=qcom_dot8_acc(x3_0.w,q.w,a3);
    }
    { uint4 q=(v0>>4)&(uint4)0x0F0F0F0Fu;
      a0=qcom_dot8_acc(x0_1.x,q.x,a0); a0=qcom_dot8_acc(x0_1.y,q.y,a0); a0=qcom_dot8_acc(x0_1.z,q.z,a0); a0=qcom_dot8_acc(x0_1.w,q.w,a0);
      a1=qcom_dot8_acc(x1_1.x,q.x,a1); a1=qcom_dot8_acc(x1_1.y,q.y,a1); a1=qcom_dot8_acc(x1_1.z,q.z,a1); a1=qcom_dot8_acc(x1_1.w,q.w,a1);
      a2=qcom_dot8_acc(x2_1.x,q.x,a2); a2=qcom_dot8_acc(x2_1.y,q.y,a2); a2=qcom_dot8_acc(x2_1.z,q.z,a2); a2=qcom_dot8_acc(x2_1.w,q.w,a2);
      a3=qcom_dot8_acc(x3_1.x,q.x,a3); a3=qcom_dot8_acc(x3_1.y,q.y,a3); a3=qcom_dot8_acc(x3_1.z,q.z,a3); a3=qcom_dot8_acc(x3_1.w,q.w,a3);
    }
    { uint4 q=v1&(uint4)0x0F0F0F0Fu;
      a0=qcom_dot8_acc(x0_2.x,q.x,a0); a0=qcom_dot8_acc(x0_2.y,q.y,a0); a0=qcom_dot8_acc(x0_2.z,q.z,a0); a0=qcom_dot8_acc(x0_2.w,q.w,a0);
      a1=qcom_dot8_acc(x1_2.x,q.x,a1); a1=qcom_dot8_acc(x1_2.y,q.y,a1); a1=qcom_dot8_acc(x1_2.z,q.z,a1); a1=qcom_dot8_acc(x1_2.w,q.w,a1);
      a2=qcom_dot8_acc(x2_2.x,q.x,a2); a2=qcom_dot8_acc(x2_2.y,q.y,a2); a2=qcom_dot8_acc(x2_2.z,q.z,a2); a2=qcom_dot8_acc(x2_2.w,q.w,a2);
      a3=qcom_dot8_acc(x3_2.x,q.x,a3); a3=qcom_dot8_acc(x3_2.y,q.y,a3); a3=qcom_dot8_acc(x3_2.z,q.z,a3); a3=qcom_dot8_acc(x3_2.w,q.w,a3);
    }
    { uint4 q=(v1>>4)&(uint4)0x0F0F0F0Fu;
      a0=qcom_dot8_acc(x0_3.x,q.x,a0); a0=qcom_dot8_acc(x0_3.y,q.y,a0); a0=qcom_dot8_acc(x0_3.z,q.z,a0); a0=qcom_dot8_acc(x0_3.w,q.w,a0);
      a1=qcom_dot8_acc(x1_3.x,q.x,a1); a1=qcom_dot8_acc(x1_3.y,q.y,a1); a1=qcom_dot8_acc(x1_3.z,q.z,a1); a1=qcom_dot8_acc(x1_3.w,q.w,a1);
      a2=qcom_dot8_acc(x2_3.x,q.x,a2); a2=qcom_dot8_acc(x2_3.y,q.y,a2); a2=qcom_dot8_acc(x2_3.z,q.z,a2); a2=qcom_dot8_acc(x2_3.w,q.w,a2);
      a3=qcom_dot8_acc(x3_3.x,q.x,a3); a3=qcom_dot8_acc(x3_3.y,q.y,a3); a3=qcom_dot8_acc(x3_3.z,q.z,a3); a3=qcom_dot8_acc(x3_3.w,q.w,a3);
    }
    f15_0=mad(dm.x*xd0.x,(float)a0,mad(dm.y,xd0.y,f15_0));
    f15_1=mad(dm.x*xd1.x,(float)a1,mad(dm.y,xd1.y,f15_1));
    f15_2=mad(dm.x*xd2.x,(float)a2,mad(dm.y,xd2.y,f15_2));
    f15_3=mad(dm.x*xd3.x,(float)a3,mad(dm.y,xd3.y,f15_3));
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
 Y[0*M+2*MR+t]=f2_0;
 Y[1*M+2*MR+t]=f2_1;
 Y[2*M+2*MR+t]=f2_2;
 Y[3*M+2*MR+t]=f2_3;
 Y[0*M+3*MR+t]=f3_0;
 Y[1*M+3*MR+t]=f3_1;
 Y[2*M+3*MR+t]=f3_2;
 Y[3*M+3*MR+t]=f3_3;
 Y[0*M+4*MR+t]=f4_0;
 Y[1*M+4*MR+t]=f4_1;
 Y[2*M+4*MR+t]=f4_2;
 Y[3*M+4*MR+t]=f4_3;
 Y[0*M+5*MR+t]=f5_0;
 Y[1*M+5*MR+t]=f5_1;
 Y[2*M+5*MR+t]=f5_2;
 Y[3*M+5*MR+t]=f5_3;
 Y[0*M+6*MR+t]=f6_0;
 Y[1*M+6*MR+t]=f6_1;
 Y[2*M+6*MR+t]=f6_2;
 Y[3*M+6*MR+t]=f6_3;
 Y[0*M+7*MR+t]=f7_0;
 Y[1*M+7*MR+t]=f7_1;
 Y[2*M+7*MR+t]=f7_2;
 Y[3*M+7*MR+t]=f7_3;
 Y[0*M+8*MR+t]=f8_0;
 Y[1*M+8*MR+t]=f8_1;
 Y[2*M+8*MR+t]=f8_2;
 Y[3*M+8*MR+t]=f8_3;
 Y[0*M+9*MR+t]=f9_0;
 Y[1*M+9*MR+t]=f9_1;
 Y[2*M+9*MR+t]=f9_2;
 Y[3*M+9*MR+t]=f9_3;
 Y[0*M+10*MR+t]=f10_0;
 Y[1*M+10*MR+t]=f10_1;
 Y[2*M+10*MR+t]=f10_2;
 Y[3*M+10*MR+t]=f10_3;
 Y[0*M+11*MR+t]=f11_0;
 Y[1*M+11*MR+t]=f11_1;
 Y[2*M+11*MR+t]=f11_2;
 Y[3*M+11*MR+t]=f11_3;
 Y[0*M+12*MR+t]=f12_0;
 Y[1*M+12*MR+t]=f12_1;
 Y[2*M+12*MR+t]=f12_2;
 Y[3*M+12*MR+t]=f12_3;
 Y[0*M+13*MR+t]=f13_0;
 Y[1*M+13*MR+t]=f13_1;
 Y[2*M+13*MR+t]=f13_2;
 Y[3*M+13*MR+t]=f13_3;
 Y[0*M+14*MR+t]=f14_0;
 Y[1*M+14*MR+t]=f14_1;
 Y[2*M+14*MR+t]=f14_2;
 Y[3*M+14*MR+t]=f14_3;
 Y[0*M+15*MR+t]=f15_0;
 Y[1*M+15*MR+t]=f15_1;
 Y[2*M+15*MR+t]=f15_2;
 Y[3*M+15*MR+t]=f15_3;
}
__kernel void empty(__global float* y){}
__kernel void stream(__global const uint4* restrict W, __global uint* restrict Y, int C){ const int t=get_global_id(0),T=get_global_size(0); uint4 s=(uint4)0; for(int c=0;c<C;c++) s^=W[c*T+t]; Y[t]=s.x^s.y^s.z^s.w; }
