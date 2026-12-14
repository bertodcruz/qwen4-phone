#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_qcom_dot_product8 : enable
#define MR (M/4)
#define NGR (N/4)
__kernel __attribute__((reqd_work_group_size(WGS,1,1))) void gemm(__global const uint4* restrict W, __global const uint4* restrict X, __global const half2* restrict DM, __global float* restrict Y, __global const float2* restrict XD){
 const int ng=get_global_id(0)%NGR, t=get_global_id(0)/NGR; X+=ng*4*(K/64)*4; XD+=ng*4*(K/64); Y+=ng*4*M;
 float f0_0=0.f,f0_1=0.f,f0_2=0.f,f0_3=0.f;
 float f1_0=0.f,f1_1=0.f,f1_2=0.f,f1_3=0.f;
 float f2_0=0.f,f2_1=0.f,f2_2=0.f,f2_3=0.f;
 float f3_0=0.f,f3_1=0.f,f3_2=0.f,f3_3=0.f;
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
}
__kernel void empty(__global float* y){}
__kernel void stream(__global const uint4* restrict W, __global uint* restrict Y, int C){ const int t=get_global_id(0),T=get_global_size(0); uint4 s=(uint4)0; for(int c=0;c<C;c++) s^=W[c*T+t]; Y[t]=s.x^s.y^s.z^s.w; }
