#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_qcom_dot_product8 : enable
#define MR (M/16)
#define NGR (N/2)
__kernel __attribute__((reqd_work_group_size(WGS,1,1))) void gemm(__global const uint4* restrict W, __global const uint4* restrict X, __global const half2* restrict DM, __global float* restrict Y, __global const float2* restrict XD){
 const int ng=get_global_id(0)%NGR, t=get_global_id(0)/NGR; X+=ng*2*(K/64)*4; XD+=ng*2*(K/64); Y+=ng*2*M;
 float f0_0=0.f,f0_1=0.f;
 float f1_0=0.f,f1_1=0.f;
 float f2_0=0.f,f2_1=0.f;
 float f3_0=0.f,f3_1=0.f;
 float f4_0=0.f,f4_1=0.f;
 float f5_0=0.f,f5_1=0.f;
 float f6_0=0.f,f6_1=0.f;
 float f7_0=0.f,f7_1=0.f;
 float f8_0=0.f,f8_1=0.f;
 float f9_0=0.f,f9_1=0.f;
 float f10_0=0.f,f10_1=0.f;
 float f11_0=0.f,f11_1=0.f;
 float f12_0=0.f,f12_1=0.f;
 float f13_0=0.f,f13_1=0.f;
 float f14_0=0.f,f14_1=0.f;
 float f15_0=0.f,f15_1=0.f;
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
  { uint4 v0=W[(b*M+0*MR+t)*2]; uint4 v1=W[(b*M+0*MR+t)*2+1]; float2 dm=convert_float2(DM[b*M+0*MR+t]);
    int a0=0,a1=0;
    { uint4 q=v0&(uint4)0x0F0F0F0Fu;
      a0=qcom_dot8_acc(x0_0.x,q.x,a0); a0=qcom_dot8_acc(x0_0.y,q.y,a0); a0=qcom_dot8_acc(x0_0.z,q.z,a0); a0=qcom_dot8_acc(x0_0.w,q.w,a0);
      a1=qcom_dot8_acc(x1_0.x,q.x,a1); a1=qcom_dot8_acc(x1_0.y,q.y,a1); a1=qcom_dot8_acc(x1_0.z,q.z,a1); a1=qcom_dot8_acc(x1_0.w,q.w,a1);
    }
    { uint4 q=(v0>>4)&(uint4)0x0F0F0F0Fu;
      a0=qcom_dot8_acc(x0_1.x,q.x,a0); a0=qcom_dot8_acc(x0_1.y,q.y,a0); a0=qcom_dot8_acc(x0_1.z,q.z,a0); a0=qcom_dot8_acc(x0_1.w,q.w,a0);
      a1=qcom_dot8_acc(x1_1.x,q.x,a1); a1=qcom_dot8_acc(x1_1.y,q.y,a1); a1=qcom_dot8_acc(x1_1.z,q.z,a1); a1=qcom_dot8_acc(x1_1.w,q.w,a1);
    }
    { uint4 q=v1&(uint4)0x0F0F0F0Fu;
      a0=qcom_dot8_acc(x0_2.x,q.x,a0); a0=qcom_dot8_acc(x0_2.y,q.y,a0); a0=qcom_dot8_acc(x0_2.z,q.z,a0); a0=qcom_dot8_acc(x0_2.w,q.w,a0);
      a1=qcom_dot8_acc(x1_2.x,q.x,a1); a1=qcom_dot8_acc(x1_2.y,q.y,a1); a1=qcom_dot8_acc(x1_2.z,q.z,a1); a1=qcom_dot8_acc(x1_2.w,q.w,a1);
    }
    { uint4 q=(v1>>4)&(uint4)0x0F0F0F0Fu;
      a0=qcom_dot8_acc(x0_3.x,q.x,a0); a0=qcom_dot8_acc(x0_3.y,q.y,a0); a0=qcom_dot8_acc(x0_3.z,q.z,a0); a0=qcom_dot8_acc(x0_3.w,q.w,a0);
      a1=qcom_dot8_acc(x1_3.x,q.x,a1); a1=qcom_dot8_acc(x1_3.y,q.y,a1); a1=qcom_dot8_acc(x1_3.z,q.z,a1); a1=qcom_dot8_acc(x1_3.w,q.w,a1);
    }
    f0_0=mad(dm.x*xd0.x,(float)a0,mad(dm.y,xd0.y,f0_0));
    f0_1=mad(dm.x*xd1.x,(float)a1,mad(dm.y,xd1.y,f0_1));
  }
  mem_fence(CLK_GLOBAL_MEM_FENCE);
  { uint4 v0=W[(b*M+1*MR+t)*2]; uint4 v1=W[(b*M+1*MR+t)*2+1]; float2 dm=convert_float2(DM[b*M+1*MR+t]);
    int a0=0,a1=0;
    { uint4 q=v0&(uint4)0x0F0F0F0Fu;
      a0=qcom_dot8_acc(x0_0.x,q.x,a0); a0=qcom_dot8_acc(x0_0.y,q.y,a0); a0=qcom_dot8_acc(x0_0.z,q.z,a0); a0=qcom_dot8_acc(x0_0.w,q.w,a0);
      a1=qcom_dot8_acc(x1_0.x,q.x,a1); a1=qcom_dot8_acc(x1_0.y,q.y,a1); a1=qcom_dot8_acc(x1_0.z,q.z,a1); a1=qcom_dot8_acc(x1_0.w,q.w,a1);
    }
    { uint4 q=(v0>>4)&(uint4)0x0F0F0F0Fu;
      a0=qcom_dot8_acc(x0_1.x,q.x,a0); a0=qcom_dot8_acc(x0_1.y,q.y,a0); a0=qcom_dot8_acc(x0_1.z,q.z,a0); a0=qcom_dot8_acc(x0_1.w,q.w,a0);
      a1=qcom_dot8_acc(x1_1.x,q.x,a1); a1=qcom_dot8_acc(x1_1.y,q.y,a1); a1=qcom_dot8_acc(x1_1.z,q.z,a1); a1=qcom_dot8_acc(x1_1.w,q.w,a1);
    }
    { uint4 q=v1&(uint4)0x0F0F0F0Fu;
      a0=qcom_dot8_acc(x0_2.x,q.x,a0); a0=qcom_dot8_acc(x0_2.y,q.y,a0); a0=qcom_dot8_acc(x0_2.z,q.z,a0); a0=qcom_dot8_acc(x0_2.w,q.w,a0);
      a1=qcom_dot8_acc(x1_2.x,q.x,a1); a1=qcom_dot8_acc(x1_2.y,q.y,a1); a1=qcom_dot8_acc(x1_2.z,q.z,a1); a1=qcom_dot8_acc(x1_2.w,q.w,a1);
    }
    { uint4 q=(v1>>4)&(uint4)0x0F0F0F0Fu;
      a0=qcom_dot8_acc(x0_3.x,q.x,a0); a0=qcom_dot8_acc(x0_3.y,q.y,a0); a0=qcom_dot8_acc(x0_3.z,q.z,a0); a0=qcom_dot8_acc(x0_3.w,q.w,a0);
      a1=qcom_dot8_acc(x1_3.x,q.x,a1); a1=qcom_dot8_acc(x1_3.y,q.y,a1); a1=qcom_dot8_acc(x1_3.z,q.z,a1); a1=qcom_dot8_acc(x1_3.w,q.w,a1);
    }
    f1_0=mad(dm.x*xd0.x,(float)a0,mad(dm.y,xd0.y,f1_0));
    f1_1=mad(dm.x*xd1.x,(float)a1,mad(dm.y,xd1.y,f1_1));
  }
  mem_fence(CLK_GLOBAL_MEM_FENCE);
  { uint4 v0=W[(b*M+2*MR+t)*2]; uint4 v1=W[(b*M+2*MR+t)*2+1]; float2 dm=convert_float2(DM[b*M+2*MR+t]);
    int a0=0,a1=0;
    { uint4 q=v0&(uint4)0x0F0F0F0Fu;
      a0=qcom_dot8_acc(x0_0.x,q.x,a0); a0=qcom_dot8_acc(x0_0.y,q.y,a0); a0=qcom_dot8_acc(x0_0.z,q.z,a0); a0=qcom_dot8_acc(x0_0.w,q.w,a0);
      a1=qcom_dot8_acc(x1_0.x,q.x,a1); a1=qcom_dot8_acc(x1_0.y,q.y,a1); a1=qcom_dot8_acc(x1_0.z,q.z,a1); a1=qcom_dot8_acc(x1_0.w,q.w,a1);
    }
    { uint4 q=(v0>>4)&(uint4)0x0F0F0F0Fu;
      a0=qcom_dot8_acc(x0_1.x,q.x,a0); a0=qcom_dot8_acc(x0_1.y,q.y,a0); a0=qcom_dot8_acc(x0_1.z,q.z,a0); a0=qcom_dot8_acc(x0_1.w,q.w,a0);
      a1=qcom_dot8_acc(x1_1.x,q.x,a1); a1=qcom_dot8_acc(x1_1.y,q.y,a1); a1=qcom_dot8_acc(x1_1.z,q.z,a1); a1=qcom_dot8_acc(x1_1.w,q.w,a1);
    }
    { uint4 q=v1&(uint4)0x0F0F0F0Fu;
      a0=qcom_dot8_acc(x0_2.x,q.x,a0); a0=qcom_dot8_acc(x0_2.y,q.y,a0); a0=qcom_dot8_acc(x0_2.z,q.z,a0); a0=qcom_dot8_acc(x0_2.w,q.w,a0);
      a1=qcom_dot8_acc(x1_2.x,q.x,a1); a1=qcom_dot8_acc(x1_2.y,q.y,a1); a1=qcom_dot8_acc(x1_2.z,q.z,a1); a1=qcom_dot8_acc(x1_2.w,q.w,a1);
    }
    { uint4 q=(v1>>4)&(uint4)0x0F0F0F0Fu;
      a0=qcom_dot8_acc(x0_3.x,q.x,a0); a0=qcom_dot8_acc(x0_3.y,q.y,a0); a0=qcom_dot8_acc(x0_3.z,q.z,a0); a0=qcom_dot8_acc(x0_3.w,q.w,a0);
      a1=qcom_dot8_acc(x1_3.x,q.x,a1); a1=qcom_dot8_acc(x1_3.y,q.y,a1); a1=qcom_dot8_acc(x1_3.z,q.z,a1); a1=qcom_dot8_acc(x1_3.w,q.w,a1);
    }
    f2_0=mad(dm.x*xd0.x,(float)a0,mad(dm.y,xd0.y,f2_0));
    f2_1=mad(dm.x*xd1.x,(float)a1,mad(dm.y,xd1.y,f2_1));
  }
  mem_fence(CLK_GLOBAL_MEM_FENCE);
  { uint4 v0=W[(b*M+3*MR+t)*2]; uint4 v1=W[(b*M+3*MR+t)*2+1]; float2 dm=convert_float2(DM[b*M+3*MR+t]);
    int a0=0,a1=0;
    { uint4 q=v0&(uint4)0x0F0F0F0Fu;
      a0=qcom_dot8_acc(x0_0.x,q.x,a0); a0=qcom_dot8_acc(x0_0.y,q.y,a0); a0=qcom_dot8_acc(x0_0.z,q.z,a0); a0=qcom_dot8_acc(x0_0.w,q.w,a0);
      a1=qcom_dot8_acc(x1_0.x,q.x,a1); a1=qcom_dot8_acc(x1_0.y,q.y,a1); a1=qcom_dot8_acc(x1_0.z,q.z,a1); a1=qcom_dot8_acc(x1_0.w,q.w,a1);
    }
    { uint4 q=(v0>>4)&(uint4)0x0F0F0F0Fu;
      a0=qcom_dot8_acc(x0_1.x,q.x,a0); a0=qcom_dot8_acc(x0_1.y,q.y,a0); a0=qcom_dot8_acc(x0_1.z,q.z,a0); a0=qcom_dot8_acc(x0_1.w,q.w,a0);
      a1=qcom_dot8_acc(x1_1.x,q.x,a1); a1=qcom_dot8_acc(x1_1.y,q.y,a1); a1=qcom_dot8_acc(x1_1.z,q.z,a1); a1=qcom_dot8_acc(x1_1.w,q.w,a1);
    }
    { uint4 q=v1&(uint4)0x0F0F0F0Fu;
      a0=qcom_dot8_acc(x0_2.x,q.x,a0); a0=qcom_dot8_acc(x0_2.y,q.y,a0); a0=qcom_dot8_acc(x0_2.z,q.z,a0); a0=qcom_dot8_acc(x0_2.w,q.w,a0);
      a1=qcom_dot8_acc(x1_2.x,q.x,a1); a1=qcom_dot8_acc(x1_2.y,q.y,a1); a1=qcom_dot8_acc(x1_2.z,q.z,a1); a1=qcom_dot8_acc(x1_2.w,q.w,a1);
    }
    { uint4 q=(v1>>4)&(uint4)0x0F0F0F0Fu;
      a0=qcom_dot8_acc(x0_3.x,q.x,a0); a0=qcom_dot8_acc(x0_3.y,q.y,a0); a0=qcom_dot8_acc(x0_3.z,q.z,a0); a0=qcom_dot8_acc(x0_3.w,q.w,a0);
      a1=qcom_dot8_acc(x1_3.x,q.x,a1); a1=qcom_dot8_acc(x1_3.y,q.y,a1); a1=qcom_dot8_acc(x1_3.z,q.z,a1); a1=qcom_dot8_acc(x1_3.w,q.w,a1);
    }
    f3_0=mad(dm.x*xd0.x,(float)a0,mad(dm.y,xd0.y,f3_0));
    f3_1=mad(dm.x*xd1.x,(float)a1,mad(dm.y,xd1.y,f3_1));
  }
  mem_fence(CLK_GLOBAL_MEM_FENCE);
  { uint4 v0=W[(b*M+4*MR+t)*2]; uint4 v1=W[(b*M+4*MR+t)*2+1]; float2 dm=convert_float2(DM[b*M+4*MR+t]);
    int a0=0,a1=0;
    { uint4 q=v0&(uint4)0x0F0F0F0Fu;
      a0=qcom_dot8_acc(x0_0.x,q.x,a0); a0=qcom_dot8_acc(x0_0.y,q.y,a0); a0=qcom_dot8_acc(x0_0.z,q.z,a0); a0=qcom_dot8_acc(x0_0.w,q.w,a0);
      a1=qcom_dot8_acc(x1_0.x,q.x,a1); a1=qcom_dot8_acc(x1_0.y,q.y,a1); a1=qcom_dot8_acc(x1_0.z,q.z,a1); a1=qcom_dot8_acc(x1_0.w,q.w,a1);
    }
    { uint4 q=(v0>>4)&(uint4)0x0F0F0F0Fu;
      a0=qcom_dot8_acc(x0_1.x,q.x,a0); a0=qcom_dot8_acc(x0_1.y,q.y,a0); a0=qcom_dot8_acc(x0_1.z,q.z,a0); a0=qcom_dot8_acc(x0_1.w,q.w,a0);
      a1=qcom_dot8_acc(x1_1.x,q.x,a1); a1=qcom_dot8_acc(x1_1.y,q.y,a1); a1=qcom_dot8_acc(x1_1.z,q.z,a1); a1=qcom_dot8_acc(x1_1.w,q.w,a1);
    }
    { uint4 q=v1&(uint4)0x0F0F0F0Fu;
      a0=qcom_dot8_acc(x0_2.x,q.x,a0); a0=qcom_dot8_acc(x0_2.y,q.y,a0); a0=qcom_dot8_acc(x0_2.z,q.z,a0); a0=qcom_dot8_acc(x0_2.w,q.w,a0);
      a1=qcom_dot8_acc(x1_2.x,q.x,a1); a1=qcom_dot8_acc(x1_2.y,q.y,a1); a1=qcom_dot8_acc(x1_2.z,q.z,a1); a1=qcom_dot8_acc(x1_2.w,q.w,a1);
    }
    { uint4 q=(v1>>4)&(uint4)0x0F0F0F0Fu;
      a0=qcom_dot8_acc(x0_3.x,q.x,a0); a0=qcom_dot8_acc(x0_3.y,q.y,a0); a0=qcom_dot8_acc(x0_3.z,q.z,a0); a0=qcom_dot8_acc(x0_3.w,q.w,a0);
      a1=qcom_dot8_acc(x1_3.x,q.x,a1); a1=qcom_dot8_acc(x1_3.y,q.y,a1); a1=qcom_dot8_acc(x1_3.z,q.z,a1); a1=qcom_dot8_acc(x1_3.w,q.w,a1);
    }
    f4_0=mad(dm.x*xd0.x,(float)a0,mad(dm.y,xd0.y,f4_0));
    f4_1=mad(dm.x*xd1.x,(float)a1,mad(dm.y,xd1.y,f4_1));
  }
  mem_fence(CLK_GLOBAL_MEM_FENCE);
  { uint4 v0=W[(b*M+5*MR+t)*2]; uint4 v1=W[(b*M+5*MR+t)*2+1]; float2 dm=convert_float2(DM[b*M+5*MR+t]);
    int a0=0,a1=0;
    { uint4 q=v0&(uint4)0x0F0F0F0Fu;
      a0=qcom_dot8_acc(x0_0.x,q.x,a0); a0=qcom_dot8_acc(x0_0.y,q.y,a0); a0=qcom_dot8_acc(x0_0.z,q.z,a0); a0=qcom_dot8_acc(x0_0.w,q.w,a0);
      a1=qcom_dot8_acc(x1_0.x,q.x,a1); a1=qcom_dot8_acc(x1_0.y,q.y,a1); a1=qcom_dot8_acc(x1_0.z,q.z,a1); a1=qcom_dot8_acc(x1_0.w,q.w,a1);
    }
    { uint4 q=(v0>>4)&(uint4)0x0F0F0F0Fu;
      a0=qcom_dot8_acc(x0_1.x,q.x,a0); a0=qcom_dot8_acc(x0_1.y,q.y,a0); a0=qcom_dot8_acc(x0_1.z,q.z,a0); a0=qcom_dot8_acc(x0_1.w,q.w,a0);
      a1=qcom_dot8_acc(x1_1.x,q.x,a1); a1=qcom_dot8_acc(x1_1.y,q.y,a1); a1=qcom_dot8_acc(x1_1.z,q.z,a1); a1=qcom_dot8_acc(x1_1.w,q.w,a1);
    }
    { uint4 q=v1&(uint4)0x0F0F0F0Fu;
      a0=qcom_dot8_acc(x0_2.x,q.x,a0); a0=qcom_dot8_acc(x0_2.y,q.y,a0); a0=qcom_dot8_acc(x0_2.z,q.z,a0); a0=qcom_dot8_acc(x0_2.w,q.w,a0);
      a1=qcom_dot8_acc(x1_2.x,q.x,a1); a1=qcom_dot8_acc(x1_2.y,q.y,a1); a1=qcom_dot8_acc(x1_2.z,q.z,a1); a1=qcom_dot8_acc(x1_2.w,q.w,a1);
    }
    { uint4 q=(v1>>4)&(uint4)0x0F0F0F0Fu;
      a0=qcom_dot8_acc(x0_3.x,q.x,a0); a0=qcom_dot8_acc(x0_3.y,q.y,a0); a0=qcom_dot8_acc(x0_3.z,q.z,a0); a0=qcom_dot8_acc(x0_3.w,q.w,a0);
      a1=qcom_dot8_acc(x1_3.x,q.x,a1); a1=qcom_dot8_acc(x1_3.y,q.y,a1); a1=qcom_dot8_acc(x1_3.z,q.z,a1); a1=qcom_dot8_acc(x1_3.w,q.w,a1);
    }
    f5_0=mad(dm.x*xd0.x,(float)a0,mad(dm.y,xd0.y,f5_0));
    f5_1=mad(dm.x*xd1.x,(float)a1,mad(dm.y,xd1.y,f5_1));
  }
  mem_fence(CLK_GLOBAL_MEM_FENCE);
  { uint4 v0=W[(b*M+6*MR+t)*2]; uint4 v1=W[(b*M+6*MR+t)*2+1]; float2 dm=convert_float2(DM[b*M+6*MR+t]);
    int a0=0,a1=0;
    { uint4 q=v0&(uint4)0x0F0F0F0Fu;
      a0=qcom_dot8_acc(x0_0.x,q.x,a0); a0=qcom_dot8_acc(x0_0.y,q.y,a0); a0=qcom_dot8_acc(x0_0.z,q.z,a0); a0=qcom_dot8_acc(x0_0.w,q.w,a0);
      a1=qcom_dot8_acc(x1_0.x,q.x,a1); a1=qcom_dot8_acc(x1_0.y,q.y,a1); a1=qcom_dot8_acc(x1_0.z,q.z,a1); a1=qcom_dot8_acc(x1_0.w,q.w,a1);
    }
    { uint4 q=(v0>>4)&(uint4)0x0F0F0F0Fu;
      a0=qcom_dot8_acc(x0_1.x,q.x,a0); a0=qcom_dot8_acc(x0_1.y,q.y,a0); a0=qcom_dot8_acc(x0_1.z,q.z,a0); a0=qcom_dot8_acc(x0_1.w,q.w,a0);
      a1=qcom_dot8_acc(x1_1.x,q.x,a1); a1=qcom_dot8_acc(x1_1.y,q.y,a1); a1=qcom_dot8_acc(x1_1.z,q.z,a1); a1=qcom_dot8_acc(x1_1.w,q.w,a1);
    }
    { uint4 q=v1&(uint4)0x0F0F0F0Fu;
      a0=qcom_dot8_acc(x0_2.x,q.x,a0); a0=qcom_dot8_acc(x0_2.y,q.y,a0); a0=qcom_dot8_acc(x0_2.z,q.z,a0); a0=qcom_dot8_acc(x0_2.w,q.w,a0);
      a1=qcom_dot8_acc(x1_2.x,q.x,a1); a1=qcom_dot8_acc(x1_2.y,q.y,a1); a1=qcom_dot8_acc(x1_2.z,q.z,a1); a1=qcom_dot8_acc(x1_2.w,q.w,a1);
    }
    { uint4 q=(v1>>4)&(uint4)0x0F0F0F0Fu;
      a0=qcom_dot8_acc(x0_3.x,q.x,a0); a0=qcom_dot8_acc(x0_3.y,q.y,a0); a0=qcom_dot8_acc(x0_3.z,q.z,a0); a0=qcom_dot8_acc(x0_3.w,q.w,a0);
      a1=qcom_dot8_acc(x1_3.x,q.x,a1); a1=qcom_dot8_acc(x1_3.y,q.y,a1); a1=qcom_dot8_acc(x1_3.z,q.z,a1); a1=qcom_dot8_acc(x1_3.w,q.w,a1);
    }
    f6_0=mad(dm.x*xd0.x,(float)a0,mad(dm.y,xd0.y,f6_0));
    f6_1=mad(dm.x*xd1.x,(float)a1,mad(dm.y,xd1.y,f6_1));
  }
  mem_fence(CLK_GLOBAL_MEM_FENCE);
  { uint4 v0=W[(b*M+7*MR+t)*2]; uint4 v1=W[(b*M+7*MR+t)*2+1]; float2 dm=convert_float2(DM[b*M+7*MR+t]);
    int a0=0,a1=0;
    { uint4 q=v0&(uint4)0x0F0F0F0Fu;
      a0=qcom_dot8_acc(x0_0.x,q.x,a0); a0=qcom_dot8_acc(x0_0.y,q.y,a0); a0=qcom_dot8_acc(x0_0.z,q.z,a0); a0=qcom_dot8_acc(x0_0.w,q.w,a0);
      a1=qcom_dot8_acc(x1_0.x,q.x,a1); a1=qcom_dot8_acc(x1_0.y,q.y,a1); a1=qcom_dot8_acc(x1_0.z,q.z,a1); a1=qcom_dot8_acc(x1_0.w,q.w,a1);
    }
    { uint4 q=(v0>>4)&(uint4)0x0F0F0F0Fu;
      a0=qcom_dot8_acc(x0_1.x,q.x,a0); a0=qcom_dot8_acc(x0_1.y,q.y,a0); a0=qcom_dot8_acc(x0_1.z,q.z,a0); a0=qcom_dot8_acc(x0_1.w,q.w,a0);
      a1=qcom_dot8_acc(x1_1.x,q.x,a1); a1=qcom_dot8_acc(x1_1.y,q.y,a1); a1=qcom_dot8_acc(x1_1.z,q.z,a1); a1=qcom_dot8_acc(x1_1.w,q.w,a1);
    }
    { uint4 q=v1&(uint4)0x0F0F0F0Fu;
      a0=qcom_dot8_acc(x0_2.x,q.x,a0); a0=qcom_dot8_acc(x0_2.y,q.y,a0); a0=qcom_dot8_acc(x0_2.z,q.z,a0); a0=qcom_dot8_acc(x0_2.w,q.w,a0);
      a1=qcom_dot8_acc(x1_2.x,q.x,a1); a1=qcom_dot8_acc(x1_2.y,q.y,a1); a1=qcom_dot8_acc(x1_2.z,q.z,a1); a1=qcom_dot8_acc(x1_2.w,q.w,a1);
    }
    { uint4 q=(v1>>4)&(uint4)0x0F0F0F0Fu;
      a0=qcom_dot8_acc(x0_3.x,q.x,a0); a0=qcom_dot8_acc(x0_3.y,q.y,a0); a0=qcom_dot8_acc(x0_3.z,q.z,a0); a0=qcom_dot8_acc(x0_3.w,q.w,a0);
      a1=qcom_dot8_acc(x1_3.x,q.x,a1); a1=qcom_dot8_acc(x1_3.y,q.y,a1); a1=qcom_dot8_acc(x1_3.z,q.z,a1); a1=qcom_dot8_acc(x1_3.w,q.w,a1);
    }
    f7_0=mad(dm.x*xd0.x,(float)a0,mad(dm.y,xd0.y,f7_0));
    f7_1=mad(dm.x*xd1.x,(float)a1,mad(dm.y,xd1.y,f7_1));
  }
  mem_fence(CLK_GLOBAL_MEM_FENCE);
  { uint4 v0=W[(b*M+8*MR+t)*2]; uint4 v1=W[(b*M+8*MR+t)*2+1]; float2 dm=convert_float2(DM[b*M+8*MR+t]);
    int a0=0,a1=0;
    { uint4 q=v0&(uint4)0x0F0F0F0Fu;
      a0=qcom_dot8_acc(x0_0.x,q.x,a0); a0=qcom_dot8_acc(x0_0.y,q.y,a0); a0=qcom_dot8_acc(x0_0.z,q.z,a0); a0=qcom_dot8_acc(x0_0.w,q.w,a0);
      a1=qcom_dot8_acc(x1_0.x,q.x,a1); a1=qcom_dot8_acc(x1_0.y,q.y,a1); a1=qcom_dot8_acc(x1_0.z,q.z,a1); a1=qcom_dot8_acc(x1_0.w,q.w,a1);
    }
    { uint4 q=(v0>>4)&(uint4)0x0F0F0F0Fu;
      a0=qcom_dot8_acc(x0_1.x,q.x,a0); a0=qcom_dot8_acc(x0_1.y,q.y,a0); a0=qcom_dot8_acc(x0_1.z,q.z,a0); a0=qcom_dot8_acc(x0_1.w,q.w,a0);
      a1=qcom_dot8_acc(x1_1.x,q.x,a1); a1=qcom_dot8_acc(x1_1.y,q.y,a1); a1=qcom_dot8_acc(x1_1.z,q.z,a1); a1=qcom_dot8_acc(x1_1.w,q.w,a1);
    }
    { uint4 q=v1&(uint4)0x0F0F0F0Fu;
      a0=qcom_dot8_acc(x0_2.x,q.x,a0); a0=qcom_dot8_acc(x0_2.y,q.y,a0); a0=qcom_dot8_acc(x0_2.z,q.z,a0); a0=qcom_dot8_acc(x0_2.w,q.w,a0);
      a1=qcom_dot8_acc(x1_2.x,q.x,a1); a1=qcom_dot8_acc(x1_2.y,q.y,a1); a1=qcom_dot8_acc(x1_2.z,q.z,a1); a1=qcom_dot8_acc(x1_2.w,q.w,a1);
    }
    { uint4 q=(v1>>4)&(uint4)0x0F0F0F0Fu;
      a0=qcom_dot8_acc(x0_3.x,q.x,a0); a0=qcom_dot8_acc(x0_3.y,q.y,a0); a0=qcom_dot8_acc(x0_3.z,q.z,a0); a0=qcom_dot8_acc(x0_3.w,q.w,a0);
      a1=qcom_dot8_acc(x1_3.x,q.x,a1); a1=qcom_dot8_acc(x1_3.y,q.y,a1); a1=qcom_dot8_acc(x1_3.z,q.z,a1); a1=qcom_dot8_acc(x1_3.w,q.w,a1);
    }
    f8_0=mad(dm.x*xd0.x,(float)a0,mad(dm.y,xd0.y,f8_0));
    f8_1=mad(dm.x*xd1.x,(float)a1,mad(dm.y,xd1.y,f8_1));
  }
  mem_fence(CLK_GLOBAL_MEM_FENCE);
  { uint4 v0=W[(b*M+9*MR+t)*2]; uint4 v1=W[(b*M+9*MR+t)*2+1]; float2 dm=convert_float2(DM[b*M+9*MR+t]);
    int a0=0,a1=0;
    { uint4 q=v0&(uint4)0x0F0F0F0Fu;
      a0=qcom_dot8_acc(x0_0.x,q.x,a0); a0=qcom_dot8_acc(x0_0.y,q.y,a0); a0=qcom_dot8_acc(x0_0.z,q.z,a0); a0=qcom_dot8_acc(x0_0.w,q.w,a0);
      a1=qcom_dot8_acc(x1_0.x,q.x,a1); a1=qcom_dot8_acc(x1_0.y,q.y,a1); a1=qcom_dot8_acc(x1_0.z,q.z,a1); a1=qcom_dot8_acc(x1_0.w,q.w,a1);
    }
    { uint4 q=(v0>>4)&(uint4)0x0F0F0F0Fu;
      a0=qcom_dot8_acc(x0_1.x,q.x,a0); a0=qcom_dot8_acc(x0_1.y,q.y,a0); a0=qcom_dot8_acc(x0_1.z,q.z,a0); a0=qcom_dot8_acc(x0_1.w,q.w,a0);
      a1=qcom_dot8_acc(x1_1.x,q.x,a1); a1=qcom_dot8_acc(x1_1.y,q.y,a1); a1=qcom_dot8_acc(x1_1.z,q.z,a1); a1=qcom_dot8_acc(x1_1.w,q.w,a1);
    }
    { uint4 q=v1&(uint4)0x0F0F0F0Fu;
      a0=qcom_dot8_acc(x0_2.x,q.x,a0); a0=qcom_dot8_acc(x0_2.y,q.y,a0); a0=qcom_dot8_acc(x0_2.z,q.z,a0); a0=qcom_dot8_acc(x0_2.w,q.w,a0);
      a1=qcom_dot8_acc(x1_2.x,q.x,a1); a1=qcom_dot8_acc(x1_2.y,q.y,a1); a1=qcom_dot8_acc(x1_2.z,q.z,a1); a1=qcom_dot8_acc(x1_2.w,q.w,a1);
    }
    { uint4 q=(v1>>4)&(uint4)0x0F0F0F0Fu;
      a0=qcom_dot8_acc(x0_3.x,q.x,a0); a0=qcom_dot8_acc(x0_3.y,q.y,a0); a0=qcom_dot8_acc(x0_3.z,q.z,a0); a0=qcom_dot8_acc(x0_3.w,q.w,a0);
      a1=qcom_dot8_acc(x1_3.x,q.x,a1); a1=qcom_dot8_acc(x1_3.y,q.y,a1); a1=qcom_dot8_acc(x1_3.z,q.z,a1); a1=qcom_dot8_acc(x1_3.w,q.w,a1);
    }
    f9_0=mad(dm.x*xd0.x,(float)a0,mad(dm.y,xd0.y,f9_0));
    f9_1=mad(dm.x*xd1.x,(float)a1,mad(dm.y,xd1.y,f9_1));
  }
  mem_fence(CLK_GLOBAL_MEM_FENCE);
  { uint4 v0=W[(b*M+10*MR+t)*2]; uint4 v1=W[(b*M+10*MR+t)*2+1]; float2 dm=convert_float2(DM[b*M+10*MR+t]);
    int a0=0,a1=0;
    { uint4 q=v0&(uint4)0x0F0F0F0Fu;
      a0=qcom_dot8_acc(x0_0.x,q.x,a0); a0=qcom_dot8_acc(x0_0.y,q.y,a0); a0=qcom_dot8_acc(x0_0.z,q.z,a0); a0=qcom_dot8_acc(x0_0.w,q.w,a0);
      a1=qcom_dot8_acc(x1_0.x,q.x,a1); a1=qcom_dot8_acc(x1_0.y,q.y,a1); a1=qcom_dot8_acc(x1_0.z,q.z,a1); a1=qcom_dot8_acc(x1_0.w,q.w,a1);
    }
    { uint4 q=(v0>>4)&(uint4)0x0F0F0F0Fu;
      a0=qcom_dot8_acc(x0_1.x,q.x,a0); a0=qcom_dot8_acc(x0_1.y,q.y,a0); a0=qcom_dot8_acc(x0_1.z,q.z,a0); a0=qcom_dot8_acc(x0_1.w,q.w,a0);
      a1=qcom_dot8_acc(x1_1.x,q.x,a1); a1=qcom_dot8_acc(x1_1.y,q.y,a1); a1=qcom_dot8_acc(x1_1.z,q.z,a1); a1=qcom_dot8_acc(x1_1.w,q.w,a1);
    }
    { uint4 q=v1&(uint4)0x0F0F0F0Fu;
      a0=qcom_dot8_acc(x0_2.x,q.x,a0); a0=qcom_dot8_acc(x0_2.y,q.y,a0); a0=qcom_dot8_acc(x0_2.z,q.z,a0); a0=qcom_dot8_acc(x0_2.w,q.w,a0);
      a1=qcom_dot8_acc(x1_2.x,q.x,a1); a1=qcom_dot8_acc(x1_2.y,q.y,a1); a1=qcom_dot8_acc(x1_2.z,q.z,a1); a1=qcom_dot8_acc(x1_2.w,q.w,a1);
    }
    { uint4 q=(v1>>4)&(uint4)0x0F0F0F0Fu;
      a0=qcom_dot8_acc(x0_3.x,q.x,a0); a0=qcom_dot8_acc(x0_3.y,q.y,a0); a0=qcom_dot8_acc(x0_3.z,q.z,a0); a0=qcom_dot8_acc(x0_3.w,q.w,a0);
      a1=qcom_dot8_acc(x1_3.x,q.x,a1); a1=qcom_dot8_acc(x1_3.y,q.y,a1); a1=qcom_dot8_acc(x1_3.z,q.z,a1); a1=qcom_dot8_acc(x1_3.w,q.w,a1);
    }
    f10_0=mad(dm.x*xd0.x,(float)a0,mad(dm.y,xd0.y,f10_0));
    f10_1=mad(dm.x*xd1.x,(float)a1,mad(dm.y,xd1.y,f10_1));
  }
  mem_fence(CLK_GLOBAL_MEM_FENCE);
  { uint4 v0=W[(b*M+11*MR+t)*2]; uint4 v1=W[(b*M+11*MR+t)*2+1]; float2 dm=convert_float2(DM[b*M+11*MR+t]);
    int a0=0,a1=0;
    { uint4 q=v0&(uint4)0x0F0F0F0Fu;
      a0=qcom_dot8_acc(x0_0.x,q.x,a0); a0=qcom_dot8_acc(x0_0.y,q.y,a0); a0=qcom_dot8_acc(x0_0.z,q.z,a0); a0=qcom_dot8_acc(x0_0.w,q.w,a0);
      a1=qcom_dot8_acc(x1_0.x,q.x,a1); a1=qcom_dot8_acc(x1_0.y,q.y,a1); a1=qcom_dot8_acc(x1_0.z,q.z,a1); a1=qcom_dot8_acc(x1_0.w,q.w,a1);
    }
    { uint4 q=(v0>>4)&(uint4)0x0F0F0F0Fu;
      a0=qcom_dot8_acc(x0_1.x,q.x,a0); a0=qcom_dot8_acc(x0_1.y,q.y,a0); a0=qcom_dot8_acc(x0_1.z,q.z,a0); a0=qcom_dot8_acc(x0_1.w,q.w,a0);
      a1=qcom_dot8_acc(x1_1.x,q.x,a1); a1=qcom_dot8_acc(x1_1.y,q.y,a1); a1=qcom_dot8_acc(x1_1.z,q.z,a1); a1=qcom_dot8_acc(x1_1.w,q.w,a1);
    }
    { uint4 q=v1&(uint4)0x0F0F0F0Fu;
      a0=qcom_dot8_acc(x0_2.x,q.x,a0); a0=qcom_dot8_acc(x0_2.y,q.y,a0); a0=qcom_dot8_acc(x0_2.z,q.z,a0); a0=qcom_dot8_acc(x0_2.w,q.w,a0);
      a1=qcom_dot8_acc(x1_2.x,q.x,a1); a1=qcom_dot8_acc(x1_2.y,q.y,a1); a1=qcom_dot8_acc(x1_2.z,q.z,a1); a1=qcom_dot8_acc(x1_2.w,q.w,a1);
    }
    { uint4 q=(v1>>4)&(uint4)0x0F0F0F0Fu;
      a0=qcom_dot8_acc(x0_3.x,q.x,a0); a0=qcom_dot8_acc(x0_3.y,q.y,a0); a0=qcom_dot8_acc(x0_3.z,q.z,a0); a0=qcom_dot8_acc(x0_3.w,q.w,a0);
      a1=qcom_dot8_acc(x1_3.x,q.x,a1); a1=qcom_dot8_acc(x1_3.y,q.y,a1); a1=qcom_dot8_acc(x1_3.z,q.z,a1); a1=qcom_dot8_acc(x1_3.w,q.w,a1);
    }
    f11_0=mad(dm.x*xd0.x,(float)a0,mad(dm.y,xd0.y,f11_0));
    f11_1=mad(dm.x*xd1.x,(float)a1,mad(dm.y,xd1.y,f11_1));
  }
  mem_fence(CLK_GLOBAL_MEM_FENCE);
  { uint4 v0=W[(b*M+12*MR+t)*2]; uint4 v1=W[(b*M+12*MR+t)*2+1]; float2 dm=convert_float2(DM[b*M+12*MR+t]);
    int a0=0,a1=0;
    { uint4 q=v0&(uint4)0x0F0F0F0Fu;
      a0=qcom_dot8_acc(x0_0.x,q.x,a0); a0=qcom_dot8_acc(x0_0.y,q.y,a0); a0=qcom_dot8_acc(x0_0.z,q.z,a0); a0=qcom_dot8_acc(x0_0.w,q.w,a0);
      a1=qcom_dot8_acc(x1_0.x,q.x,a1); a1=qcom_dot8_acc(x1_0.y,q.y,a1); a1=qcom_dot8_acc(x1_0.z,q.z,a1); a1=qcom_dot8_acc(x1_0.w,q.w,a1);
    }
    { uint4 q=(v0>>4)&(uint4)0x0F0F0F0Fu;
      a0=qcom_dot8_acc(x0_1.x,q.x,a0); a0=qcom_dot8_acc(x0_1.y,q.y,a0); a0=qcom_dot8_acc(x0_1.z,q.z,a0); a0=qcom_dot8_acc(x0_1.w,q.w,a0);
      a1=qcom_dot8_acc(x1_1.x,q.x,a1); a1=qcom_dot8_acc(x1_1.y,q.y,a1); a1=qcom_dot8_acc(x1_1.z,q.z,a1); a1=qcom_dot8_acc(x1_1.w,q.w,a1);
    }
    { uint4 q=v1&(uint4)0x0F0F0F0Fu;
      a0=qcom_dot8_acc(x0_2.x,q.x,a0); a0=qcom_dot8_acc(x0_2.y,q.y,a0); a0=qcom_dot8_acc(x0_2.z,q.z,a0); a0=qcom_dot8_acc(x0_2.w,q.w,a0);
      a1=qcom_dot8_acc(x1_2.x,q.x,a1); a1=qcom_dot8_acc(x1_2.y,q.y,a1); a1=qcom_dot8_acc(x1_2.z,q.z,a1); a1=qcom_dot8_acc(x1_2.w,q.w,a1);
    }
    { uint4 q=(v1>>4)&(uint4)0x0F0F0F0Fu;
      a0=qcom_dot8_acc(x0_3.x,q.x,a0); a0=qcom_dot8_acc(x0_3.y,q.y,a0); a0=qcom_dot8_acc(x0_3.z,q.z,a0); a0=qcom_dot8_acc(x0_3.w,q.w,a0);
      a1=qcom_dot8_acc(x1_3.x,q.x,a1); a1=qcom_dot8_acc(x1_3.y,q.y,a1); a1=qcom_dot8_acc(x1_3.z,q.z,a1); a1=qcom_dot8_acc(x1_3.w,q.w,a1);
    }
    f12_0=mad(dm.x*xd0.x,(float)a0,mad(dm.y,xd0.y,f12_0));
    f12_1=mad(dm.x*xd1.x,(float)a1,mad(dm.y,xd1.y,f12_1));
  }
  mem_fence(CLK_GLOBAL_MEM_FENCE);
  { uint4 v0=W[(b*M+13*MR+t)*2]; uint4 v1=W[(b*M+13*MR+t)*2+1]; float2 dm=convert_float2(DM[b*M+13*MR+t]);
    int a0=0,a1=0;
    { uint4 q=v0&(uint4)0x0F0F0F0Fu;
      a0=qcom_dot8_acc(x0_0.x,q.x,a0); a0=qcom_dot8_acc(x0_0.y,q.y,a0); a0=qcom_dot8_acc(x0_0.z,q.z,a0); a0=qcom_dot8_acc(x0_0.w,q.w,a0);
      a1=qcom_dot8_acc(x1_0.x,q.x,a1); a1=qcom_dot8_acc(x1_0.y,q.y,a1); a1=qcom_dot8_acc(x1_0.z,q.z,a1); a1=qcom_dot8_acc(x1_0.w,q.w,a1);
    }
    { uint4 q=(v0>>4)&(uint4)0x0F0F0F0Fu;
      a0=qcom_dot8_acc(x0_1.x,q.x,a0); a0=qcom_dot8_acc(x0_1.y,q.y,a0); a0=qcom_dot8_acc(x0_1.z,q.z,a0); a0=qcom_dot8_acc(x0_1.w,q.w,a0);
      a1=qcom_dot8_acc(x1_1.x,q.x,a1); a1=qcom_dot8_acc(x1_1.y,q.y,a1); a1=qcom_dot8_acc(x1_1.z,q.z,a1); a1=qcom_dot8_acc(x1_1.w,q.w,a1);
    }
    { uint4 q=v1&(uint4)0x0F0F0F0Fu;
      a0=qcom_dot8_acc(x0_2.x,q.x,a0); a0=qcom_dot8_acc(x0_2.y,q.y,a0); a0=qcom_dot8_acc(x0_2.z,q.z,a0); a0=qcom_dot8_acc(x0_2.w,q.w,a0);
      a1=qcom_dot8_acc(x1_2.x,q.x,a1); a1=qcom_dot8_acc(x1_2.y,q.y,a1); a1=qcom_dot8_acc(x1_2.z,q.z,a1); a1=qcom_dot8_acc(x1_2.w,q.w,a1);
    }
    { uint4 q=(v1>>4)&(uint4)0x0F0F0F0Fu;
      a0=qcom_dot8_acc(x0_3.x,q.x,a0); a0=qcom_dot8_acc(x0_3.y,q.y,a0); a0=qcom_dot8_acc(x0_3.z,q.z,a0); a0=qcom_dot8_acc(x0_3.w,q.w,a0);
      a1=qcom_dot8_acc(x1_3.x,q.x,a1); a1=qcom_dot8_acc(x1_3.y,q.y,a1); a1=qcom_dot8_acc(x1_3.z,q.z,a1); a1=qcom_dot8_acc(x1_3.w,q.w,a1);
    }
    f13_0=mad(dm.x*xd0.x,(float)a0,mad(dm.y,xd0.y,f13_0));
    f13_1=mad(dm.x*xd1.x,(float)a1,mad(dm.y,xd1.y,f13_1));
  }
  mem_fence(CLK_GLOBAL_MEM_FENCE);
  { uint4 v0=W[(b*M+14*MR+t)*2]; uint4 v1=W[(b*M+14*MR+t)*2+1]; float2 dm=convert_float2(DM[b*M+14*MR+t]);
    int a0=0,a1=0;
    { uint4 q=v0&(uint4)0x0F0F0F0Fu;
      a0=qcom_dot8_acc(x0_0.x,q.x,a0); a0=qcom_dot8_acc(x0_0.y,q.y,a0); a0=qcom_dot8_acc(x0_0.z,q.z,a0); a0=qcom_dot8_acc(x0_0.w,q.w,a0);
      a1=qcom_dot8_acc(x1_0.x,q.x,a1); a1=qcom_dot8_acc(x1_0.y,q.y,a1); a1=qcom_dot8_acc(x1_0.z,q.z,a1); a1=qcom_dot8_acc(x1_0.w,q.w,a1);
    }
    { uint4 q=(v0>>4)&(uint4)0x0F0F0F0Fu;
      a0=qcom_dot8_acc(x0_1.x,q.x,a0); a0=qcom_dot8_acc(x0_1.y,q.y,a0); a0=qcom_dot8_acc(x0_1.z,q.z,a0); a0=qcom_dot8_acc(x0_1.w,q.w,a0);
      a1=qcom_dot8_acc(x1_1.x,q.x,a1); a1=qcom_dot8_acc(x1_1.y,q.y,a1); a1=qcom_dot8_acc(x1_1.z,q.z,a1); a1=qcom_dot8_acc(x1_1.w,q.w,a1);
    }
    { uint4 q=v1&(uint4)0x0F0F0F0Fu;
      a0=qcom_dot8_acc(x0_2.x,q.x,a0); a0=qcom_dot8_acc(x0_2.y,q.y,a0); a0=qcom_dot8_acc(x0_2.z,q.z,a0); a0=qcom_dot8_acc(x0_2.w,q.w,a0);
      a1=qcom_dot8_acc(x1_2.x,q.x,a1); a1=qcom_dot8_acc(x1_2.y,q.y,a1); a1=qcom_dot8_acc(x1_2.z,q.z,a1); a1=qcom_dot8_acc(x1_2.w,q.w,a1);
    }
    { uint4 q=(v1>>4)&(uint4)0x0F0F0F0Fu;
      a0=qcom_dot8_acc(x0_3.x,q.x,a0); a0=qcom_dot8_acc(x0_3.y,q.y,a0); a0=qcom_dot8_acc(x0_3.z,q.z,a0); a0=qcom_dot8_acc(x0_3.w,q.w,a0);
      a1=qcom_dot8_acc(x1_3.x,q.x,a1); a1=qcom_dot8_acc(x1_3.y,q.y,a1); a1=qcom_dot8_acc(x1_3.z,q.z,a1); a1=qcom_dot8_acc(x1_3.w,q.w,a1);
    }
    f14_0=mad(dm.x*xd0.x,(float)a0,mad(dm.y,xd0.y,f14_0));
    f14_1=mad(dm.x*xd1.x,(float)a1,mad(dm.y,xd1.y,f14_1));
  }
  mem_fence(CLK_GLOBAL_MEM_FENCE);
  { uint4 v0=W[(b*M+15*MR+t)*2]; uint4 v1=W[(b*M+15*MR+t)*2+1]; float2 dm=convert_float2(DM[b*M+15*MR+t]);
    int a0=0,a1=0;
    { uint4 q=v0&(uint4)0x0F0F0F0Fu;
      a0=qcom_dot8_acc(x0_0.x,q.x,a0); a0=qcom_dot8_acc(x0_0.y,q.y,a0); a0=qcom_dot8_acc(x0_0.z,q.z,a0); a0=qcom_dot8_acc(x0_0.w,q.w,a0);
      a1=qcom_dot8_acc(x1_0.x,q.x,a1); a1=qcom_dot8_acc(x1_0.y,q.y,a1); a1=qcom_dot8_acc(x1_0.z,q.z,a1); a1=qcom_dot8_acc(x1_0.w,q.w,a1);
    }
    { uint4 q=(v0>>4)&(uint4)0x0F0F0F0Fu;
      a0=qcom_dot8_acc(x0_1.x,q.x,a0); a0=qcom_dot8_acc(x0_1.y,q.y,a0); a0=qcom_dot8_acc(x0_1.z,q.z,a0); a0=qcom_dot8_acc(x0_1.w,q.w,a0);
      a1=qcom_dot8_acc(x1_1.x,q.x,a1); a1=qcom_dot8_acc(x1_1.y,q.y,a1); a1=qcom_dot8_acc(x1_1.z,q.z,a1); a1=qcom_dot8_acc(x1_1.w,q.w,a1);
    }
    { uint4 q=v1&(uint4)0x0F0F0F0Fu;
      a0=qcom_dot8_acc(x0_2.x,q.x,a0); a0=qcom_dot8_acc(x0_2.y,q.y,a0); a0=qcom_dot8_acc(x0_2.z,q.z,a0); a0=qcom_dot8_acc(x0_2.w,q.w,a0);
      a1=qcom_dot8_acc(x1_2.x,q.x,a1); a1=qcom_dot8_acc(x1_2.y,q.y,a1); a1=qcom_dot8_acc(x1_2.z,q.z,a1); a1=qcom_dot8_acc(x1_2.w,q.w,a1);
    }
    { uint4 q=(v1>>4)&(uint4)0x0F0F0F0Fu;
      a0=qcom_dot8_acc(x0_3.x,q.x,a0); a0=qcom_dot8_acc(x0_3.y,q.y,a0); a0=qcom_dot8_acc(x0_3.z,q.z,a0); a0=qcom_dot8_acc(x0_3.w,q.w,a0);
      a1=qcom_dot8_acc(x1_3.x,q.x,a1); a1=qcom_dot8_acc(x1_3.y,q.y,a1); a1=qcom_dot8_acc(x1_3.z,q.z,a1); a1=qcom_dot8_acc(x1_3.w,q.w,a1);
    }
    f15_0=mad(dm.x*xd0.x,(float)a0,mad(dm.y,xd0.y,f15_0));
    f15_1=mad(dm.x*xd1.x,(float)a1,mad(dm.y,xd1.y,f15_1));
  }
 }
 Y[0*M+0*MR+t]=f0_0;
 Y[1*M+0*MR+t]=f0_1;
 Y[0*M+1*MR+t]=f1_0;
 Y[1*M+1*MR+t]=f1_1;
 Y[0*M+2*MR+t]=f2_0;
 Y[1*M+2*MR+t]=f2_1;
 Y[0*M+3*MR+t]=f3_0;
 Y[1*M+3*MR+t]=f3_1;
 Y[0*M+4*MR+t]=f4_0;
 Y[1*M+4*MR+t]=f4_1;
 Y[0*M+5*MR+t]=f5_0;
 Y[1*M+5*MR+t]=f5_1;
 Y[0*M+6*MR+t]=f6_0;
 Y[1*M+6*MR+t]=f6_1;
 Y[0*M+7*MR+t]=f7_0;
 Y[1*M+7*MR+t]=f7_1;
 Y[0*M+8*MR+t]=f8_0;
 Y[1*M+8*MR+t]=f8_1;
 Y[0*M+9*MR+t]=f9_0;
 Y[1*M+9*MR+t]=f9_1;
 Y[0*M+10*MR+t]=f10_0;
 Y[1*M+10*MR+t]=f10_1;
 Y[0*M+11*MR+t]=f11_0;
 Y[1*M+11*MR+t]=f11_1;
 Y[0*M+12*MR+t]=f12_0;
 Y[1*M+12*MR+t]=f12_1;
 Y[0*M+13*MR+t]=f13_0;
 Y[1*M+13*MR+t]=f13_1;
 Y[0*M+14*MR+t]=f14_0;
 Y[1*M+14*MR+t]=f14_1;
 Y[0*M+15*MR+t]=f15_0;
 Y[1*M+15*MR+t]=f15_1;
}
__kernel void empty(__global float* y){}
__kernel void stream(__global const uint4* restrict W, __global uint* restrict Y, int C){ const int t=get_global_id(0),T=get_global_size(0); uint4 s=(uint4)0; for(int c=0;c<C;c++) s^=W[c*T+t]; Y[t]=s.x^s.y^s.z^s.w; }
