#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_qcom_dot_product8 : enable
#define MR (M/8)
#define NGR (N/1)
__kernel __attribute__((reqd_work_group_size(WGS,1,1))) void gemm(__global const uint4* restrict W, __global const uint4* restrict X, __global const float2* restrict SW, __global float* restrict Y, __global const float* restrict XS){
 const int ng=get_global_id(0)%NGR, t=get_global_id(0)/NGR; X+=ng*1*(K/16); XS+=ng*1; Y+=ng*1*M;
 int a0_0=0;
 int a1_0=0;
 int a2_0=0;
 int a3_0=0;
 int a4_0=0;
 int a5_0=0;
 int a6_0=0;
 int a7_0=0;
 for(int c=0;c<K/16;c++){
  uint4 x0=X[0*(K/16)+c];
  { uint4 w=W[c*M+0*MR+t];
    a0_0=qcom_dot8_acc(w.x,x0.x,a0_0); a0_0=qcom_dot8_acc(w.y,x0.y,a0_0); a0_0=qcom_dot8_acc(w.z,x0.z,a0_0); a0_0=qcom_dot8_acc(w.w,x0.w,a0_0);
  }
  { uint4 w=W[c*M+1*MR+t];
    a1_0=qcom_dot8_acc(w.x,x0.x,a1_0); a1_0=qcom_dot8_acc(w.y,x0.y,a1_0); a1_0=qcom_dot8_acc(w.z,x0.z,a1_0); a1_0=qcom_dot8_acc(w.w,x0.w,a1_0);
  }
  { uint4 w=W[c*M+2*MR+t];
    a2_0=qcom_dot8_acc(w.x,x0.x,a2_0); a2_0=qcom_dot8_acc(w.y,x0.y,a2_0); a2_0=qcom_dot8_acc(w.z,x0.z,a2_0); a2_0=qcom_dot8_acc(w.w,x0.w,a2_0);
  }
  { uint4 w=W[c*M+3*MR+t];
    a3_0=qcom_dot8_acc(w.x,x0.x,a3_0); a3_0=qcom_dot8_acc(w.y,x0.y,a3_0); a3_0=qcom_dot8_acc(w.z,x0.z,a3_0); a3_0=qcom_dot8_acc(w.w,x0.w,a3_0);
  }
  { uint4 w=W[c*M+4*MR+t];
    a4_0=qcom_dot8_acc(w.x,x0.x,a4_0); a4_0=qcom_dot8_acc(w.y,x0.y,a4_0); a4_0=qcom_dot8_acc(w.z,x0.z,a4_0); a4_0=qcom_dot8_acc(w.w,x0.w,a4_0);
  }
  { uint4 w=W[c*M+5*MR+t];
    a5_0=qcom_dot8_acc(w.x,x0.x,a5_0); a5_0=qcom_dot8_acc(w.y,x0.y,a5_0); a5_0=qcom_dot8_acc(w.z,x0.z,a5_0); a5_0=qcom_dot8_acc(w.w,x0.w,a5_0);
  }
  { uint4 w=W[c*M+6*MR+t];
    a6_0=qcom_dot8_acc(w.x,x0.x,a6_0); a6_0=qcom_dot8_acc(w.y,x0.y,a6_0); a6_0=qcom_dot8_acc(w.z,x0.z,a6_0); a6_0=qcom_dot8_acc(w.w,x0.w,a6_0);
  }
  { uint4 w=W[c*M+7*MR+t];
    a7_0=qcom_dot8_acc(w.x,x0.x,a7_0); a7_0=qcom_dot8_acc(w.y,x0.y,a7_0); a7_0=qcom_dot8_acc(w.z,x0.z,a7_0); a7_0=qcom_dot8_acc(w.w,x0.w,a7_0);
  }
 }
 { float2 sw=SW[0*MR+t];
   Y[0*M+0*MR+t]=sw.x*XS[0]*(float)(a0_0-128*(int)sw.y);
 }
 { float2 sw=SW[1*MR+t];
   Y[0*M+1*MR+t]=sw.x*XS[0]*(float)(a1_0-128*(int)sw.y);
 }
 { float2 sw=SW[2*MR+t];
   Y[0*M+2*MR+t]=sw.x*XS[0]*(float)(a2_0-128*(int)sw.y);
 }
 { float2 sw=SW[3*MR+t];
   Y[0*M+3*MR+t]=sw.x*XS[0]*(float)(a3_0-128*(int)sw.y);
 }
 { float2 sw=SW[4*MR+t];
   Y[0*M+4*MR+t]=sw.x*XS[0]*(float)(a4_0-128*(int)sw.y);
 }
 { float2 sw=SW[5*MR+t];
   Y[0*M+5*MR+t]=sw.x*XS[0]*(float)(a5_0-128*(int)sw.y);
 }
 { float2 sw=SW[6*MR+t];
   Y[0*M+6*MR+t]=sw.x*XS[0]*(float)(a6_0-128*(int)sw.y);
 }
 { float2 sw=SW[7*MR+t];
   Y[0*M+7*MR+t]=sw.x*XS[0]*(float)(a7_0-128*(int)sw.y);
 }
}
__kernel void empty(__global float* y){}
__kernel void stream(__global const uint4* restrict W, __global uint* restrict Y, int C){ const int t=get_global_id(0),T=get_global_size(0); uint4 s=(uint4)0; for(int c=0;c<C;c++) s^=W[c*T+t]; Y[t]=s.x^s.y^s.z^s.w; }
