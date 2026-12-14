#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_qcom_dot_product8 : enable
#define MR (M/4)
#define NGR (N/4)
__kernel __attribute__((reqd_work_group_size(WGS,1,1))) void gemm(__global const uint4* restrict W, __global const uint4* restrict X, __global const float2* restrict SW, __global float* restrict Y, __global const float* restrict XS){
 const int ng=get_global_id(0)%NGR, t=get_global_id(0)/NGR; X+=ng*4*(K/16); XS+=ng*4; Y+=ng*4*M;
 int a0_0=0,a0_1=0,a0_2=0,a0_3=0;
 int a1_0=0,a1_1=0,a1_2=0,a1_3=0;
 int a2_0=0,a2_1=0,a2_2=0,a2_3=0;
 int a3_0=0,a3_1=0,a3_2=0,a3_3=0;
 float f0_0=0.f,f0_1=0.f,f0_2=0.f,f0_3=0.f,f1_0=0.f,f1_1=0.f,f1_2=0.f,f1_3=0.f,f2_0=0.f,f2_1=0.f,f2_2=0.f,f2_3=0.f,f3_0=0.f,f3_1=0.f,f3_2=0.f,f3_3=0.f;
 for(int c=0;c<K/16;c++){
  uint4 x0=X[0*(K/16)+c];
  uint4 x1=X[1*(K/16)+c];
  uint4 x2=X[2*(K/16)+c];
  uint4 x3=X[3*(K/16)+c];
  { uint4 w=W[c*M+0*MR+t];
    a0_0=qcom_dot8_acc(w.x,x0.x,a0_0); a0_0=qcom_dot8_acc(w.y,x0.y,a0_0); a0_0=qcom_dot8_acc(w.z,x0.z,a0_0); a0_0=qcom_dot8_acc(w.w,x0.w,a0_0);
    a0_1=qcom_dot8_acc(w.x,x1.x,a0_1); a0_1=qcom_dot8_acc(w.y,x1.y,a0_1); a0_1=qcom_dot8_acc(w.z,x1.z,a0_1); a0_1=qcom_dot8_acc(w.w,x1.w,a0_1);
    a0_2=qcom_dot8_acc(w.x,x2.x,a0_2); a0_2=qcom_dot8_acc(w.y,x2.y,a0_2); a0_2=qcom_dot8_acc(w.z,x2.z,a0_2); a0_2=qcom_dot8_acc(w.w,x2.w,a0_2);
    a0_3=qcom_dot8_acc(w.x,x3.x,a0_3); a0_3=qcom_dot8_acc(w.y,x3.y,a0_3); a0_3=qcom_dot8_acc(w.z,x3.z,a0_3); a0_3=qcom_dot8_acc(w.w,x3.w,a0_3);
  }
  { uint4 w=W[c*M+1*MR+t];
    a1_0=qcom_dot8_acc(w.x,x0.x,a1_0); a1_0=qcom_dot8_acc(w.y,x0.y,a1_0); a1_0=qcom_dot8_acc(w.z,x0.z,a1_0); a1_0=qcom_dot8_acc(w.w,x0.w,a1_0);
    a1_1=qcom_dot8_acc(w.x,x1.x,a1_1); a1_1=qcom_dot8_acc(w.y,x1.y,a1_1); a1_1=qcom_dot8_acc(w.z,x1.z,a1_1); a1_1=qcom_dot8_acc(w.w,x1.w,a1_1);
    a1_2=qcom_dot8_acc(w.x,x2.x,a1_2); a1_2=qcom_dot8_acc(w.y,x2.y,a1_2); a1_2=qcom_dot8_acc(w.z,x2.z,a1_2); a1_2=qcom_dot8_acc(w.w,x2.w,a1_2);
    a1_3=qcom_dot8_acc(w.x,x3.x,a1_3); a1_3=qcom_dot8_acc(w.y,x3.y,a1_3); a1_3=qcom_dot8_acc(w.z,x3.z,a1_3); a1_3=qcom_dot8_acc(w.w,x3.w,a1_3);
  }
  { uint4 w=W[c*M+2*MR+t];
    a2_0=qcom_dot8_acc(w.x,x0.x,a2_0); a2_0=qcom_dot8_acc(w.y,x0.y,a2_0); a2_0=qcom_dot8_acc(w.z,x0.z,a2_0); a2_0=qcom_dot8_acc(w.w,x0.w,a2_0);
    a2_1=qcom_dot8_acc(w.x,x1.x,a2_1); a2_1=qcom_dot8_acc(w.y,x1.y,a2_1); a2_1=qcom_dot8_acc(w.z,x1.z,a2_1); a2_1=qcom_dot8_acc(w.w,x1.w,a2_1);
    a2_2=qcom_dot8_acc(w.x,x2.x,a2_2); a2_2=qcom_dot8_acc(w.y,x2.y,a2_2); a2_2=qcom_dot8_acc(w.z,x2.z,a2_2); a2_2=qcom_dot8_acc(w.w,x2.w,a2_2);
    a2_3=qcom_dot8_acc(w.x,x3.x,a2_3); a2_3=qcom_dot8_acc(w.y,x3.y,a2_3); a2_3=qcom_dot8_acc(w.z,x3.z,a2_3); a2_3=qcom_dot8_acc(w.w,x3.w,a2_3);
  }
  { uint4 w=W[c*M+3*MR+t];
    a3_0=qcom_dot8_acc(w.x,x0.x,a3_0); a3_0=qcom_dot8_acc(w.y,x0.y,a3_0); a3_0=qcom_dot8_acc(w.z,x0.z,a3_0); a3_0=qcom_dot8_acc(w.w,x0.w,a3_0);
    a3_1=qcom_dot8_acc(w.x,x1.x,a3_1); a3_1=qcom_dot8_acc(w.y,x1.y,a3_1); a3_1=qcom_dot8_acc(w.z,x1.z,a3_1); a3_1=qcom_dot8_acc(w.w,x1.w,a3_1);
    a3_2=qcom_dot8_acc(w.x,x2.x,a3_2); a3_2=qcom_dot8_acc(w.y,x2.y,a3_2); a3_2=qcom_dot8_acc(w.z,x2.z,a3_2); a3_2=qcom_dot8_acc(w.w,x2.w,a3_2);
    a3_3=qcom_dot8_acc(w.x,x3.x,a3_3); a3_3=qcom_dot8_acc(w.y,x3.y,a3_3); a3_3=qcom_dot8_acc(w.z,x3.z,a3_3); a3_3=qcom_dot8_acc(w.w,x3.w,a3_3);
  }
  if(c&1){ f0_0=mad((float)a0_0,SW[t].x*XS[0],f0_0); a0_0=0; f0_1=mad((float)a0_1,SW[t].x*XS[1],f0_1); a0_1=0; f0_2=mad((float)a0_2,SW[t].x*XS[2],f0_2); a0_2=0; f0_3=mad((float)a0_3,SW[t].x*XS[3],f0_3); a0_3=0; f1_0=mad((float)a1_0,SW[t].x*XS[0],f1_0); a1_0=0; f1_1=mad((float)a1_1,SW[t].x*XS[1],f1_1); a1_1=0; f1_2=mad((float)a1_2,SW[t].x*XS[2],f1_2); a1_2=0; f1_3=mad((float)a1_3,SW[t].x*XS[3],f1_3); a1_3=0; f2_0=mad((float)a2_0,SW[t].x*XS[0],f2_0); a2_0=0; f2_1=mad((float)a2_1,SW[t].x*XS[1],f2_1); a2_1=0; f2_2=mad((float)a2_2,SW[t].x*XS[2],f2_2); a2_2=0; f2_3=mad((float)a2_3,SW[t].x*XS[3],f2_3); a2_3=0; f3_0=mad((float)a3_0,SW[t].x*XS[0],f3_0); a3_0=0; f3_1=mad((float)a3_1,SW[t].x*XS[1],f3_1); a3_1=0; f3_2=mad((float)a3_2,SW[t].x*XS[2],f3_2); a3_2=0; f3_3=mad((float)a3_3,SW[t].x*XS[3],f3_3); a3_3=0; }
 }
 { float2 sw=SW[0*MR+t];
   Y[0*M+0*MR+t]=1.0f*XS[0]*(f0_0+(float)(a0_0-128*(int)sw.y));
   Y[1*M+0*MR+t]=1.0f*XS[1]*(f0_1+(float)(a0_1-128*(int)sw.y));
   Y[2*M+0*MR+t]=1.0f*XS[2]*(f0_2+(float)(a0_2-128*(int)sw.y));
   Y[3*M+0*MR+t]=1.0f*XS[3]*(f0_3+(float)(a0_3-128*(int)sw.y));
 }
 { float2 sw=SW[1*MR+t];
   Y[0*M+1*MR+t]=1.0f*XS[0]*(f1_0+(float)(a1_0-128*(int)sw.y));
   Y[1*M+1*MR+t]=1.0f*XS[1]*(f1_1+(float)(a1_1-128*(int)sw.y));
   Y[2*M+1*MR+t]=1.0f*XS[2]*(f1_2+(float)(a1_2-128*(int)sw.y));
   Y[3*M+1*MR+t]=1.0f*XS[3]*(f1_3+(float)(a1_3-128*(int)sw.y));
 }
 { float2 sw=SW[2*MR+t];
   Y[0*M+2*MR+t]=1.0f*XS[0]*(f2_0+(float)(a2_0-128*(int)sw.y));
   Y[1*M+2*MR+t]=1.0f*XS[1]*(f2_1+(float)(a2_1-128*(int)sw.y));
   Y[2*M+2*MR+t]=1.0f*XS[2]*(f2_2+(float)(a2_2-128*(int)sw.y));
   Y[3*M+2*MR+t]=1.0f*XS[3]*(f2_3+(float)(a2_3-128*(int)sw.y));
 }
 { float2 sw=SW[3*MR+t];
   Y[0*M+3*MR+t]=1.0f*XS[0]*(f3_0+(float)(a3_0-128*(int)sw.y));
   Y[1*M+3*MR+t]=1.0f*XS[1]*(f3_1+(float)(a3_1-128*(int)sw.y));
   Y[2*M+3*MR+t]=1.0f*XS[2]*(f3_2+(float)(a3_2-128*(int)sw.y));
   Y[3*M+3*MR+t]=1.0f*XS[3]*(f3_3+(float)(a3_3-128*(int)sw.y));
 }
}
__kernel void empty(__global float* y){}
__kernel void stream(__global const uint4* restrict W, __global uint* restrict Y, int C){ const int t=get_global_id(0),T=get_global_size(0); uint4 s=(uint4)0; for(int c=0;c<C;c++) s^=W[c*T+t]; Y[t]=s.x^s.y^s.z^s.w; }
