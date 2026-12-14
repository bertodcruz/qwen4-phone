#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_qcom_dot_product8 : enable
#define MR (M/8)
#define NGR (N/8)
__kernel __attribute__((reqd_work_group_size(WGS,1,1))) void gemm(__global const uint4* restrict W, __global const uint4* restrict X, __global const float2* restrict SW, __global float* restrict Y, __global const float* restrict XS){
 const int ng=get_global_id(0)%NGR, t=get_global_id(0)/NGR; X+=ng*8*(K/16); XS+=ng*8; Y+=ng*8*M;
 int a0_0=0,a0_1=0,a0_2=0,a0_3=0,a0_4=0,a0_5=0,a0_6=0,a0_7=0;
 int a1_0=0,a1_1=0,a1_2=0,a1_3=0,a1_4=0,a1_5=0,a1_6=0,a1_7=0;
 int a2_0=0,a2_1=0,a2_2=0,a2_3=0,a2_4=0,a2_5=0,a2_6=0,a2_7=0;
 int a3_0=0,a3_1=0,a3_2=0,a3_3=0,a3_4=0,a3_5=0,a3_6=0,a3_7=0;
 int a4_0=0,a4_1=0,a4_2=0,a4_3=0,a4_4=0,a4_5=0,a4_6=0,a4_7=0;
 int a5_0=0,a5_1=0,a5_2=0,a5_3=0,a5_4=0,a5_5=0,a5_6=0,a5_7=0;
 int a6_0=0,a6_1=0,a6_2=0,a6_3=0,a6_4=0,a6_5=0,a6_6=0,a6_7=0;
 int a7_0=0,a7_1=0,a7_2=0,a7_3=0,a7_4=0,a7_5=0,a7_6=0,a7_7=0;
 for(int c=0;c<K/16;c++){
  uint4 x0=X[0*(K/16)+c];
  uint4 x1=X[1*(K/16)+c];
  uint4 x2=X[2*(K/16)+c];
  uint4 x3=X[3*(K/16)+c];
  uint4 x4=X[4*(K/16)+c];
  uint4 x5=X[5*(K/16)+c];
  uint4 x6=X[6*(K/16)+c];
  uint4 x7=X[7*(K/16)+c];
  { uint4 w=W[c*M+0*MR+t];
    a0_0=qcom_dot8_acc(w.x,x0.x,a0_0); a0_0=qcom_dot8_acc(w.y,x0.y,a0_0); a0_0=qcom_dot8_acc(w.z,x0.z,a0_0); a0_0=qcom_dot8_acc(w.w,x0.w,a0_0);
    a0_1=qcom_dot8_acc(w.x,x1.x,a0_1); a0_1=qcom_dot8_acc(w.y,x1.y,a0_1); a0_1=qcom_dot8_acc(w.z,x1.z,a0_1); a0_1=qcom_dot8_acc(w.w,x1.w,a0_1);
    a0_2=qcom_dot8_acc(w.x,x2.x,a0_2); a0_2=qcom_dot8_acc(w.y,x2.y,a0_2); a0_2=qcom_dot8_acc(w.z,x2.z,a0_2); a0_2=qcom_dot8_acc(w.w,x2.w,a0_2);
    a0_3=qcom_dot8_acc(w.x,x3.x,a0_3); a0_3=qcom_dot8_acc(w.y,x3.y,a0_3); a0_3=qcom_dot8_acc(w.z,x3.z,a0_3); a0_3=qcom_dot8_acc(w.w,x3.w,a0_3);
    a0_4=qcom_dot8_acc(w.x,x4.x,a0_4); a0_4=qcom_dot8_acc(w.y,x4.y,a0_4); a0_4=qcom_dot8_acc(w.z,x4.z,a0_4); a0_4=qcom_dot8_acc(w.w,x4.w,a0_4);
    a0_5=qcom_dot8_acc(w.x,x5.x,a0_5); a0_5=qcom_dot8_acc(w.y,x5.y,a0_5); a0_5=qcom_dot8_acc(w.z,x5.z,a0_5); a0_5=qcom_dot8_acc(w.w,x5.w,a0_5);
    a0_6=qcom_dot8_acc(w.x,x6.x,a0_6); a0_6=qcom_dot8_acc(w.y,x6.y,a0_6); a0_6=qcom_dot8_acc(w.z,x6.z,a0_6); a0_6=qcom_dot8_acc(w.w,x6.w,a0_6);
    a0_7=qcom_dot8_acc(w.x,x7.x,a0_7); a0_7=qcom_dot8_acc(w.y,x7.y,a0_7); a0_7=qcom_dot8_acc(w.z,x7.z,a0_7); a0_7=qcom_dot8_acc(w.w,x7.w,a0_7);
  }
  { uint4 w=W[c*M+1*MR+t];
    a1_0=qcom_dot8_acc(w.x,x0.x,a1_0); a1_0=qcom_dot8_acc(w.y,x0.y,a1_0); a1_0=qcom_dot8_acc(w.z,x0.z,a1_0); a1_0=qcom_dot8_acc(w.w,x0.w,a1_0);
    a1_1=qcom_dot8_acc(w.x,x1.x,a1_1); a1_1=qcom_dot8_acc(w.y,x1.y,a1_1); a1_1=qcom_dot8_acc(w.z,x1.z,a1_1); a1_1=qcom_dot8_acc(w.w,x1.w,a1_1);
    a1_2=qcom_dot8_acc(w.x,x2.x,a1_2); a1_2=qcom_dot8_acc(w.y,x2.y,a1_2); a1_2=qcom_dot8_acc(w.z,x2.z,a1_2); a1_2=qcom_dot8_acc(w.w,x2.w,a1_2);
    a1_3=qcom_dot8_acc(w.x,x3.x,a1_3); a1_3=qcom_dot8_acc(w.y,x3.y,a1_3); a1_3=qcom_dot8_acc(w.z,x3.z,a1_3); a1_3=qcom_dot8_acc(w.w,x3.w,a1_3);
    a1_4=qcom_dot8_acc(w.x,x4.x,a1_4); a1_4=qcom_dot8_acc(w.y,x4.y,a1_4); a1_4=qcom_dot8_acc(w.z,x4.z,a1_4); a1_4=qcom_dot8_acc(w.w,x4.w,a1_4);
    a1_5=qcom_dot8_acc(w.x,x5.x,a1_5); a1_5=qcom_dot8_acc(w.y,x5.y,a1_5); a1_5=qcom_dot8_acc(w.z,x5.z,a1_5); a1_5=qcom_dot8_acc(w.w,x5.w,a1_5);
    a1_6=qcom_dot8_acc(w.x,x6.x,a1_6); a1_6=qcom_dot8_acc(w.y,x6.y,a1_6); a1_6=qcom_dot8_acc(w.z,x6.z,a1_6); a1_6=qcom_dot8_acc(w.w,x6.w,a1_6);
    a1_7=qcom_dot8_acc(w.x,x7.x,a1_7); a1_7=qcom_dot8_acc(w.y,x7.y,a1_7); a1_7=qcom_dot8_acc(w.z,x7.z,a1_7); a1_7=qcom_dot8_acc(w.w,x7.w,a1_7);
  }
  { uint4 w=W[c*M+2*MR+t];
    a2_0=qcom_dot8_acc(w.x,x0.x,a2_0); a2_0=qcom_dot8_acc(w.y,x0.y,a2_0); a2_0=qcom_dot8_acc(w.z,x0.z,a2_0); a2_0=qcom_dot8_acc(w.w,x0.w,a2_0);
    a2_1=qcom_dot8_acc(w.x,x1.x,a2_1); a2_1=qcom_dot8_acc(w.y,x1.y,a2_1); a2_1=qcom_dot8_acc(w.z,x1.z,a2_1); a2_1=qcom_dot8_acc(w.w,x1.w,a2_1);
    a2_2=qcom_dot8_acc(w.x,x2.x,a2_2); a2_2=qcom_dot8_acc(w.y,x2.y,a2_2); a2_2=qcom_dot8_acc(w.z,x2.z,a2_2); a2_2=qcom_dot8_acc(w.w,x2.w,a2_2);
    a2_3=qcom_dot8_acc(w.x,x3.x,a2_3); a2_3=qcom_dot8_acc(w.y,x3.y,a2_3); a2_3=qcom_dot8_acc(w.z,x3.z,a2_3); a2_3=qcom_dot8_acc(w.w,x3.w,a2_3);
    a2_4=qcom_dot8_acc(w.x,x4.x,a2_4); a2_4=qcom_dot8_acc(w.y,x4.y,a2_4); a2_4=qcom_dot8_acc(w.z,x4.z,a2_4); a2_4=qcom_dot8_acc(w.w,x4.w,a2_4);
    a2_5=qcom_dot8_acc(w.x,x5.x,a2_5); a2_5=qcom_dot8_acc(w.y,x5.y,a2_5); a2_5=qcom_dot8_acc(w.z,x5.z,a2_5); a2_5=qcom_dot8_acc(w.w,x5.w,a2_5);
    a2_6=qcom_dot8_acc(w.x,x6.x,a2_6); a2_6=qcom_dot8_acc(w.y,x6.y,a2_6); a2_6=qcom_dot8_acc(w.z,x6.z,a2_6); a2_6=qcom_dot8_acc(w.w,x6.w,a2_6);
    a2_7=qcom_dot8_acc(w.x,x7.x,a2_7); a2_7=qcom_dot8_acc(w.y,x7.y,a2_7); a2_7=qcom_dot8_acc(w.z,x7.z,a2_7); a2_7=qcom_dot8_acc(w.w,x7.w,a2_7);
  }
  { uint4 w=W[c*M+3*MR+t];
    a3_0=qcom_dot8_acc(w.x,x0.x,a3_0); a3_0=qcom_dot8_acc(w.y,x0.y,a3_0); a3_0=qcom_dot8_acc(w.z,x0.z,a3_0); a3_0=qcom_dot8_acc(w.w,x0.w,a3_0);
    a3_1=qcom_dot8_acc(w.x,x1.x,a3_1); a3_1=qcom_dot8_acc(w.y,x1.y,a3_1); a3_1=qcom_dot8_acc(w.z,x1.z,a3_1); a3_1=qcom_dot8_acc(w.w,x1.w,a3_1);
    a3_2=qcom_dot8_acc(w.x,x2.x,a3_2); a3_2=qcom_dot8_acc(w.y,x2.y,a3_2); a3_2=qcom_dot8_acc(w.z,x2.z,a3_2); a3_2=qcom_dot8_acc(w.w,x2.w,a3_2);
    a3_3=qcom_dot8_acc(w.x,x3.x,a3_3); a3_3=qcom_dot8_acc(w.y,x3.y,a3_3); a3_3=qcom_dot8_acc(w.z,x3.z,a3_3); a3_3=qcom_dot8_acc(w.w,x3.w,a3_3);
    a3_4=qcom_dot8_acc(w.x,x4.x,a3_4); a3_4=qcom_dot8_acc(w.y,x4.y,a3_4); a3_4=qcom_dot8_acc(w.z,x4.z,a3_4); a3_4=qcom_dot8_acc(w.w,x4.w,a3_4);
    a3_5=qcom_dot8_acc(w.x,x5.x,a3_5); a3_5=qcom_dot8_acc(w.y,x5.y,a3_5); a3_5=qcom_dot8_acc(w.z,x5.z,a3_5); a3_5=qcom_dot8_acc(w.w,x5.w,a3_5);
    a3_6=qcom_dot8_acc(w.x,x6.x,a3_6); a3_6=qcom_dot8_acc(w.y,x6.y,a3_6); a3_6=qcom_dot8_acc(w.z,x6.z,a3_6); a3_6=qcom_dot8_acc(w.w,x6.w,a3_6);
    a3_7=qcom_dot8_acc(w.x,x7.x,a3_7); a3_7=qcom_dot8_acc(w.y,x7.y,a3_7); a3_7=qcom_dot8_acc(w.z,x7.z,a3_7); a3_7=qcom_dot8_acc(w.w,x7.w,a3_7);
  }
  { uint4 w=W[c*M+4*MR+t];
    a4_0=qcom_dot8_acc(w.x,x0.x,a4_0); a4_0=qcom_dot8_acc(w.y,x0.y,a4_0); a4_0=qcom_dot8_acc(w.z,x0.z,a4_0); a4_0=qcom_dot8_acc(w.w,x0.w,a4_0);
    a4_1=qcom_dot8_acc(w.x,x1.x,a4_1); a4_1=qcom_dot8_acc(w.y,x1.y,a4_1); a4_1=qcom_dot8_acc(w.z,x1.z,a4_1); a4_1=qcom_dot8_acc(w.w,x1.w,a4_1);
    a4_2=qcom_dot8_acc(w.x,x2.x,a4_2); a4_2=qcom_dot8_acc(w.y,x2.y,a4_2); a4_2=qcom_dot8_acc(w.z,x2.z,a4_2); a4_2=qcom_dot8_acc(w.w,x2.w,a4_2);
    a4_3=qcom_dot8_acc(w.x,x3.x,a4_3); a4_3=qcom_dot8_acc(w.y,x3.y,a4_3); a4_3=qcom_dot8_acc(w.z,x3.z,a4_3); a4_3=qcom_dot8_acc(w.w,x3.w,a4_3);
    a4_4=qcom_dot8_acc(w.x,x4.x,a4_4); a4_4=qcom_dot8_acc(w.y,x4.y,a4_4); a4_4=qcom_dot8_acc(w.z,x4.z,a4_4); a4_4=qcom_dot8_acc(w.w,x4.w,a4_4);
    a4_5=qcom_dot8_acc(w.x,x5.x,a4_5); a4_5=qcom_dot8_acc(w.y,x5.y,a4_5); a4_5=qcom_dot8_acc(w.z,x5.z,a4_5); a4_5=qcom_dot8_acc(w.w,x5.w,a4_5);
    a4_6=qcom_dot8_acc(w.x,x6.x,a4_6); a4_6=qcom_dot8_acc(w.y,x6.y,a4_6); a4_6=qcom_dot8_acc(w.z,x6.z,a4_6); a4_6=qcom_dot8_acc(w.w,x6.w,a4_6);
    a4_7=qcom_dot8_acc(w.x,x7.x,a4_7); a4_7=qcom_dot8_acc(w.y,x7.y,a4_7); a4_7=qcom_dot8_acc(w.z,x7.z,a4_7); a4_7=qcom_dot8_acc(w.w,x7.w,a4_7);
  }
  { uint4 w=W[c*M+5*MR+t];
    a5_0=qcom_dot8_acc(w.x,x0.x,a5_0); a5_0=qcom_dot8_acc(w.y,x0.y,a5_0); a5_0=qcom_dot8_acc(w.z,x0.z,a5_0); a5_0=qcom_dot8_acc(w.w,x0.w,a5_0);
    a5_1=qcom_dot8_acc(w.x,x1.x,a5_1); a5_1=qcom_dot8_acc(w.y,x1.y,a5_1); a5_1=qcom_dot8_acc(w.z,x1.z,a5_1); a5_1=qcom_dot8_acc(w.w,x1.w,a5_1);
    a5_2=qcom_dot8_acc(w.x,x2.x,a5_2); a5_2=qcom_dot8_acc(w.y,x2.y,a5_2); a5_2=qcom_dot8_acc(w.z,x2.z,a5_2); a5_2=qcom_dot8_acc(w.w,x2.w,a5_2);
    a5_3=qcom_dot8_acc(w.x,x3.x,a5_3); a5_3=qcom_dot8_acc(w.y,x3.y,a5_3); a5_3=qcom_dot8_acc(w.z,x3.z,a5_3); a5_3=qcom_dot8_acc(w.w,x3.w,a5_3);
    a5_4=qcom_dot8_acc(w.x,x4.x,a5_4); a5_4=qcom_dot8_acc(w.y,x4.y,a5_4); a5_4=qcom_dot8_acc(w.z,x4.z,a5_4); a5_4=qcom_dot8_acc(w.w,x4.w,a5_4);
    a5_5=qcom_dot8_acc(w.x,x5.x,a5_5); a5_5=qcom_dot8_acc(w.y,x5.y,a5_5); a5_5=qcom_dot8_acc(w.z,x5.z,a5_5); a5_5=qcom_dot8_acc(w.w,x5.w,a5_5);
    a5_6=qcom_dot8_acc(w.x,x6.x,a5_6); a5_6=qcom_dot8_acc(w.y,x6.y,a5_6); a5_6=qcom_dot8_acc(w.z,x6.z,a5_6); a5_6=qcom_dot8_acc(w.w,x6.w,a5_6);
    a5_7=qcom_dot8_acc(w.x,x7.x,a5_7); a5_7=qcom_dot8_acc(w.y,x7.y,a5_7); a5_7=qcom_dot8_acc(w.z,x7.z,a5_7); a5_7=qcom_dot8_acc(w.w,x7.w,a5_7);
  }
  { uint4 w=W[c*M+6*MR+t];
    a6_0=qcom_dot8_acc(w.x,x0.x,a6_0); a6_0=qcom_dot8_acc(w.y,x0.y,a6_0); a6_0=qcom_dot8_acc(w.z,x0.z,a6_0); a6_0=qcom_dot8_acc(w.w,x0.w,a6_0);
    a6_1=qcom_dot8_acc(w.x,x1.x,a6_1); a6_1=qcom_dot8_acc(w.y,x1.y,a6_1); a6_1=qcom_dot8_acc(w.z,x1.z,a6_1); a6_1=qcom_dot8_acc(w.w,x1.w,a6_1);
    a6_2=qcom_dot8_acc(w.x,x2.x,a6_2); a6_2=qcom_dot8_acc(w.y,x2.y,a6_2); a6_2=qcom_dot8_acc(w.z,x2.z,a6_2); a6_2=qcom_dot8_acc(w.w,x2.w,a6_2);
    a6_3=qcom_dot8_acc(w.x,x3.x,a6_3); a6_3=qcom_dot8_acc(w.y,x3.y,a6_3); a6_3=qcom_dot8_acc(w.z,x3.z,a6_3); a6_3=qcom_dot8_acc(w.w,x3.w,a6_3);
    a6_4=qcom_dot8_acc(w.x,x4.x,a6_4); a6_4=qcom_dot8_acc(w.y,x4.y,a6_4); a6_4=qcom_dot8_acc(w.z,x4.z,a6_4); a6_4=qcom_dot8_acc(w.w,x4.w,a6_4);
    a6_5=qcom_dot8_acc(w.x,x5.x,a6_5); a6_5=qcom_dot8_acc(w.y,x5.y,a6_5); a6_5=qcom_dot8_acc(w.z,x5.z,a6_5); a6_5=qcom_dot8_acc(w.w,x5.w,a6_5);
    a6_6=qcom_dot8_acc(w.x,x6.x,a6_6); a6_6=qcom_dot8_acc(w.y,x6.y,a6_6); a6_6=qcom_dot8_acc(w.z,x6.z,a6_6); a6_6=qcom_dot8_acc(w.w,x6.w,a6_6);
    a6_7=qcom_dot8_acc(w.x,x7.x,a6_7); a6_7=qcom_dot8_acc(w.y,x7.y,a6_7); a6_7=qcom_dot8_acc(w.z,x7.z,a6_7); a6_7=qcom_dot8_acc(w.w,x7.w,a6_7);
  }
  { uint4 w=W[c*M+7*MR+t];
    a7_0=qcom_dot8_acc(w.x,x0.x,a7_0); a7_0=qcom_dot8_acc(w.y,x0.y,a7_0); a7_0=qcom_dot8_acc(w.z,x0.z,a7_0); a7_0=qcom_dot8_acc(w.w,x0.w,a7_0);
    a7_1=qcom_dot8_acc(w.x,x1.x,a7_1); a7_1=qcom_dot8_acc(w.y,x1.y,a7_1); a7_1=qcom_dot8_acc(w.z,x1.z,a7_1); a7_1=qcom_dot8_acc(w.w,x1.w,a7_1);
    a7_2=qcom_dot8_acc(w.x,x2.x,a7_2); a7_2=qcom_dot8_acc(w.y,x2.y,a7_2); a7_2=qcom_dot8_acc(w.z,x2.z,a7_2); a7_2=qcom_dot8_acc(w.w,x2.w,a7_2);
    a7_3=qcom_dot8_acc(w.x,x3.x,a7_3); a7_3=qcom_dot8_acc(w.y,x3.y,a7_3); a7_3=qcom_dot8_acc(w.z,x3.z,a7_3); a7_3=qcom_dot8_acc(w.w,x3.w,a7_3);
    a7_4=qcom_dot8_acc(w.x,x4.x,a7_4); a7_4=qcom_dot8_acc(w.y,x4.y,a7_4); a7_4=qcom_dot8_acc(w.z,x4.z,a7_4); a7_4=qcom_dot8_acc(w.w,x4.w,a7_4);
    a7_5=qcom_dot8_acc(w.x,x5.x,a7_5); a7_5=qcom_dot8_acc(w.y,x5.y,a7_5); a7_5=qcom_dot8_acc(w.z,x5.z,a7_5); a7_5=qcom_dot8_acc(w.w,x5.w,a7_5);
    a7_6=qcom_dot8_acc(w.x,x6.x,a7_6); a7_6=qcom_dot8_acc(w.y,x6.y,a7_6); a7_6=qcom_dot8_acc(w.z,x6.z,a7_6); a7_6=qcom_dot8_acc(w.w,x6.w,a7_6);
    a7_7=qcom_dot8_acc(w.x,x7.x,a7_7); a7_7=qcom_dot8_acc(w.y,x7.y,a7_7); a7_7=qcom_dot8_acc(w.z,x7.z,a7_7); a7_7=qcom_dot8_acc(w.w,x7.w,a7_7);
  }
 }
 { float2 sw=SW[0*MR+t];
   Y[0*M+0*MR+t]=sw.x*XS[0]*(float)(a0_0-128*(int)sw.y);
   Y[1*M+0*MR+t]=sw.x*XS[1]*(float)(a0_1-128*(int)sw.y);
   Y[2*M+0*MR+t]=sw.x*XS[2]*(float)(a0_2-128*(int)sw.y);
   Y[3*M+0*MR+t]=sw.x*XS[3]*(float)(a0_3-128*(int)sw.y);
   Y[4*M+0*MR+t]=sw.x*XS[4]*(float)(a0_4-128*(int)sw.y);
   Y[5*M+0*MR+t]=sw.x*XS[5]*(float)(a0_5-128*(int)sw.y);
   Y[6*M+0*MR+t]=sw.x*XS[6]*(float)(a0_6-128*(int)sw.y);
   Y[7*M+0*MR+t]=sw.x*XS[7]*(float)(a0_7-128*(int)sw.y);
 }
 { float2 sw=SW[1*MR+t];
   Y[0*M+1*MR+t]=sw.x*XS[0]*(float)(a1_0-128*(int)sw.y);
   Y[1*M+1*MR+t]=sw.x*XS[1]*(float)(a1_1-128*(int)sw.y);
   Y[2*M+1*MR+t]=sw.x*XS[2]*(float)(a1_2-128*(int)sw.y);
   Y[3*M+1*MR+t]=sw.x*XS[3]*(float)(a1_3-128*(int)sw.y);
   Y[4*M+1*MR+t]=sw.x*XS[4]*(float)(a1_4-128*(int)sw.y);
   Y[5*M+1*MR+t]=sw.x*XS[5]*(float)(a1_5-128*(int)sw.y);
   Y[6*M+1*MR+t]=sw.x*XS[6]*(float)(a1_6-128*(int)sw.y);
   Y[7*M+1*MR+t]=sw.x*XS[7]*(float)(a1_7-128*(int)sw.y);
 }
 { float2 sw=SW[2*MR+t];
   Y[0*M+2*MR+t]=sw.x*XS[0]*(float)(a2_0-128*(int)sw.y);
   Y[1*M+2*MR+t]=sw.x*XS[1]*(float)(a2_1-128*(int)sw.y);
   Y[2*M+2*MR+t]=sw.x*XS[2]*(float)(a2_2-128*(int)sw.y);
   Y[3*M+2*MR+t]=sw.x*XS[3]*(float)(a2_3-128*(int)sw.y);
   Y[4*M+2*MR+t]=sw.x*XS[4]*(float)(a2_4-128*(int)sw.y);
   Y[5*M+2*MR+t]=sw.x*XS[5]*(float)(a2_5-128*(int)sw.y);
   Y[6*M+2*MR+t]=sw.x*XS[6]*(float)(a2_6-128*(int)sw.y);
   Y[7*M+2*MR+t]=sw.x*XS[7]*(float)(a2_7-128*(int)sw.y);
 }
 { float2 sw=SW[3*MR+t];
   Y[0*M+3*MR+t]=sw.x*XS[0]*(float)(a3_0-128*(int)sw.y);
   Y[1*M+3*MR+t]=sw.x*XS[1]*(float)(a3_1-128*(int)sw.y);
   Y[2*M+3*MR+t]=sw.x*XS[2]*(float)(a3_2-128*(int)sw.y);
   Y[3*M+3*MR+t]=sw.x*XS[3]*(float)(a3_3-128*(int)sw.y);
   Y[4*M+3*MR+t]=sw.x*XS[4]*(float)(a3_4-128*(int)sw.y);
   Y[5*M+3*MR+t]=sw.x*XS[5]*(float)(a3_5-128*(int)sw.y);
   Y[6*M+3*MR+t]=sw.x*XS[6]*(float)(a3_6-128*(int)sw.y);
   Y[7*M+3*MR+t]=sw.x*XS[7]*(float)(a3_7-128*(int)sw.y);
 }
 { float2 sw=SW[4*MR+t];
   Y[0*M+4*MR+t]=sw.x*XS[0]*(float)(a4_0-128*(int)sw.y);
   Y[1*M+4*MR+t]=sw.x*XS[1]*(float)(a4_1-128*(int)sw.y);
   Y[2*M+4*MR+t]=sw.x*XS[2]*(float)(a4_2-128*(int)sw.y);
   Y[3*M+4*MR+t]=sw.x*XS[3]*(float)(a4_3-128*(int)sw.y);
   Y[4*M+4*MR+t]=sw.x*XS[4]*(float)(a4_4-128*(int)sw.y);
   Y[5*M+4*MR+t]=sw.x*XS[5]*(float)(a4_5-128*(int)sw.y);
   Y[6*M+4*MR+t]=sw.x*XS[6]*(float)(a4_6-128*(int)sw.y);
   Y[7*M+4*MR+t]=sw.x*XS[7]*(float)(a4_7-128*(int)sw.y);
 }
 { float2 sw=SW[5*MR+t];
   Y[0*M+5*MR+t]=sw.x*XS[0]*(float)(a5_0-128*(int)sw.y);
   Y[1*M+5*MR+t]=sw.x*XS[1]*(float)(a5_1-128*(int)sw.y);
   Y[2*M+5*MR+t]=sw.x*XS[2]*(float)(a5_2-128*(int)sw.y);
   Y[3*M+5*MR+t]=sw.x*XS[3]*(float)(a5_3-128*(int)sw.y);
   Y[4*M+5*MR+t]=sw.x*XS[4]*(float)(a5_4-128*(int)sw.y);
   Y[5*M+5*MR+t]=sw.x*XS[5]*(float)(a5_5-128*(int)sw.y);
   Y[6*M+5*MR+t]=sw.x*XS[6]*(float)(a5_6-128*(int)sw.y);
   Y[7*M+5*MR+t]=sw.x*XS[7]*(float)(a5_7-128*(int)sw.y);
 }
 { float2 sw=SW[6*MR+t];
   Y[0*M+6*MR+t]=sw.x*XS[0]*(float)(a6_0-128*(int)sw.y);
   Y[1*M+6*MR+t]=sw.x*XS[1]*(float)(a6_1-128*(int)sw.y);
   Y[2*M+6*MR+t]=sw.x*XS[2]*(float)(a6_2-128*(int)sw.y);
   Y[3*M+6*MR+t]=sw.x*XS[3]*(float)(a6_3-128*(int)sw.y);
   Y[4*M+6*MR+t]=sw.x*XS[4]*(float)(a6_4-128*(int)sw.y);
   Y[5*M+6*MR+t]=sw.x*XS[5]*(float)(a6_5-128*(int)sw.y);
   Y[6*M+6*MR+t]=sw.x*XS[6]*(float)(a6_6-128*(int)sw.y);
   Y[7*M+6*MR+t]=sw.x*XS[7]*(float)(a6_7-128*(int)sw.y);
 }
 { float2 sw=SW[7*MR+t];
   Y[0*M+7*MR+t]=sw.x*XS[0]*(float)(a7_0-128*(int)sw.y);
   Y[1*M+7*MR+t]=sw.x*XS[1]*(float)(a7_1-128*(int)sw.y);
   Y[2*M+7*MR+t]=sw.x*XS[2]*(float)(a7_2-128*(int)sw.y);
   Y[3*M+7*MR+t]=sw.x*XS[3]*(float)(a7_3-128*(int)sw.y);
   Y[4*M+7*MR+t]=sw.x*XS[4]*(float)(a7_4-128*(int)sw.y);
   Y[5*M+7*MR+t]=sw.x*XS[5]*(float)(a7_5-128*(int)sw.y);
   Y[6*M+7*MR+t]=sw.x*XS[6]*(float)(a7_6-128*(int)sw.y);
   Y[7*M+7*MR+t]=sw.x*XS[7]*(float)(a7_7-128*(int)sw.y);
 }
}
__kernel void empty(__global float* y){}
__kernel void stream(__global const uint4* restrict W, __global uint* restrict Y, int C){ const int t=get_global_id(0),T=get_global_size(0); uint4 s=(uint4)0; for(int c=0;c<C;c++) s^=W[c*T+t]; Y[t]=s.x^s.y^s.z^s.w; }
