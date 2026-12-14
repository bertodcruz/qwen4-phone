#pragma OPENCL EXTENSION cl_qcom_dot_product8 : enable
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#define MR (M/4)
#define NGR (N/8)
__kernel __attribute__((reqd_work_group_size(WGS,1,1))) void gemm(__global const uint4* restrict W, __global const uint4* restrict X, __global const float2* restrict SW, __global float* restrict Y, __global const float* restrict XS){
 const int ng=get_global_id(0)%NGR, t=get_global_id(0)/NGR; X+=ng*8*(K/16); XS+=ng*8; Y+=ng*8*M;
 float f0_0=0.f,f0_1=0.f,f0_2=0.f,f0_3=0.f,f0_4=0.f,f0_5=0.f,f0_6=0.f,f0_7=0.f;
 float f1_0=0.f,f1_1=0.f,f1_2=0.f,f1_3=0.f,f1_4=0.f,f1_5=0.f,f1_6=0.f,f1_7=0.f;
 float f2_0=0.f,f2_1=0.f,f2_2=0.f,f2_3=0.f,f2_4=0.f,f2_5=0.f,f2_6=0.f,f2_7=0.f;
 float f3_0=0.f,f3_1=0.f,f3_2=0.f,f3_3=0.f,f3_4=0.f,f3_5=0.f,f3_6=0.f,f3_7=0.f;
 for(int b=0;b<K/32;b++){
  int a0_0=0,a0_1=0,a0_2=0,a0_3=0,a0_4=0,a0_5=0,a0_6=0,a0_7=0; int a1_0=0,a1_1=0,a1_2=0,a1_3=0,a1_4=0,a1_5=0,a1_6=0,a1_7=0; int a2_0=0,a2_1=0,a2_2=0,a2_3=0,a2_4=0,a2_5=0,a2_6=0,a2_7=0; int a3_0=0,a3_1=0,a3_2=0,a3_3=0,a3_4=0,a3_5=0,a3_6=0,a3_7=0;
  {
   const uint4 x0=X[0*(K/16)+2*b+0]^(uint4)(0x80808080u);
   const uint4 x1=X[1*(K/16)+2*b+0]^(uint4)(0x80808080u);
   const uint4 x2=X[2*(K/16)+2*b+0]^(uint4)(0x80808080u);
   const uint4 x3=X[3*(K/16)+2*b+0]^(uint4)(0x80808080u);
   const uint4 x4=X[4*(K/16)+2*b+0]^(uint4)(0x80808080u);
   const uint4 x5=X[5*(K/16)+2*b+0]^(uint4)(0x80808080u);
   const uint4 x6=X[6*(K/16)+2*b+0]^(uint4)(0x80808080u);
   const uint4 x7=X[7*(K/16)+2*b+0]^(uint4)(0x80808080u);
   { const uint4 w=W[(2*b+0)*M+0*MR+t];
     a0_0=qcom_dot8_acc(w.x,x0.x,a0_0); a0_0=qcom_dot8_acc(w.y,x0.y,a0_0); a0_0=qcom_dot8_acc(w.z,x0.z,a0_0); a0_0=qcom_dot8_acc(w.w,x0.w,a0_0);
     a0_1=qcom_dot8_acc(w.x,x1.x,a0_1); a0_1=qcom_dot8_acc(w.y,x1.y,a0_1); a0_1=qcom_dot8_acc(w.z,x1.z,a0_1); a0_1=qcom_dot8_acc(w.w,x1.w,a0_1);
     a0_2=qcom_dot8_acc(w.x,x2.x,a0_2); a0_2=qcom_dot8_acc(w.y,x2.y,a0_2); a0_2=qcom_dot8_acc(w.z,x2.z,a0_2); a0_2=qcom_dot8_acc(w.w,x2.w,a0_2);
     a0_3=qcom_dot8_acc(w.x,x3.x,a0_3); a0_3=qcom_dot8_acc(w.y,x3.y,a0_3); a0_3=qcom_dot8_acc(w.z,x3.z,a0_3); a0_3=qcom_dot8_acc(w.w,x3.w,a0_3);
     a0_4=qcom_dot8_acc(w.x,x4.x,a0_4); a0_4=qcom_dot8_acc(w.y,x4.y,a0_4); a0_4=qcom_dot8_acc(w.z,x4.z,a0_4); a0_4=qcom_dot8_acc(w.w,x4.w,a0_4);
     a0_5=qcom_dot8_acc(w.x,x5.x,a0_5); a0_5=qcom_dot8_acc(w.y,x5.y,a0_5); a0_5=qcom_dot8_acc(w.z,x5.z,a0_5); a0_5=qcom_dot8_acc(w.w,x5.w,a0_5);
     a0_6=qcom_dot8_acc(w.x,x6.x,a0_6); a0_6=qcom_dot8_acc(w.y,x6.y,a0_6); a0_6=qcom_dot8_acc(w.z,x6.z,a0_6); a0_6=qcom_dot8_acc(w.w,x6.w,a0_6);
     a0_7=qcom_dot8_acc(w.x,x7.x,a0_7); a0_7=qcom_dot8_acc(w.y,x7.y,a0_7); a0_7=qcom_dot8_acc(w.z,x7.z,a0_7); a0_7=qcom_dot8_acc(w.w,x7.w,a0_7);
   }
   { const uint4 w=W[(2*b+0)*M+1*MR+t];
     a1_0=qcom_dot8_acc(w.x,x0.x,a1_0); a1_0=qcom_dot8_acc(w.y,x0.y,a1_0); a1_0=qcom_dot8_acc(w.z,x0.z,a1_0); a1_0=qcom_dot8_acc(w.w,x0.w,a1_0);
     a1_1=qcom_dot8_acc(w.x,x1.x,a1_1); a1_1=qcom_dot8_acc(w.y,x1.y,a1_1); a1_1=qcom_dot8_acc(w.z,x1.z,a1_1); a1_1=qcom_dot8_acc(w.w,x1.w,a1_1);
     a1_2=qcom_dot8_acc(w.x,x2.x,a1_2); a1_2=qcom_dot8_acc(w.y,x2.y,a1_2); a1_2=qcom_dot8_acc(w.z,x2.z,a1_2); a1_2=qcom_dot8_acc(w.w,x2.w,a1_2);
     a1_3=qcom_dot8_acc(w.x,x3.x,a1_3); a1_3=qcom_dot8_acc(w.y,x3.y,a1_3); a1_3=qcom_dot8_acc(w.z,x3.z,a1_3); a1_3=qcom_dot8_acc(w.w,x3.w,a1_3);
     a1_4=qcom_dot8_acc(w.x,x4.x,a1_4); a1_4=qcom_dot8_acc(w.y,x4.y,a1_4); a1_4=qcom_dot8_acc(w.z,x4.z,a1_4); a1_4=qcom_dot8_acc(w.w,x4.w,a1_4);
     a1_5=qcom_dot8_acc(w.x,x5.x,a1_5); a1_5=qcom_dot8_acc(w.y,x5.y,a1_5); a1_5=qcom_dot8_acc(w.z,x5.z,a1_5); a1_5=qcom_dot8_acc(w.w,x5.w,a1_5);
     a1_6=qcom_dot8_acc(w.x,x6.x,a1_6); a1_6=qcom_dot8_acc(w.y,x6.y,a1_6); a1_6=qcom_dot8_acc(w.z,x6.z,a1_6); a1_6=qcom_dot8_acc(w.w,x6.w,a1_6);
     a1_7=qcom_dot8_acc(w.x,x7.x,a1_7); a1_7=qcom_dot8_acc(w.y,x7.y,a1_7); a1_7=qcom_dot8_acc(w.z,x7.z,a1_7); a1_7=qcom_dot8_acc(w.w,x7.w,a1_7);
   }
   { const uint4 w=W[(2*b+0)*M+2*MR+t];
     a2_0=qcom_dot8_acc(w.x,x0.x,a2_0); a2_0=qcom_dot8_acc(w.y,x0.y,a2_0); a2_0=qcom_dot8_acc(w.z,x0.z,a2_0); a2_0=qcom_dot8_acc(w.w,x0.w,a2_0);
     a2_1=qcom_dot8_acc(w.x,x1.x,a2_1); a2_1=qcom_dot8_acc(w.y,x1.y,a2_1); a2_1=qcom_dot8_acc(w.z,x1.z,a2_1); a2_1=qcom_dot8_acc(w.w,x1.w,a2_1);
     a2_2=qcom_dot8_acc(w.x,x2.x,a2_2); a2_2=qcom_dot8_acc(w.y,x2.y,a2_2); a2_2=qcom_dot8_acc(w.z,x2.z,a2_2); a2_2=qcom_dot8_acc(w.w,x2.w,a2_2);
     a2_3=qcom_dot8_acc(w.x,x3.x,a2_3); a2_3=qcom_dot8_acc(w.y,x3.y,a2_3); a2_3=qcom_dot8_acc(w.z,x3.z,a2_3); a2_3=qcom_dot8_acc(w.w,x3.w,a2_3);
     a2_4=qcom_dot8_acc(w.x,x4.x,a2_4); a2_4=qcom_dot8_acc(w.y,x4.y,a2_4); a2_4=qcom_dot8_acc(w.z,x4.z,a2_4); a2_4=qcom_dot8_acc(w.w,x4.w,a2_4);
     a2_5=qcom_dot8_acc(w.x,x5.x,a2_5); a2_5=qcom_dot8_acc(w.y,x5.y,a2_5); a2_5=qcom_dot8_acc(w.z,x5.z,a2_5); a2_5=qcom_dot8_acc(w.w,x5.w,a2_5);
     a2_6=qcom_dot8_acc(w.x,x6.x,a2_6); a2_6=qcom_dot8_acc(w.y,x6.y,a2_6); a2_6=qcom_dot8_acc(w.z,x6.z,a2_6); a2_6=qcom_dot8_acc(w.w,x6.w,a2_6);
     a2_7=qcom_dot8_acc(w.x,x7.x,a2_7); a2_7=qcom_dot8_acc(w.y,x7.y,a2_7); a2_7=qcom_dot8_acc(w.z,x7.z,a2_7); a2_7=qcom_dot8_acc(w.w,x7.w,a2_7);
   }
   { const uint4 w=W[(2*b+0)*M+3*MR+t];
     a3_0=qcom_dot8_acc(w.x,x0.x,a3_0); a3_0=qcom_dot8_acc(w.y,x0.y,a3_0); a3_0=qcom_dot8_acc(w.z,x0.z,a3_0); a3_0=qcom_dot8_acc(w.w,x0.w,a3_0);
     a3_1=qcom_dot8_acc(w.x,x1.x,a3_1); a3_1=qcom_dot8_acc(w.y,x1.y,a3_1); a3_1=qcom_dot8_acc(w.z,x1.z,a3_1); a3_1=qcom_dot8_acc(w.w,x1.w,a3_1);
     a3_2=qcom_dot8_acc(w.x,x2.x,a3_2); a3_2=qcom_dot8_acc(w.y,x2.y,a3_2); a3_2=qcom_dot8_acc(w.z,x2.z,a3_2); a3_2=qcom_dot8_acc(w.w,x2.w,a3_2);
     a3_3=qcom_dot8_acc(w.x,x3.x,a3_3); a3_3=qcom_dot8_acc(w.y,x3.y,a3_3); a3_3=qcom_dot8_acc(w.z,x3.z,a3_3); a3_3=qcom_dot8_acc(w.w,x3.w,a3_3);
     a3_4=qcom_dot8_acc(w.x,x4.x,a3_4); a3_4=qcom_dot8_acc(w.y,x4.y,a3_4); a3_4=qcom_dot8_acc(w.z,x4.z,a3_4); a3_4=qcom_dot8_acc(w.w,x4.w,a3_4);
     a3_5=qcom_dot8_acc(w.x,x5.x,a3_5); a3_5=qcom_dot8_acc(w.y,x5.y,a3_5); a3_5=qcom_dot8_acc(w.z,x5.z,a3_5); a3_5=qcom_dot8_acc(w.w,x5.w,a3_5);
     a3_6=qcom_dot8_acc(w.x,x6.x,a3_6); a3_6=qcom_dot8_acc(w.y,x6.y,a3_6); a3_6=qcom_dot8_acc(w.z,x6.z,a3_6); a3_6=qcom_dot8_acc(w.w,x6.w,a3_6);
     a3_7=qcom_dot8_acc(w.x,x7.x,a3_7); a3_7=qcom_dot8_acc(w.y,x7.y,a3_7); a3_7=qcom_dot8_acc(w.z,x7.z,a3_7); a3_7=qcom_dot8_acc(w.w,x7.w,a3_7);
   }
  }
  {
   const uint4 x0=X[0*(K/16)+2*b+1]^(uint4)(0x80808080u);
   const uint4 x1=X[1*(K/16)+2*b+1]^(uint4)(0x80808080u);
   const uint4 x2=X[2*(K/16)+2*b+1]^(uint4)(0x80808080u);
   const uint4 x3=X[3*(K/16)+2*b+1]^(uint4)(0x80808080u);
   const uint4 x4=X[4*(K/16)+2*b+1]^(uint4)(0x80808080u);
   const uint4 x5=X[5*(K/16)+2*b+1]^(uint4)(0x80808080u);
   const uint4 x6=X[6*(K/16)+2*b+1]^(uint4)(0x80808080u);
   const uint4 x7=X[7*(K/16)+2*b+1]^(uint4)(0x80808080u);
   { const uint4 w=W[(2*b+1)*M+0*MR+t];
     a0_0=qcom_dot8_acc(w.x,x0.x,a0_0); a0_0=qcom_dot8_acc(w.y,x0.y,a0_0); a0_0=qcom_dot8_acc(w.z,x0.z,a0_0); a0_0=qcom_dot8_acc(w.w,x0.w,a0_0);
     a0_1=qcom_dot8_acc(w.x,x1.x,a0_1); a0_1=qcom_dot8_acc(w.y,x1.y,a0_1); a0_1=qcom_dot8_acc(w.z,x1.z,a0_1); a0_1=qcom_dot8_acc(w.w,x1.w,a0_1);
     a0_2=qcom_dot8_acc(w.x,x2.x,a0_2); a0_2=qcom_dot8_acc(w.y,x2.y,a0_2); a0_2=qcom_dot8_acc(w.z,x2.z,a0_2); a0_2=qcom_dot8_acc(w.w,x2.w,a0_2);
     a0_3=qcom_dot8_acc(w.x,x3.x,a0_3); a0_3=qcom_dot8_acc(w.y,x3.y,a0_3); a0_3=qcom_dot8_acc(w.z,x3.z,a0_3); a0_3=qcom_dot8_acc(w.w,x3.w,a0_3);
     a0_4=qcom_dot8_acc(w.x,x4.x,a0_4); a0_4=qcom_dot8_acc(w.y,x4.y,a0_4); a0_4=qcom_dot8_acc(w.z,x4.z,a0_4); a0_4=qcom_dot8_acc(w.w,x4.w,a0_4);
     a0_5=qcom_dot8_acc(w.x,x5.x,a0_5); a0_5=qcom_dot8_acc(w.y,x5.y,a0_5); a0_5=qcom_dot8_acc(w.z,x5.z,a0_5); a0_5=qcom_dot8_acc(w.w,x5.w,a0_5);
     a0_6=qcom_dot8_acc(w.x,x6.x,a0_6); a0_6=qcom_dot8_acc(w.y,x6.y,a0_6); a0_6=qcom_dot8_acc(w.z,x6.z,a0_6); a0_6=qcom_dot8_acc(w.w,x6.w,a0_6);
     a0_7=qcom_dot8_acc(w.x,x7.x,a0_7); a0_7=qcom_dot8_acc(w.y,x7.y,a0_7); a0_7=qcom_dot8_acc(w.z,x7.z,a0_7); a0_7=qcom_dot8_acc(w.w,x7.w,a0_7);
   }
   { const uint4 w=W[(2*b+1)*M+1*MR+t];
     a1_0=qcom_dot8_acc(w.x,x0.x,a1_0); a1_0=qcom_dot8_acc(w.y,x0.y,a1_0); a1_0=qcom_dot8_acc(w.z,x0.z,a1_0); a1_0=qcom_dot8_acc(w.w,x0.w,a1_0);
     a1_1=qcom_dot8_acc(w.x,x1.x,a1_1); a1_1=qcom_dot8_acc(w.y,x1.y,a1_1); a1_1=qcom_dot8_acc(w.z,x1.z,a1_1); a1_1=qcom_dot8_acc(w.w,x1.w,a1_1);
     a1_2=qcom_dot8_acc(w.x,x2.x,a1_2); a1_2=qcom_dot8_acc(w.y,x2.y,a1_2); a1_2=qcom_dot8_acc(w.z,x2.z,a1_2); a1_2=qcom_dot8_acc(w.w,x2.w,a1_2);
     a1_3=qcom_dot8_acc(w.x,x3.x,a1_3); a1_3=qcom_dot8_acc(w.y,x3.y,a1_3); a1_3=qcom_dot8_acc(w.z,x3.z,a1_3); a1_3=qcom_dot8_acc(w.w,x3.w,a1_3);
     a1_4=qcom_dot8_acc(w.x,x4.x,a1_4); a1_4=qcom_dot8_acc(w.y,x4.y,a1_4); a1_4=qcom_dot8_acc(w.z,x4.z,a1_4); a1_4=qcom_dot8_acc(w.w,x4.w,a1_4);
     a1_5=qcom_dot8_acc(w.x,x5.x,a1_5); a1_5=qcom_dot8_acc(w.y,x5.y,a1_5); a1_5=qcom_dot8_acc(w.z,x5.z,a1_5); a1_5=qcom_dot8_acc(w.w,x5.w,a1_5);
     a1_6=qcom_dot8_acc(w.x,x6.x,a1_6); a1_6=qcom_dot8_acc(w.y,x6.y,a1_6); a1_6=qcom_dot8_acc(w.z,x6.z,a1_6); a1_6=qcom_dot8_acc(w.w,x6.w,a1_6);
     a1_7=qcom_dot8_acc(w.x,x7.x,a1_7); a1_7=qcom_dot8_acc(w.y,x7.y,a1_7); a1_7=qcom_dot8_acc(w.z,x7.z,a1_7); a1_7=qcom_dot8_acc(w.w,x7.w,a1_7);
   }
   { const uint4 w=W[(2*b+1)*M+2*MR+t];
     a2_0=qcom_dot8_acc(w.x,x0.x,a2_0); a2_0=qcom_dot8_acc(w.y,x0.y,a2_0); a2_0=qcom_dot8_acc(w.z,x0.z,a2_0); a2_0=qcom_dot8_acc(w.w,x0.w,a2_0);
     a2_1=qcom_dot8_acc(w.x,x1.x,a2_1); a2_1=qcom_dot8_acc(w.y,x1.y,a2_1); a2_1=qcom_dot8_acc(w.z,x1.z,a2_1); a2_1=qcom_dot8_acc(w.w,x1.w,a2_1);
     a2_2=qcom_dot8_acc(w.x,x2.x,a2_2); a2_2=qcom_dot8_acc(w.y,x2.y,a2_2); a2_2=qcom_dot8_acc(w.z,x2.z,a2_2); a2_2=qcom_dot8_acc(w.w,x2.w,a2_2);
     a2_3=qcom_dot8_acc(w.x,x3.x,a2_3); a2_3=qcom_dot8_acc(w.y,x3.y,a2_3); a2_3=qcom_dot8_acc(w.z,x3.z,a2_3); a2_3=qcom_dot8_acc(w.w,x3.w,a2_3);
     a2_4=qcom_dot8_acc(w.x,x4.x,a2_4); a2_4=qcom_dot8_acc(w.y,x4.y,a2_4); a2_4=qcom_dot8_acc(w.z,x4.z,a2_4); a2_4=qcom_dot8_acc(w.w,x4.w,a2_4);
     a2_5=qcom_dot8_acc(w.x,x5.x,a2_5); a2_5=qcom_dot8_acc(w.y,x5.y,a2_5); a2_5=qcom_dot8_acc(w.z,x5.z,a2_5); a2_5=qcom_dot8_acc(w.w,x5.w,a2_5);
     a2_6=qcom_dot8_acc(w.x,x6.x,a2_6); a2_6=qcom_dot8_acc(w.y,x6.y,a2_6); a2_6=qcom_dot8_acc(w.z,x6.z,a2_6); a2_6=qcom_dot8_acc(w.w,x6.w,a2_6);
     a2_7=qcom_dot8_acc(w.x,x7.x,a2_7); a2_7=qcom_dot8_acc(w.y,x7.y,a2_7); a2_7=qcom_dot8_acc(w.z,x7.z,a2_7); a2_7=qcom_dot8_acc(w.w,x7.w,a2_7);
   }
   { const uint4 w=W[(2*b+1)*M+3*MR+t];
     a3_0=qcom_dot8_acc(w.x,x0.x,a3_0); a3_0=qcom_dot8_acc(w.y,x0.y,a3_0); a3_0=qcom_dot8_acc(w.z,x0.z,a3_0); a3_0=qcom_dot8_acc(w.w,x0.w,a3_0);
     a3_1=qcom_dot8_acc(w.x,x1.x,a3_1); a3_1=qcom_dot8_acc(w.y,x1.y,a3_1); a3_1=qcom_dot8_acc(w.z,x1.z,a3_1); a3_1=qcom_dot8_acc(w.w,x1.w,a3_1);
     a3_2=qcom_dot8_acc(w.x,x2.x,a3_2); a3_2=qcom_dot8_acc(w.y,x2.y,a3_2); a3_2=qcom_dot8_acc(w.z,x2.z,a3_2); a3_2=qcom_dot8_acc(w.w,x2.w,a3_2);
     a3_3=qcom_dot8_acc(w.x,x3.x,a3_3); a3_3=qcom_dot8_acc(w.y,x3.y,a3_3); a3_3=qcom_dot8_acc(w.z,x3.z,a3_3); a3_3=qcom_dot8_acc(w.w,x3.w,a3_3);
     a3_4=qcom_dot8_acc(w.x,x4.x,a3_4); a3_4=qcom_dot8_acc(w.y,x4.y,a3_4); a3_4=qcom_dot8_acc(w.z,x4.z,a3_4); a3_4=qcom_dot8_acc(w.w,x4.w,a3_4);
     a3_5=qcom_dot8_acc(w.x,x5.x,a3_5); a3_5=qcom_dot8_acc(w.y,x5.y,a3_5); a3_5=qcom_dot8_acc(w.z,x5.z,a3_5); a3_5=qcom_dot8_acc(w.w,x5.w,a3_5);
     a3_6=qcom_dot8_acc(w.x,x6.x,a3_6); a3_6=qcom_dot8_acc(w.y,x6.y,a3_6); a3_6=qcom_dot8_acc(w.z,x6.z,a3_6); a3_6=qcom_dot8_acc(w.w,x6.w,a3_6);
     a3_7=qcom_dot8_acc(w.x,x7.x,a3_7); a3_7=qcom_dot8_acc(w.y,x7.y,a3_7); a3_7=qcom_dot8_acc(w.z,x7.z,a3_7); a3_7=qcom_dot8_acc(w.w,x7.w,a3_7);
   }
  }
  { const float d=SW[0*MR+t].x;
   f0_0=mad((float)a0_0,d*XS[0],f0_0);
   f0_1=mad((float)a0_1,d*XS[1],f0_1);
   f0_2=mad((float)a0_2,d*XS[2],f0_2);
   f0_3=mad((float)a0_3,d*XS[3],f0_3);
   f0_4=mad((float)a0_4,d*XS[4],f0_4);
   f0_5=mad((float)a0_5,d*XS[5],f0_5);
   f0_6=mad((float)a0_6,d*XS[6],f0_6);
   f0_7=mad((float)a0_7,d*XS[7],f0_7);
  }
  { const float d=SW[1*MR+t].x;
   f1_0=mad((float)a1_0,d*XS[0],f1_0);
   f1_1=mad((float)a1_1,d*XS[1],f1_1);
   f1_2=mad((float)a1_2,d*XS[2],f1_2);
   f1_3=mad((float)a1_3,d*XS[3],f1_3);
   f1_4=mad((float)a1_4,d*XS[4],f1_4);
   f1_5=mad((float)a1_5,d*XS[5],f1_5);
   f1_6=mad((float)a1_6,d*XS[6],f1_6);
   f1_7=mad((float)a1_7,d*XS[7],f1_7);
  }
  { const float d=SW[2*MR+t].x;
   f2_0=mad((float)a2_0,d*XS[0],f2_0);
   f2_1=mad((float)a2_1,d*XS[1],f2_1);
   f2_2=mad((float)a2_2,d*XS[2],f2_2);
   f2_3=mad((float)a2_3,d*XS[3],f2_3);
   f2_4=mad((float)a2_4,d*XS[4],f2_4);
   f2_5=mad((float)a2_5,d*XS[5],f2_5);
   f2_6=mad((float)a2_6,d*XS[6],f2_6);
   f2_7=mad((float)a2_7,d*XS[7],f2_7);
  }
  { const float d=SW[3*MR+t].x;
   f3_0=mad((float)a3_0,d*XS[0],f3_0);
   f3_1=mad((float)a3_1,d*XS[1],f3_1);
   f3_2=mad((float)a3_2,d*XS[2],f3_2);
   f3_3=mad((float)a3_3,d*XS[3],f3_3);
   f3_4=mad((float)a3_4,d*XS[4],f3_4);
   f3_5=mad((float)a3_5,d*XS[5],f3_5);
   f3_6=mad((float)a3_6,d*XS[6],f3_6);
   f3_7=mad((float)a3_7,d*XS[7],f3_7);
  }
 }
 Y[0*M+0*MR+t]=f0_0;
 Y[1*M+0*MR+t]=f0_1;
 Y[2*M+0*MR+t]=f0_2;
 Y[3*M+0*MR+t]=f0_3;
 Y[4*M+0*MR+t]=f0_4;
 Y[5*M+0*MR+t]=f0_5;
 Y[6*M+0*MR+t]=f0_6;
 Y[7*M+0*MR+t]=f0_7;
 Y[0*M+1*MR+t]=f1_0;
 Y[1*M+1*MR+t]=f1_1;
 Y[2*M+1*MR+t]=f1_2;
 Y[3*M+1*MR+t]=f1_3;
 Y[4*M+1*MR+t]=f1_4;
 Y[5*M+1*MR+t]=f1_5;
 Y[6*M+1*MR+t]=f1_6;
 Y[7*M+1*MR+t]=f1_7;
 Y[0*M+2*MR+t]=f2_0;
 Y[1*M+2*MR+t]=f2_1;
 Y[2*M+2*MR+t]=f2_2;
 Y[3*M+2*MR+t]=f2_3;
 Y[4*M+2*MR+t]=f2_4;
 Y[5*M+2*MR+t]=f2_5;
 Y[6*M+2*MR+t]=f2_6;
 Y[7*M+2*MR+t]=f2_7;
 Y[0*M+3*MR+t]=f3_0;
 Y[1*M+3*MR+t]=f3_1;
 Y[2*M+3*MR+t]=f3_2;
 Y[3*M+3*MR+t]=f3_3;
 Y[4*M+3*MR+t]=f3_4;
 Y[5*M+3*MR+t]=f3_5;
 Y[6*M+3*MR+t]=f3_6;
 Y[7*M+3*MR+t]=f3_7;
}
__kernel void empty(__global float* y){}