#pragma OPENCL EXTENSION cl_qcom_dot_product8 : enable
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#define MR (M/2)
#define NGR (N/4)
__kernel __attribute__((reqd_work_group_size(WGS,1,1))) void gemm(__global const uint4* restrict W, __global const uint4* restrict X, __global const float2* restrict SW, __global float* restrict Y, __global const float* restrict XS){
 const int ng=get_global_id(0)%NGR, t=get_global_id(0)/NGR; X+=ng*4*(K/16); XS+=ng*4; Y+=ng*4*M;
 float f0_0=0.f,f0_1=0.f,f0_2=0.f,f0_3=0.f;
 float f1_0=0.f,f1_1=0.f,f1_2=0.f,f1_3=0.f;
 for(int b=0;b<K/32;b++){
  int a0_0=0,a0_1=0,a0_2=0,a0_3=0; int a1_0=0,a1_1=0,a1_2=0,a1_3=0;
  {
   const uint4 x0=X[0*(K/16)+2*b+0]^(uint4)(0x80808080u);
   const uint4 x1=X[1*(K/16)+2*b+0]^(uint4)(0x80808080u);
   const uint4 x2=X[2*(K/16)+2*b+0]^(uint4)(0x80808080u);
   const uint4 x3=X[3*(K/16)+2*b+0]^(uint4)(0x80808080u);
   { const uint4 w=W[(2*b+0)*M+0*MR+t];
     a0_0=qcom_dot8_acc(w.x,x0.x,a0_0); a0_0=qcom_dot8_acc(w.y,x0.y,a0_0); a0_0=qcom_dot8_acc(w.z,x0.z,a0_0); a0_0=qcom_dot8_acc(w.w,x0.w,a0_0);
     a0_1=qcom_dot8_acc(w.x,x1.x,a0_1); a0_1=qcom_dot8_acc(w.y,x1.y,a0_1); a0_1=qcom_dot8_acc(w.z,x1.z,a0_1); a0_1=qcom_dot8_acc(w.w,x1.w,a0_1);
     a0_2=qcom_dot8_acc(w.x,x2.x,a0_2); a0_2=qcom_dot8_acc(w.y,x2.y,a0_2); a0_2=qcom_dot8_acc(w.z,x2.z,a0_2); a0_2=qcom_dot8_acc(w.w,x2.w,a0_2);
     a0_3=qcom_dot8_acc(w.x,x3.x,a0_3); a0_3=qcom_dot8_acc(w.y,x3.y,a0_3); a0_3=qcom_dot8_acc(w.z,x3.z,a0_3); a0_3=qcom_dot8_acc(w.w,x3.w,a0_3);
   }
   { const uint4 w=W[(2*b+0)*M+1*MR+t];
     a1_0=qcom_dot8_acc(w.x,x0.x,a1_0); a1_0=qcom_dot8_acc(w.y,x0.y,a1_0); a1_0=qcom_dot8_acc(w.z,x0.z,a1_0); a1_0=qcom_dot8_acc(w.w,x0.w,a1_0);
     a1_1=qcom_dot8_acc(w.x,x1.x,a1_1); a1_1=qcom_dot8_acc(w.y,x1.y,a1_1); a1_1=qcom_dot8_acc(w.z,x1.z,a1_1); a1_1=qcom_dot8_acc(w.w,x1.w,a1_1);
     a1_2=qcom_dot8_acc(w.x,x2.x,a1_2); a1_2=qcom_dot8_acc(w.y,x2.y,a1_2); a1_2=qcom_dot8_acc(w.z,x2.z,a1_2); a1_2=qcom_dot8_acc(w.w,x2.w,a1_2);
     a1_3=qcom_dot8_acc(w.x,x3.x,a1_3); a1_3=qcom_dot8_acc(w.y,x3.y,a1_3); a1_3=qcom_dot8_acc(w.z,x3.z,a1_3); a1_3=qcom_dot8_acc(w.w,x3.w,a1_3);
   }
  }
  {
   const uint4 x0=X[0*(K/16)+2*b+1]^(uint4)(0x80808080u);
   const uint4 x1=X[1*(K/16)+2*b+1]^(uint4)(0x80808080u);
   const uint4 x2=X[2*(K/16)+2*b+1]^(uint4)(0x80808080u);
   const uint4 x3=X[3*(K/16)+2*b+1]^(uint4)(0x80808080u);
   { const uint4 w=W[(2*b+1)*M+0*MR+t];
     a0_0=qcom_dot8_acc(w.x,x0.x,a0_0); a0_0=qcom_dot8_acc(w.y,x0.y,a0_0); a0_0=qcom_dot8_acc(w.z,x0.z,a0_0); a0_0=qcom_dot8_acc(w.w,x0.w,a0_0);
     a0_1=qcom_dot8_acc(w.x,x1.x,a0_1); a0_1=qcom_dot8_acc(w.y,x1.y,a0_1); a0_1=qcom_dot8_acc(w.z,x1.z,a0_1); a0_1=qcom_dot8_acc(w.w,x1.w,a0_1);
     a0_2=qcom_dot8_acc(w.x,x2.x,a0_2); a0_2=qcom_dot8_acc(w.y,x2.y,a0_2); a0_2=qcom_dot8_acc(w.z,x2.z,a0_2); a0_2=qcom_dot8_acc(w.w,x2.w,a0_2);
     a0_3=qcom_dot8_acc(w.x,x3.x,a0_3); a0_3=qcom_dot8_acc(w.y,x3.y,a0_3); a0_3=qcom_dot8_acc(w.z,x3.z,a0_3); a0_3=qcom_dot8_acc(w.w,x3.w,a0_3);
   }
   { const uint4 w=W[(2*b+1)*M+1*MR+t];
     a1_0=qcom_dot8_acc(w.x,x0.x,a1_0); a1_0=qcom_dot8_acc(w.y,x0.y,a1_0); a1_0=qcom_dot8_acc(w.z,x0.z,a1_0); a1_0=qcom_dot8_acc(w.w,x0.w,a1_0);
     a1_1=qcom_dot8_acc(w.x,x1.x,a1_1); a1_1=qcom_dot8_acc(w.y,x1.y,a1_1); a1_1=qcom_dot8_acc(w.z,x1.z,a1_1); a1_1=qcom_dot8_acc(w.w,x1.w,a1_1);
     a1_2=qcom_dot8_acc(w.x,x2.x,a1_2); a1_2=qcom_dot8_acc(w.y,x2.y,a1_2); a1_2=qcom_dot8_acc(w.z,x2.z,a1_2); a1_2=qcom_dot8_acc(w.w,x2.w,a1_2);
     a1_3=qcom_dot8_acc(w.x,x3.x,a1_3); a1_3=qcom_dot8_acc(w.y,x3.y,a1_3); a1_3=qcom_dot8_acc(w.z,x3.z,a1_3); a1_3=qcom_dot8_acc(w.w,x3.w,a1_3);
   }
  }
  { const float d=SW[0*MR+t].x;
   f0_0=mad((float)a0_0,d*XS[0],f0_0);
   f0_1=mad((float)a0_1,d*XS[1],f0_1);
   f0_2=mad((float)a0_2,d*XS[2],f0_2);
   f0_3=mad((float)a0_3,d*XS[3],f0_3);
  }
  { const float d=SW[1*MR+t].x;
   f1_0=mad((float)a1_0,d*XS[0],f1_0);
   f1_1=mad((float)a1_1,d*XS[1],f1_1);
   f1_2=mad((float)a1_2,d*XS[2],f1_2);
   f1_3=mad((float)a1_3,d*XS[3],f1_3);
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