#pragma OPENCL EXTENSION cl_qcom_dot_product8 : enable
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#define MR (M/2)
#define NGR (N/2)
__kernel __attribute__((reqd_work_group_size(WGS,1,1))) void gemm(__global const uint4* restrict W, __global const uint4* restrict X, __global const float2* restrict SW, __global float* restrict Y, __global const float* restrict XS){
 const int ng=get_global_id(0)%NGR, t=get_global_id(0)/NGR; X+=ng*2*(K/16); XS+=ng*2; Y+=ng*2*M;
 float f0_0=0.f,f0_1=0.f;
 float f1_0=0.f,f1_1=0.f;
 int a0_0=0,a0_1=0;
 int a1_0=0,a1_1=0;
 for(int c0=0;c0<K/16;c0+=2){
 for(int h=0;h<2;h++){ const int c=c0+h;
  uint4 x0=X[0*(K/16)+c];
  uint4 x1=X[1*(K/16)+c];
  { uint4 w=W[c*M+0*MR+t];
    a0_0=qcom_dot8_acc(w.x,x0.x,a0_0); a0_0=qcom_dot8_acc(w.y,x0.y,a0_0); a0_0=qcom_dot8_acc(w.z,x0.z,a0_0); a0_0=qcom_dot8_acc(w.w,x0.w,a0_0);
    a0_1=qcom_dot8_acc(w.x,x1.x,a0_1); a0_1=qcom_dot8_acc(w.y,x1.y,a0_1); a0_1=qcom_dot8_acc(w.z,x1.z,a0_1); a0_1=qcom_dot8_acc(w.w,x1.w,a0_1);
  }
  { uint4 w=W[c*M+1*MR+t];
    a1_0=qcom_dot8_acc(w.x,x0.x,a1_0); a1_0=qcom_dot8_acc(w.y,x0.y,a1_0); a1_0=qcom_dot8_acc(w.z,x0.z,a1_0); a1_0=qcom_dot8_acc(w.w,x0.w,a1_0);
    a1_1=qcom_dot8_acc(w.x,x1.x,a1_1); a1_1=qcom_dot8_acc(w.y,x1.y,a1_1); a1_1=qcom_dot8_acc(w.z,x1.z,a1_1); a1_1=qcom_dot8_acc(w.w,x1.w,a1_1);
  }
 }
  { const int c=c0+1;
   { const float d=SW[(c>>1)*0+0*MR+t].x;
    f0_0=mad((float)a0_0,d*XS[0],f0_0); a0_0=0;
    f0_1=mad((float)a0_1,d*XS[1],f0_1); a0_1=0;
   }
   { const float d=SW[(c>>1)*0+1*MR+t].x;
    f1_0=mad((float)a1_0,d*XS[0],f1_0); a1_0=0;
    f1_1=mad((float)a1_1,d*XS[1],f1_1); a1_1=0;
   }
  }
 }
 Y[0*M+0*MR+t]=f0_0;
 Y[1*M+0*MR+t]=f0_1;
 Y[0*M+1*MR+t]=f1_0;
 Y[1*M+1*MR+t]=f1_1;
}
__kernel void empty(__global float* y){}