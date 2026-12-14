#pragma OPENCL EXTENSION cl_qcom_dot_product8 : enable
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#define MR (M/4)
#define NGR (N/4)
__kernel __attribute__((reqd_work_group_size(WGS,1,1))) void gemm(__global const uint4* restrict W, __global const uint4* restrict X, __global const float2* restrict SW, __global float* restrict Y, __global const float* restrict XS){
 const int ng=get_global_id(0)%NGR, t=get_global_id(0)/NGR; X+=ng*4*(K/16); XS+=ng*4; Y+=ng*4*M;
 float f0_0=0.f; int i0_0=0;
 float f0_1=0.f; int i0_1=0;
 float f0_2=0.f; int i0_2=0;
 float f0_3=0.f; int i0_3=0;
 float f1_0=0.f; int i1_0=0;
 float f1_1=0.f; int i1_1=0;
 float f1_2=0.f; int i1_2=0;
 float f1_3=0.f; int i1_3=0;
 float f2_0=0.f; int i2_0=0;
 float f2_1=0.f; int i2_1=0;
 float f2_2=0.f; int i2_2=0;
 float f2_3=0.f; int i2_3=0;
 float f3_0=0.f; int i3_0=0;
 float f3_1=0.f; int i3_1=0;
 float f3_2=0.f; int i3_2=0;
 float f3_3=0.f; int i3_3=0;
 for(int b=0;b<K/32;b++){
  const uint4 xa0=X[0*(K/16)+2*b], xc0=X[0*(K/16)+2*b+1]; const float xs0=XS[0];
  const uint4 xa1=X[1*(K/16)+2*b], xc1=X[1*(K/16)+2*b+1]; const float xs1=XS[1];
  const uint4 xa2=X[2*(K/16)+2*b], xc2=X[2*(K/16)+2*b+1]; const float xs2=XS[2];
  const uint4 xa3=X[3*(K/16)+2*b], xc3=X[3*(K/16)+2*b+1]; const float xs3=XS[3];
  { const uint4 w0=W[(2*b)*M+0*MR+t], w1=W[(2*b+1)*M+0*MR+t];
   const float2 sw=SW[0*MR+t]; const float d=sw.x;
    { int a=0; a=qcom_dot8_acc(w0.x,xa0.x,a); a=qcom_dot8_acc(w0.y,xa0.y,a); a=qcom_dot8_acc(w0.z,xa0.z,a); a=qcom_dot8_acc(w0.w,xa0.w,a);
      a=qcom_dot8_acc(w1.x,xc0.x,a); a=qcom_dot8_acc(w1.y,xc0.y,a); a=qcom_dot8_acc(w1.z,xc0.z,a); a=qcom_dot8_acc(w1.w,xc0.w,a); f0_0=mad((float)a,d*xs0,f0_0); }
    { int a=0; a=qcom_dot8_acc(w0.x,xa1.x,a); a=qcom_dot8_acc(w0.y,xa1.y,a); a=qcom_dot8_acc(w0.z,xa1.z,a); a=qcom_dot8_acc(w0.w,xa1.w,a);
      a=qcom_dot8_acc(w1.x,xc1.x,a); a=qcom_dot8_acc(w1.y,xc1.y,a); a=qcom_dot8_acc(w1.z,xc1.z,a); a=qcom_dot8_acc(w1.w,xc1.w,a); f0_1=mad((float)a,d*xs1,f0_1); }
    { int a=0; a=qcom_dot8_acc(w0.x,xa2.x,a); a=qcom_dot8_acc(w0.y,xa2.y,a); a=qcom_dot8_acc(w0.z,xa2.z,a); a=qcom_dot8_acc(w0.w,xa2.w,a);
      a=qcom_dot8_acc(w1.x,xc2.x,a); a=qcom_dot8_acc(w1.y,xc2.y,a); a=qcom_dot8_acc(w1.z,xc2.z,a); a=qcom_dot8_acc(w1.w,xc2.w,a); f0_2=mad((float)a,d*xs2,f0_2); }
    { int a=0; a=qcom_dot8_acc(w0.x,xa3.x,a); a=qcom_dot8_acc(w0.y,xa3.y,a); a=qcom_dot8_acc(w0.z,xa3.z,a); a=qcom_dot8_acc(w0.w,xa3.w,a);
      a=qcom_dot8_acc(w1.x,xc3.x,a); a=qcom_dot8_acc(w1.y,xc3.y,a); a=qcom_dot8_acc(w1.z,xc3.z,a); a=qcom_dot8_acc(w1.w,xc3.w,a); f0_3=mad((float)a,d*xs3,f0_3); }
  }
  { const uint4 w0=W[(2*b)*M+1*MR+t], w1=W[(2*b+1)*M+1*MR+t];
   const float2 sw=SW[1*MR+t]; const float d=sw.x;
    { int a=0; a=qcom_dot8_acc(w0.x,xa0.x,a); a=qcom_dot8_acc(w0.y,xa0.y,a); a=qcom_dot8_acc(w0.z,xa0.z,a); a=qcom_dot8_acc(w0.w,xa0.w,a);
      a=qcom_dot8_acc(w1.x,xc0.x,a); a=qcom_dot8_acc(w1.y,xc0.y,a); a=qcom_dot8_acc(w1.z,xc0.z,a); a=qcom_dot8_acc(w1.w,xc0.w,a); f1_0=mad((float)a,d*xs0,f1_0); }
    { int a=0; a=qcom_dot8_acc(w0.x,xa1.x,a); a=qcom_dot8_acc(w0.y,xa1.y,a); a=qcom_dot8_acc(w0.z,xa1.z,a); a=qcom_dot8_acc(w0.w,xa1.w,a);
      a=qcom_dot8_acc(w1.x,xc1.x,a); a=qcom_dot8_acc(w1.y,xc1.y,a); a=qcom_dot8_acc(w1.z,xc1.z,a); a=qcom_dot8_acc(w1.w,xc1.w,a); f1_1=mad((float)a,d*xs1,f1_1); }
    { int a=0; a=qcom_dot8_acc(w0.x,xa2.x,a); a=qcom_dot8_acc(w0.y,xa2.y,a); a=qcom_dot8_acc(w0.z,xa2.z,a); a=qcom_dot8_acc(w0.w,xa2.w,a);
      a=qcom_dot8_acc(w1.x,xc2.x,a); a=qcom_dot8_acc(w1.y,xc2.y,a); a=qcom_dot8_acc(w1.z,xc2.z,a); a=qcom_dot8_acc(w1.w,xc2.w,a); f1_2=mad((float)a,d*xs2,f1_2); }
    { int a=0; a=qcom_dot8_acc(w0.x,xa3.x,a); a=qcom_dot8_acc(w0.y,xa3.y,a); a=qcom_dot8_acc(w0.z,xa3.z,a); a=qcom_dot8_acc(w0.w,xa3.w,a);
      a=qcom_dot8_acc(w1.x,xc3.x,a); a=qcom_dot8_acc(w1.y,xc3.y,a); a=qcom_dot8_acc(w1.z,xc3.z,a); a=qcom_dot8_acc(w1.w,xc3.w,a); f1_3=mad((float)a,d*xs3,f1_3); }
  }
  { const uint4 w0=W[(2*b)*M+2*MR+t], w1=W[(2*b+1)*M+2*MR+t];
   const float2 sw=SW[2*MR+t]; const float d=sw.x;
    { int a=0; a=qcom_dot8_acc(w0.x,xa0.x,a); a=qcom_dot8_acc(w0.y,xa0.y,a); a=qcom_dot8_acc(w0.z,xa0.z,a); a=qcom_dot8_acc(w0.w,xa0.w,a);
      a=qcom_dot8_acc(w1.x,xc0.x,a); a=qcom_dot8_acc(w1.y,xc0.y,a); a=qcom_dot8_acc(w1.z,xc0.z,a); a=qcom_dot8_acc(w1.w,xc0.w,a); f2_0=mad((float)a,d*xs0,f2_0); }
    { int a=0; a=qcom_dot8_acc(w0.x,xa1.x,a); a=qcom_dot8_acc(w0.y,xa1.y,a); a=qcom_dot8_acc(w0.z,xa1.z,a); a=qcom_dot8_acc(w0.w,xa1.w,a);
      a=qcom_dot8_acc(w1.x,xc1.x,a); a=qcom_dot8_acc(w1.y,xc1.y,a); a=qcom_dot8_acc(w1.z,xc1.z,a); a=qcom_dot8_acc(w1.w,xc1.w,a); f2_1=mad((float)a,d*xs1,f2_1); }
    { int a=0; a=qcom_dot8_acc(w0.x,xa2.x,a); a=qcom_dot8_acc(w0.y,xa2.y,a); a=qcom_dot8_acc(w0.z,xa2.z,a); a=qcom_dot8_acc(w0.w,xa2.w,a);
      a=qcom_dot8_acc(w1.x,xc2.x,a); a=qcom_dot8_acc(w1.y,xc2.y,a); a=qcom_dot8_acc(w1.z,xc2.z,a); a=qcom_dot8_acc(w1.w,xc2.w,a); f2_2=mad((float)a,d*xs2,f2_2); }
    { int a=0; a=qcom_dot8_acc(w0.x,xa3.x,a); a=qcom_dot8_acc(w0.y,xa3.y,a); a=qcom_dot8_acc(w0.z,xa3.z,a); a=qcom_dot8_acc(w0.w,xa3.w,a);
      a=qcom_dot8_acc(w1.x,xc3.x,a); a=qcom_dot8_acc(w1.y,xc3.y,a); a=qcom_dot8_acc(w1.z,xc3.z,a); a=qcom_dot8_acc(w1.w,xc3.w,a); f2_3=mad((float)a,d*xs3,f2_3); }
  }
  { const uint4 w0=W[(2*b)*M+3*MR+t], w1=W[(2*b+1)*M+3*MR+t];
   const float2 sw=SW[3*MR+t]; const float d=sw.x;
    { int a=0; a=qcom_dot8_acc(w0.x,xa0.x,a); a=qcom_dot8_acc(w0.y,xa0.y,a); a=qcom_dot8_acc(w0.z,xa0.z,a); a=qcom_dot8_acc(w0.w,xa0.w,a);
      a=qcom_dot8_acc(w1.x,xc0.x,a); a=qcom_dot8_acc(w1.y,xc0.y,a); a=qcom_dot8_acc(w1.z,xc0.z,a); a=qcom_dot8_acc(w1.w,xc0.w,a); f3_0=mad((float)a,d*xs0,f3_0); }
    { int a=0; a=qcom_dot8_acc(w0.x,xa1.x,a); a=qcom_dot8_acc(w0.y,xa1.y,a); a=qcom_dot8_acc(w0.z,xa1.z,a); a=qcom_dot8_acc(w0.w,xa1.w,a);
      a=qcom_dot8_acc(w1.x,xc1.x,a); a=qcom_dot8_acc(w1.y,xc1.y,a); a=qcom_dot8_acc(w1.z,xc1.z,a); a=qcom_dot8_acc(w1.w,xc1.w,a); f3_1=mad((float)a,d*xs1,f3_1); }
    { int a=0; a=qcom_dot8_acc(w0.x,xa2.x,a); a=qcom_dot8_acc(w0.y,xa2.y,a); a=qcom_dot8_acc(w0.z,xa2.z,a); a=qcom_dot8_acc(w0.w,xa2.w,a);
      a=qcom_dot8_acc(w1.x,xc2.x,a); a=qcom_dot8_acc(w1.y,xc2.y,a); a=qcom_dot8_acc(w1.z,xc2.z,a); a=qcom_dot8_acc(w1.w,xc2.w,a); f3_2=mad((float)a,d*xs2,f3_2); }
    { int a=0; a=qcom_dot8_acc(w0.x,xa3.x,a); a=qcom_dot8_acc(w0.y,xa3.y,a); a=qcom_dot8_acc(w0.z,xa3.z,a); a=qcom_dot8_acc(w0.w,xa3.w,a);
      a=qcom_dot8_acc(w1.x,xc3.x,a); a=qcom_dot8_acc(w1.y,xc3.y,a); a=qcom_dot8_acc(w1.z,xc3.z,a); a=qcom_dot8_acc(w1.w,xc3.w,a); f3_3=mad((float)a,d*xs3,f3_3); }
  }
 }
 Y[0*M+0*MR+t]=f0_0+(float)i0_0;
 Y[1*M+0*MR+t]=f0_1+(float)i0_1;
 Y[2*M+0*MR+t]=f0_2+(float)i0_2;
 Y[3*M+0*MR+t]=f0_3+(float)i0_3;
 Y[0*M+1*MR+t]=f1_0+(float)i1_0;
 Y[1*M+1*MR+t]=f1_1+(float)i1_1;
 Y[2*M+1*MR+t]=f1_2+(float)i1_2;
 Y[3*M+1*MR+t]=f1_3+(float)i1_3;
 Y[0*M+2*MR+t]=f2_0+(float)i2_0;
 Y[1*M+2*MR+t]=f2_1+(float)i2_1;
 Y[2*M+2*MR+t]=f2_2+(float)i2_2;
 Y[3*M+2*MR+t]=f2_3+(float)i2_3;
 Y[0*M+3*MR+t]=f3_0+(float)i3_0;
 Y[1*M+3*MR+t]=f3_1+(float)i3_1;
 Y[2*M+3*MR+t]=f3_2+(float)i3_2;
 Y[3*M+3*MR+t]=f3_3+(float)i3_3;
}
__kernel void empty(__global float* y){}