#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_qcom_dot_product8 : enable
#define MR (M/4)
#define NGR (N/16)
__kernel __attribute__((reqd_work_group_size(WGS,1,1))) void gemm(__global const uint4* restrict W, __global const uint4* restrict X, __global const float2* restrict SW, __global float* restrict Y, __global const float* restrict XS){
 const int ng=get_global_id(0)%NGR, t=get_global_id(0)/NGR; X+=ng*16*(K/16); XS+=ng*16; Y+=ng*16*M;
 int a0_0=0,a0_1=0,a0_2=0,a0_3=0,a0_4=0,a0_5=0,a0_6=0,a0_7=0,a0_8=0,a0_9=0,a0_10=0,a0_11=0,a0_12=0,a0_13=0,a0_14=0,a0_15=0;
 int a1_0=0,a1_1=0,a1_2=0,a1_3=0,a1_4=0,a1_5=0,a1_6=0,a1_7=0,a1_8=0,a1_9=0,a1_10=0,a1_11=0,a1_12=0,a1_13=0,a1_14=0,a1_15=0;
 int a2_0=0,a2_1=0,a2_2=0,a2_3=0,a2_4=0,a2_5=0,a2_6=0,a2_7=0,a2_8=0,a2_9=0,a2_10=0,a2_11=0,a2_12=0,a2_13=0,a2_14=0,a2_15=0;
 int a3_0=0,a3_1=0,a3_2=0,a3_3=0,a3_4=0,a3_5=0,a3_6=0,a3_7=0,a3_8=0,a3_9=0,a3_10=0,a3_11=0,a3_12=0,a3_13=0,a3_14=0,a3_15=0;
 for(int c=0;c<K/16;c++){
  uint4 x0=X[0*(K/16)+c];
  uint4 x1=X[1*(K/16)+c];
  uint4 x2=X[2*(K/16)+c];
  uint4 x3=X[3*(K/16)+c];
  uint4 x4=X[4*(K/16)+c];
  uint4 x5=X[5*(K/16)+c];
  uint4 x6=X[6*(K/16)+c];
  uint4 x7=X[7*(K/16)+c];
  uint4 x8=X[8*(K/16)+c];
  uint4 x9=X[9*(K/16)+c];
  uint4 x10=X[10*(K/16)+c];
  uint4 x11=X[11*(K/16)+c];
  uint4 x12=X[12*(K/16)+c];
  uint4 x13=X[13*(K/16)+c];
  uint4 x14=X[14*(K/16)+c];
  uint4 x15=X[15*(K/16)+c];
  { uint4 w=W[c*M+0*MR+t];
    a0_0=qcom_dot8_acc(w.x,x0.x,a0_0); a0_0=qcom_dot8_acc(w.y,x0.y,a0_0); a0_0=qcom_dot8_acc(w.z,x0.z,a0_0); a0_0=qcom_dot8_acc(w.w,x0.w,a0_0);
    a0_1=qcom_dot8_acc(w.x,x1.x,a0_1); a0_1=qcom_dot8_acc(w.y,x1.y,a0_1); a0_1=qcom_dot8_acc(w.z,x1.z,a0_1); a0_1=qcom_dot8_acc(w.w,x1.w,a0_1);
    a0_2=qcom_dot8_acc(w.x,x2.x,a0_2); a0_2=qcom_dot8_acc(w.y,x2.y,a0_2); a0_2=qcom_dot8_acc(w.z,x2.z,a0_2); a0_2=qcom_dot8_acc(w.w,x2.w,a0_2);
    a0_3=qcom_dot8_acc(w.x,x3.x,a0_3); a0_3=qcom_dot8_acc(w.y,x3.y,a0_3); a0_3=qcom_dot8_acc(w.z,x3.z,a0_3); a0_3=qcom_dot8_acc(w.w,x3.w,a0_3);
    a0_4=qcom_dot8_acc(w.x,x4.x,a0_4); a0_4=qcom_dot8_acc(w.y,x4.y,a0_4); a0_4=qcom_dot8_acc(w.z,x4.z,a0_4); a0_4=qcom_dot8_acc(w.w,x4.w,a0_4);
    a0_5=qcom_dot8_acc(w.x,x5.x,a0_5); a0_5=qcom_dot8_acc(w.y,x5.y,a0_5); a0_5=qcom_dot8_acc(w.z,x5.z,a0_5); a0_5=qcom_dot8_acc(w.w,x5.w,a0_5);
    a0_6=qcom_dot8_acc(w.x,x6.x,a0_6); a0_6=qcom_dot8_acc(w.y,x6.y,a0_6); a0_6=qcom_dot8_acc(w.z,x6.z,a0_6); a0_6=qcom_dot8_acc(w.w,x6.w,a0_6);
    a0_7=qcom_dot8_acc(w.x,x7.x,a0_7); a0_7=qcom_dot8_acc(w.y,x7.y,a0_7); a0_7=qcom_dot8_acc(w.z,x7.z,a0_7); a0_7=qcom_dot8_acc(w.w,x7.w,a0_7);
    a0_8=qcom_dot8_acc(w.x,x8.x,a0_8); a0_8=qcom_dot8_acc(w.y,x8.y,a0_8); a0_8=qcom_dot8_acc(w.z,x8.z,a0_8); a0_8=qcom_dot8_acc(w.w,x8.w,a0_8);
    a0_9=qcom_dot8_acc(w.x,x9.x,a0_9); a0_9=qcom_dot8_acc(w.y,x9.y,a0_9); a0_9=qcom_dot8_acc(w.z,x9.z,a0_9); a0_9=qcom_dot8_acc(w.w,x9.w,a0_9);
    a0_10=qcom_dot8_acc(w.x,x10.x,a0_10); a0_10=qcom_dot8_acc(w.y,x10.y,a0_10); a0_10=qcom_dot8_acc(w.z,x10.z,a0_10); a0_10=qcom_dot8_acc(w.w,x10.w,a0_10);
    a0_11=qcom_dot8_acc(w.x,x11.x,a0_11); a0_11=qcom_dot8_acc(w.y,x11.y,a0_11); a0_11=qcom_dot8_acc(w.z,x11.z,a0_11); a0_11=qcom_dot8_acc(w.w,x11.w,a0_11);
    a0_12=qcom_dot8_acc(w.x,x12.x,a0_12); a0_12=qcom_dot8_acc(w.y,x12.y,a0_12); a0_12=qcom_dot8_acc(w.z,x12.z,a0_12); a0_12=qcom_dot8_acc(w.w,x12.w,a0_12);
    a0_13=qcom_dot8_acc(w.x,x13.x,a0_13); a0_13=qcom_dot8_acc(w.y,x13.y,a0_13); a0_13=qcom_dot8_acc(w.z,x13.z,a0_13); a0_13=qcom_dot8_acc(w.w,x13.w,a0_13);
    a0_14=qcom_dot8_acc(w.x,x14.x,a0_14); a0_14=qcom_dot8_acc(w.y,x14.y,a0_14); a0_14=qcom_dot8_acc(w.z,x14.z,a0_14); a0_14=qcom_dot8_acc(w.w,x14.w,a0_14);
    a0_15=qcom_dot8_acc(w.x,x15.x,a0_15); a0_15=qcom_dot8_acc(w.y,x15.y,a0_15); a0_15=qcom_dot8_acc(w.z,x15.z,a0_15); a0_15=qcom_dot8_acc(w.w,x15.w,a0_15);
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
    a1_8=qcom_dot8_acc(w.x,x8.x,a1_8); a1_8=qcom_dot8_acc(w.y,x8.y,a1_8); a1_8=qcom_dot8_acc(w.z,x8.z,a1_8); a1_8=qcom_dot8_acc(w.w,x8.w,a1_8);
    a1_9=qcom_dot8_acc(w.x,x9.x,a1_9); a1_9=qcom_dot8_acc(w.y,x9.y,a1_9); a1_9=qcom_dot8_acc(w.z,x9.z,a1_9); a1_9=qcom_dot8_acc(w.w,x9.w,a1_9);
    a1_10=qcom_dot8_acc(w.x,x10.x,a1_10); a1_10=qcom_dot8_acc(w.y,x10.y,a1_10); a1_10=qcom_dot8_acc(w.z,x10.z,a1_10); a1_10=qcom_dot8_acc(w.w,x10.w,a1_10);
    a1_11=qcom_dot8_acc(w.x,x11.x,a1_11); a1_11=qcom_dot8_acc(w.y,x11.y,a1_11); a1_11=qcom_dot8_acc(w.z,x11.z,a1_11); a1_11=qcom_dot8_acc(w.w,x11.w,a1_11);
    a1_12=qcom_dot8_acc(w.x,x12.x,a1_12); a1_12=qcom_dot8_acc(w.y,x12.y,a1_12); a1_12=qcom_dot8_acc(w.z,x12.z,a1_12); a1_12=qcom_dot8_acc(w.w,x12.w,a1_12);
    a1_13=qcom_dot8_acc(w.x,x13.x,a1_13); a1_13=qcom_dot8_acc(w.y,x13.y,a1_13); a1_13=qcom_dot8_acc(w.z,x13.z,a1_13); a1_13=qcom_dot8_acc(w.w,x13.w,a1_13);
    a1_14=qcom_dot8_acc(w.x,x14.x,a1_14); a1_14=qcom_dot8_acc(w.y,x14.y,a1_14); a1_14=qcom_dot8_acc(w.z,x14.z,a1_14); a1_14=qcom_dot8_acc(w.w,x14.w,a1_14);
    a1_15=qcom_dot8_acc(w.x,x15.x,a1_15); a1_15=qcom_dot8_acc(w.y,x15.y,a1_15); a1_15=qcom_dot8_acc(w.z,x15.z,a1_15); a1_15=qcom_dot8_acc(w.w,x15.w,a1_15);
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
    a2_8=qcom_dot8_acc(w.x,x8.x,a2_8); a2_8=qcom_dot8_acc(w.y,x8.y,a2_8); a2_8=qcom_dot8_acc(w.z,x8.z,a2_8); a2_8=qcom_dot8_acc(w.w,x8.w,a2_8);
    a2_9=qcom_dot8_acc(w.x,x9.x,a2_9); a2_9=qcom_dot8_acc(w.y,x9.y,a2_9); a2_9=qcom_dot8_acc(w.z,x9.z,a2_9); a2_9=qcom_dot8_acc(w.w,x9.w,a2_9);
    a2_10=qcom_dot8_acc(w.x,x10.x,a2_10); a2_10=qcom_dot8_acc(w.y,x10.y,a2_10); a2_10=qcom_dot8_acc(w.z,x10.z,a2_10); a2_10=qcom_dot8_acc(w.w,x10.w,a2_10);
    a2_11=qcom_dot8_acc(w.x,x11.x,a2_11); a2_11=qcom_dot8_acc(w.y,x11.y,a2_11); a2_11=qcom_dot8_acc(w.z,x11.z,a2_11); a2_11=qcom_dot8_acc(w.w,x11.w,a2_11);
    a2_12=qcom_dot8_acc(w.x,x12.x,a2_12); a2_12=qcom_dot8_acc(w.y,x12.y,a2_12); a2_12=qcom_dot8_acc(w.z,x12.z,a2_12); a2_12=qcom_dot8_acc(w.w,x12.w,a2_12);
    a2_13=qcom_dot8_acc(w.x,x13.x,a2_13); a2_13=qcom_dot8_acc(w.y,x13.y,a2_13); a2_13=qcom_dot8_acc(w.z,x13.z,a2_13); a2_13=qcom_dot8_acc(w.w,x13.w,a2_13);
    a2_14=qcom_dot8_acc(w.x,x14.x,a2_14); a2_14=qcom_dot8_acc(w.y,x14.y,a2_14); a2_14=qcom_dot8_acc(w.z,x14.z,a2_14); a2_14=qcom_dot8_acc(w.w,x14.w,a2_14);
    a2_15=qcom_dot8_acc(w.x,x15.x,a2_15); a2_15=qcom_dot8_acc(w.y,x15.y,a2_15); a2_15=qcom_dot8_acc(w.z,x15.z,a2_15); a2_15=qcom_dot8_acc(w.w,x15.w,a2_15);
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
    a3_8=qcom_dot8_acc(w.x,x8.x,a3_8); a3_8=qcom_dot8_acc(w.y,x8.y,a3_8); a3_8=qcom_dot8_acc(w.z,x8.z,a3_8); a3_8=qcom_dot8_acc(w.w,x8.w,a3_8);
    a3_9=qcom_dot8_acc(w.x,x9.x,a3_9); a3_9=qcom_dot8_acc(w.y,x9.y,a3_9); a3_9=qcom_dot8_acc(w.z,x9.z,a3_9); a3_9=qcom_dot8_acc(w.w,x9.w,a3_9);
    a3_10=qcom_dot8_acc(w.x,x10.x,a3_10); a3_10=qcom_dot8_acc(w.y,x10.y,a3_10); a3_10=qcom_dot8_acc(w.z,x10.z,a3_10); a3_10=qcom_dot8_acc(w.w,x10.w,a3_10);
    a3_11=qcom_dot8_acc(w.x,x11.x,a3_11); a3_11=qcom_dot8_acc(w.y,x11.y,a3_11); a3_11=qcom_dot8_acc(w.z,x11.z,a3_11); a3_11=qcom_dot8_acc(w.w,x11.w,a3_11);
    a3_12=qcom_dot8_acc(w.x,x12.x,a3_12); a3_12=qcom_dot8_acc(w.y,x12.y,a3_12); a3_12=qcom_dot8_acc(w.z,x12.z,a3_12); a3_12=qcom_dot8_acc(w.w,x12.w,a3_12);
    a3_13=qcom_dot8_acc(w.x,x13.x,a3_13); a3_13=qcom_dot8_acc(w.y,x13.y,a3_13); a3_13=qcom_dot8_acc(w.z,x13.z,a3_13); a3_13=qcom_dot8_acc(w.w,x13.w,a3_13);
    a3_14=qcom_dot8_acc(w.x,x14.x,a3_14); a3_14=qcom_dot8_acc(w.y,x14.y,a3_14); a3_14=qcom_dot8_acc(w.z,x14.z,a3_14); a3_14=qcom_dot8_acc(w.w,x14.w,a3_14);
    a3_15=qcom_dot8_acc(w.x,x15.x,a3_15); a3_15=qcom_dot8_acc(w.y,x15.y,a3_15); a3_15=qcom_dot8_acc(w.z,x15.z,a3_15); a3_15=qcom_dot8_acc(w.w,x15.w,a3_15);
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
   Y[8*M+0*MR+t]=sw.x*XS[8]*(float)(a0_8-128*(int)sw.y);
   Y[9*M+0*MR+t]=sw.x*XS[9]*(float)(a0_9-128*(int)sw.y);
   Y[10*M+0*MR+t]=sw.x*XS[10]*(float)(a0_10-128*(int)sw.y);
   Y[11*M+0*MR+t]=sw.x*XS[11]*(float)(a0_11-128*(int)sw.y);
   Y[12*M+0*MR+t]=sw.x*XS[12]*(float)(a0_12-128*(int)sw.y);
   Y[13*M+0*MR+t]=sw.x*XS[13]*(float)(a0_13-128*(int)sw.y);
   Y[14*M+0*MR+t]=sw.x*XS[14]*(float)(a0_14-128*(int)sw.y);
   Y[15*M+0*MR+t]=sw.x*XS[15]*(float)(a0_15-128*(int)sw.y);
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
   Y[8*M+1*MR+t]=sw.x*XS[8]*(float)(a1_8-128*(int)sw.y);
   Y[9*M+1*MR+t]=sw.x*XS[9]*(float)(a1_9-128*(int)sw.y);
   Y[10*M+1*MR+t]=sw.x*XS[10]*(float)(a1_10-128*(int)sw.y);
   Y[11*M+1*MR+t]=sw.x*XS[11]*(float)(a1_11-128*(int)sw.y);
   Y[12*M+1*MR+t]=sw.x*XS[12]*(float)(a1_12-128*(int)sw.y);
   Y[13*M+1*MR+t]=sw.x*XS[13]*(float)(a1_13-128*(int)sw.y);
   Y[14*M+1*MR+t]=sw.x*XS[14]*(float)(a1_14-128*(int)sw.y);
   Y[15*M+1*MR+t]=sw.x*XS[15]*(float)(a1_15-128*(int)sw.y);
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
   Y[8*M+2*MR+t]=sw.x*XS[8]*(float)(a2_8-128*(int)sw.y);
   Y[9*M+2*MR+t]=sw.x*XS[9]*(float)(a2_9-128*(int)sw.y);
   Y[10*M+2*MR+t]=sw.x*XS[10]*(float)(a2_10-128*(int)sw.y);
   Y[11*M+2*MR+t]=sw.x*XS[11]*(float)(a2_11-128*(int)sw.y);
   Y[12*M+2*MR+t]=sw.x*XS[12]*(float)(a2_12-128*(int)sw.y);
   Y[13*M+2*MR+t]=sw.x*XS[13]*(float)(a2_13-128*(int)sw.y);
   Y[14*M+2*MR+t]=sw.x*XS[14]*(float)(a2_14-128*(int)sw.y);
   Y[15*M+2*MR+t]=sw.x*XS[15]*(float)(a2_15-128*(int)sw.y);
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
   Y[8*M+3*MR+t]=sw.x*XS[8]*(float)(a3_8-128*(int)sw.y);
   Y[9*M+3*MR+t]=sw.x*XS[9]*(float)(a3_9-128*(int)sw.y);
   Y[10*M+3*MR+t]=sw.x*XS[10]*(float)(a3_10-128*(int)sw.y);
   Y[11*M+3*MR+t]=sw.x*XS[11]*(float)(a3_11-128*(int)sw.y);
   Y[12*M+3*MR+t]=sw.x*XS[12]*(float)(a3_12-128*(int)sw.y);
   Y[13*M+3*MR+t]=sw.x*XS[13]*(float)(a3_13-128*(int)sw.y);
   Y[14*M+3*MR+t]=sw.x*XS[14]*(float)(a3_14-128*(int)sw.y);
   Y[15*M+3*MR+t]=sw.x*XS[15]*(float)(a3_15-128*(int)sw.y);
 }
}
__kernel void empty(__global float* y){}
__kernel void stream(__global const uint4* restrict W, __global uint* restrict Y, int C){ const int t=get_global_id(0),T=get_global_size(0); uint4 s=(uint4)0; for(int c=0;c<C;c++) s^=W[c*T+t]; Y[t]=s.x^s.y^s.z^s.w; }
