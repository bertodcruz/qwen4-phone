#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_qcom_dot_product8 : enable
#ifndef XQ
#define XQ __constant
#endif
#define MR (M/1)
__kernel __attribute__((reqd_work_group_size(WGS,1,1))) void gemm(__global const uint4* restrict W, XQ const uint4* restrict X, __global const half2* restrict DM, __global float* restrict Y, XQ const float2* restrict XD){
 const int ng=get_global_id(0)%1, t=get_global_id(0)/1; X+=ng*8*(K/64)*4; Y+=ng*8*M; XD+=ng*8*(K/64);
 float acc0_0=0.f,acc0_1=0.f,acc0_2=0.f,acc0_3=0.f,acc0_4=0.f,acc0_5=0.f,acc0_6=0.f,acc0_7=0.f;
 for(int b=0;b<K/64;b++){
  float2 dm0=convert_float2(DM[b*M+0*MR+t]);
  uint4 v0_0=W[(b*M+0*MR+t)*2];
  uint4 v0_1=W[(b*M+0*MR+t)*2+1];
  uint4 q0_0=v0_0&(uint4)0x0F0F0F0Fu, q0_1=(v0_0>>4)&(uint4)0x0F0F0F0Fu, q0_2=v0_1&(uint4)0x0F0F0F0Fu, q0_3=(v0_1>>4)&(uint4)0x0F0F0F0Fu;
  XQ const uint* xs=(XQ const uint*)X;
  int i0_0=0,i0_1=0,i0_2=0,i0_3=0,i0_4=0,i0_5=0,i0_6=0,i0_7=0;
  i0_0=qcom_dot8_acc(xs[(0*(K/64)+b)*16+0],q0_0.x,i0_0);
  i0_1=qcom_dot8_acc(xs[(1*(K/64)+b)*16+0],q0_0.x,i0_1);
  i0_2=qcom_dot8_acc(xs[(2*(K/64)+b)*16+0],q0_0.x,i0_2);
  i0_3=qcom_dot8_acc(xs[(3*(K/64)+b)*16+0],q0_0.x,i0_3);
  i0_4=qcom_dot8_acc(xs[(4*(K/64)+b)*16+0],q0_0.x,i0_4);
  i0_5=qcom_dot8_acc(xs[(5*(K/64)+b)*16+0],q0_0.x,i0_5);
  i0_6=qcom_dot8_acc(xs[(6*(K/64)+b)*16+0],q0_0.x,i0_6);
  i0_7=qcom_dot8_acc(xs[(7*(K/64)+b)*16+0],q0_0.x,i0_7);
  i0_0=qcom_dot8_acc(xs[(0*(K/64)+b)*16+1],q0_0.y,i0_0);
  i0_1=qcom_dot8_acc(xs[(1*(K/64)+b)*16+1],q0_0.y,i0_1);
  i0_2=qcom_dot8_acc(xs[(2*(K/64)+b)*16+1],q0_0.y,i0_2);
  i0_3=qcom_dot8_acc(xs[(3*(K/64)+b)*16+1],q0_0.y,i0_3);
  i0_4=qcom_dot8_acc(xs[(4*(K/64)+b)*16+1],q0_0.y,i0_4);
  i0_5=qcom_dot8_acc(xs[(5*(K/64)+b)*16+1],q0_0.y,i0_5);
  i0_6=qcom_dot8_acc(xs[(6*(K/64)+b)*16+1],q0_0.y,i0_6);
  i0_7=qcom_dot8_acc(xs[(7*(K/64)+b)*16+1],q0_0.y,i0_7);
  i0_0=qcom_dot8_acc(xs[(0*(K/64)+b)*16+2],q0_0.z,i0_0);
  i0_1=qcom_dot8_acc(xs[(1*(K/64)+b)*16+2],q0_0.z,i0_1);
  i0_2=qcom_dot8_acc(xs[(2*(K/64)+b)*16+2],q0_0.z,i0_2);
  i0_3=qcom_dot8_acc(xs[(3*(K/64)+b)*16+2],q0_0.z,i0_3);
  i0_4=qcom_dot8_acc(xs[(4*(K/64)+b)*16+2],q0_0.z,i0_4);
  i0_5=qcom_dot8_acc(xs[(5*(K/64)+b)*16+2],q0_0.z,i0_5);
  i0_6=qcom_dot8_acc(xs[(6*(K/64)+b)*16+2],q0_0.z,i0_6);
  i0_7=qcom_dot8_acc(xs[(7*(K/64)+b)*16+2],q0_0.z,i0_7);
  i0_0=qcom_dot8_acc(xs[(0*(K/64)+b)*16+3],q0_0.w,i0_0);
  i0_1=qcom_dot8_acc(xs[(1*(K/64)+b)*16+3],q0_0.w,i0_1);
  i0_2=qcom_dot8_acc(xs[(2*(K/64)+b)*16+3],q0_0.w,i0_2);
  i0_3=qcom_dot8_acc(xs[(3*(K/64)+b)*16+3],q0_0.w,i0_3);
  i0_4=qcom_dot8_acc(xs[(4*(K/64)+b)*16+3],q0_0.w,i0_4);
  i0_5=qcom_dot8_acc(xs[(5*(K/64)+b)*16+3],q0_0.w,i0_5);
  i0_6=qcom_dot8_acc(xs[(6*(K/64)+b)*16+3],q0_0.w,i0_6);
  i0_7=qcom_dot8_acc(xs[(7*(K/64)+b)*16+3],q0_0.w,i0_7);
  i0_0=qcom_dot8_acc(xs[(0*(K/64)+b)*16+4],q0_1.x,i0_0);
  i0_1=qcom_dot8_acc(xs[(1*(K/64)+b)*16+4],q0_1.x,i0_1);
  i0_2=qcom_dot8_acc(xs[(2*(K/64)+b)*16+4],q0_1.x,i0_2);
  i0_3=qcom_dot8_acc(xs[(3*(K/64)+b)*16+4],q0_1.x,i0_3);
  i0_4=qcom_dot8_acc(xs[(4*(K/64)+b)*16+4],q0_1.x,i0_4);
  i0_5=qcom_dot8_acc(xs[(5*(K/64)+b)*16+4],q0_1.x,i0_5);
  i0_6=qcom_dot8_acc(xs[(6*(K/64)+b)*16+4],q0_1.x,i0_6);
  i0_7=qcom_dot8_acc(xs[(7*(K/64)+b)*16+4],q0_1.x,i0_7);
  i0_0=qcom_dot8_acc(xs[(0*(K/64)+b)*16+5],q0_1.y,i0_0);
  i0_1=qcom_dot8_acc(xs[(1*(K/64)+b)*16+5],q0_1.y,i0_1);
  i0_2=qcom_dot8_acc(xs[(2*(K/64)+b)*16+5],q0_1.y,i0_2);
  i0_3=qcom_dot8_acc(xs[(3*(K/64)+b)*16+5],q0_1.y,i0_3);
  i0_4=qcom_dot8_acc(xs[(4*(K/64)+b)*16+5],q0_1.y,i0_4);
  i0_5=qcom_dot8_acc(xs[(5*(K/64)+b)*16+5],q0_1.y,i0_5);
  i0_6=qcom_dot8_acc(xs[(6*(K/64)+b)*16+5],q0_1.y,i0_6);
  i0_7=qcom_dot8_acc(xs[(7*(K/64)+b)*16+5],q0_1.y,i0_7);
  i0_0=qcom_dot8_acc(xs[(0*(K/64)+b)*16+6],q0_1.z,i0_0);
  i0_1=qcom_dot8_acc(xs[(1*(K/64)+b)*16+6],q0_1.z,i0_1);
  i0_2=qcom_dot8_acc(xs[(2*(K/64)+b)*16+6],q0_1.z,i0_2);
  i0_3=qcom_dot8_acc(xs[(3*(K/64)+b)*16+6],q0_1.z,i0_3);
  i0_4=qcom_dot8_acc(xs[(4*(K/64)+b)*16+6],q0_1.z,i0_4);
  i0_5=qcom_dot8_acc(xs[(5*(K/64)+b)*16+6],q0_1.z,i0_5);
  i0_6=qcom_dot8_acc(xs[(6*(K/64)+b)*16+6],q0_1.z,i0_6);
  i0_7=qcom_dot8_acc(xs[(7*(K/64)+b)*16+6],q0_1.z,i0_7);
  i0_0=qcom_dot8_acc(xs[(0*(K/64)+b)*16+7],q0_1.w,i0_0);
  i0_1=qcom_dot8_acc(xs[(1*(K/64)+b)*16+7],q0_1.w,i0_1);
  i0_2=qcom_dot8_acc(xs[(2*(K/64)+b)*16+7],q0_1.w,i0_2);
  i0_3=qcom_dot8_acc(xs[(3*(K/64)+b)*16+7],q0_1.w,i0_3);
  i0_4=qcom_dot8_acc(xs[(4*(K/64)+b)*16+7],q0_1.w,i0_4);
  i0_5=qcom_dot8_acc(xs[(5*(K/64)+b)*16+7],q0_1.w,i0_5);
  i0_6=qcom_dot8_acc(xs[(6*(K/64)+b)*16+7],q0_1.w,i0_6);
  i0_7=qcom_dot8_acc(xs[(7*(K/64)+b)*16+7],q0_1.w,i0_7);
  i0_0=qcom_dot8_acc(xs[(0*(K/64)+b)*16+8],q0_2.x,i0_0);
  i0_1=qcom_dot8_acc(xs[(1*(K/64)+b)*16+8],q0_2.x,i0_1);
  i0_2=qcom_dot8_acc(xs[(2*(K/64)+b)*16+8],q0_2.x,i0_2);
  i0_3=qcom_dot8_acc(xs[(3*(K/64)+b)*16+8],q0_2.x,i0_3);
  i0_4=qcom_dot8_acc(xs[(4*(K/64)+b)*16+8],q0_2.x,i0_4);
  i0_5=qcom_dot8_acc(xs[(5*(K/64)+b)*16+8],q0_2.x,i0_5);
  i0_6=qcom_dot8_acc(xs[(6*(K/64)+b)*16+8],q0_2.x,i0_6);
  i0_7=qcom_dot8_acc(xs[(7*(K/64)+b)*16+8],q0_2.x,i0_7);
  i0_0=qcom_dot8_acc(xs[(0*(K/64)+b)*16+9],q0_2.y,i0_0);
  i0_1=qcom_dot8_acc(xs[(1*(K/64)+b)*16+9],q0_2.y,i0_1);
  i0_2=qcom_dot8_acc(xs[(2*(K/64)+b)*16+9],q0_2.y,i0_2);
  i0_3=qcom_dot8_acc(xs[(3*(K/64)+b)*16+9],q0_2.y,i0_3);
  i0_4=qcom_dot8_acc(xs[(4*(K/64)+b)*16+9],q0_2.y,i0_4);
  i0_5=qcom_dot8_acc(xs[(5*(K/64)+b)*16+9],q0_2.y,i0_5);
  i0_6=qcom_dot8_acc(xs[(6*(K/64)+b)*16+9],q0_2.y,i0_6);
  i0_7=qcom_dot8_acc(xs[(7*(K/64)+b)*16+9],q0_2.y,i0_7);
  i0_0=qcom_dot8_acc(xs[(0*(K/64)+b)*16+10],q0_2.z,i0_0);
  i0_1=qcom_dot8_acc(xs[(1*(K/64)+b)*16+10],q0_2.z,i0_1);
  i0_2=qcom_dot8_acc(xs[(2*(K/64)+b)*16+10],q0_2.z,i0_2);
  i0_3=qcom_dot8_acc(xs[(3*(K/64)+b)*16+10],q0_2.z,i0_3);
  i0_4=qcom_dot8_acc(xs[(4*(K/64)+b)*16+10],q0_2.z,i0_4);
  i0_5=qcom_dot8_acc(xs[(5*(K/64)+b)*16+10],q0_2.z,i0_5);
  i0_6=qcom_dot8_acc(xs[(6*(K/64)+b)*16+10],q0_2.z,i0_6);
  i0_7=qcom_dot8_acc(xs[(7*(K/64)+b)*16+10],q0_2.z,i0_7);
  i0_0=qcom_dot8_acc(xs[(0*(K/64)+b)*16+11],q0_2.w,i0_0);
  i0_1=qcom_dot8_acc(xs[(1*(K/64)+b)*16+11],q0_2.w,i0_1);
  i0_2=qcom_dot8_acc(xs[(2*(K/64)+b)*16+11],q0_2.w,i0_2);
  i0_3=qcom_dot8_acc(xs[(3*(K/64)+b)*16+11],q0_2.w,i0_3);
  i0_4=qcom_dot8_acc(xs[(4*(K/64)+b)*16+11],q0_2.w,i0_4);
  i0_5=qcom_dot8_acc(xs[(5*(K/64)+b)*16+11],q0_2.w,i0_5);
  i0_6=qcom_dot8_acc(xs[(6*(K/64)+b)*16+11],q0_2.w,i0_6);
  i0_7=qcom_dot8_acc(xs[(7*(K/64)+b)*16+11],q0_2.w,i0_7);
  i0_0=qcom_dot8_acc(xs[(0*(K/64)+b)*16+12],q0_3.x,i0_0);
  i0_1=qcom_dot8_acc(xs[(1*(K/64)+b)*16+12],q0_3.x,i0_1);
  i0_2=qcom_dot8_acc(xs[(2*(K/64)+b)*16+12],q0_3.x,i0_2);
  i0_3=qcom_dot8_acc(xs[(3*(K/64)+b)*16+12],q0_3.x,i0_3);
  i0_4=qcom_dot8_acc(xs[(4*(K/64)+b)*16+12],q0_3.x,i0_4);
  i0_5=qcom_dot8_acc(xs[(5*(K/64)+b)*16+12],q0_3.x,i0_5);
  i0_6=qcom_dot8_acc(xs[(6*(K/64)+b)*16+12],q0_3.x,i0_6);
  i0_7=qcom_dot8_acc(xs[(7*(K/64)+b)*16+12],q0_3.x,i0_7);
  i0_0=qcom_dot8_acc(xs[(0*(K/64)+b)*16+13],q0_3.y,i0_0);
  i0_1=qcom_dot8_acc(xs[(1*(K/64)+b)*16+13],q0_3.y,i0_1);
  i0_2=qcom_dot8_acc(xs[(2*(K/64)+b)*16+13],q0_3.y,i0_2);
  i0_3=qcom_dot8_acc(xs[(3*(K/64)+b)*16+13],q0_3.y,i0_3);
  i0_4=qcom_dot8_acc(xs[(4*(K/64)+b)*16+13],q0_3.y,i0_4);
  i0_5=qcom_dot8_acc(xs[(5*(K/64)+b)*16+13],q0_3.y,i0_5);
  i0_6=qcom_dot8_acc(xs[(6*(K/64)+b)*16+13],q0_3.y,i0_6);
  i0_7=qcom_dot8_acc(xs[(7*(K/64)+b)*16+13],q0_3.y,i0_7);
  i0_0=qcom_dot8_acc(xs[(0*(K/64)+b)*16+14],q0_3.z,i0_0);
  i0_1=qcom_dot8_acc(xs[(1*(K/64)+b)*16+14],q0_3.z,i0_1);
  i0_2=qcom_dot8_acc(xs[(2*(K/64)+b)*16+14],q0_3.z,i0_2);
  i0_3=qcom_dot8_acc(xs[(3*(K/64)+b)*16+14],q0_3.z,i0_3);
  i0_4=qcom_dot8_acc(xs[(4*(K/64)+b)*16+14],q0_3.z,i0_4);
  i0_5=qcom_dot8_acc(xs[(5*(K/64)+b)*16+14],q0_3.z,i0_5);
  i0_6=qcom_dot8_acc(xs[(6*(K/64)+b)*16+14],q0_3.z,i0_6);
  i0_7=qcom_dot8_acc(xs[(7*(K/64)+b)*16+14],q0_3.z,i0_7);
  i0_0=qcom_dot8_acc(xs[(0*(K/64)+b)*16+15],q0_3.w,i0_0);
  i0_1=qcom_dot8_acc(xs[(1*(K/64)+b)*16+15],q0_3.w,i0_1);
  i0_2=qcom_dot8_acc(xs[(2*(K/64)+b)*16+15],q0_3.w,i0_2);
  i0_3=qcom_dot8_acc(xs[(3*(K/64)+b)*16+15],q0_3.w,i0_3);
  i0_4=qcom_dot8_acc(xs[(4*(K/64)+b)*16+15],q0_3.w,i0_4);
  i0_5=qcom_dot8_acc(xs[(5*(K/64)+b)*16+15],q0_3.w,i0_5);
  i0_6=qcom_dot8_acc(xs[(6*(K/64)+b)*16+15],q0_3.w,i0_6);
  i0_7=qcom_dot8_acc(xs[(7*(K/64)+b)*16+15],q0_3.w,i0_7);
  { float2 xd=XD[0*(K/64)+b];
    acc0_0=mad(dm0.x*xd.x,(float)i0_0,mad(dm0.y,xd.y,acc0_0));
  }
  { float2 xd=XD[1*(K/64)+b];
    acc0_1=mad(dm0.x*xd.x,(float)i0_1,mad(dm0.y,xd.y,acc0_1));
  }
  { float2 xd=XD[2*(K/64)+b];
    acc0_2=mad(dm0.x*xd.x,(float)i0_2,mad(dm0.y,xd.y,acc0_2));
  }
  { float2 xd=XD[3*(K/64)+b];
    acc0_3=mad(dm0.x*xd.x,(float)i0_3,mad(dm0.y,xd.y,acc0_3));
  }
  { float2 xd=XD[4*(K/64)+b];
    acc0_4=mad(dm0.x*xd.x,(float)i0_4,mad(dm0.y,xd.y,acc0_4));
  }
  { float2 xd=XD[5*(K/64)+b];
    acc0_5=mad(dm0.x*xd.x,(float)i0_5,mad(dm0.y,xd.y,acc0_5));
  }
  { float2 xd=XD[6*(K/64)+b];
    acc0_6=mad(dm0.x*xd.x,(float)i0_6,mad(dm0.y,xd.y,acc0_6));
  }
  { float2 xd=XD[7*(K/64)+b];
    acc0_7=mad(dm0.x*xd.x,(float)i0_7,mad(dm0.y,xd.y,acc0_7));
  }
 }
 Y[0*M+0*MR+t]=acc0_0;
 Y[1*M+0*MR+t]=acc0_1;
 Y[2*M+0*MR+t]=acc0_2;
 Y[3*M+0*MR+t]=acc0_3;
 Y[4*M+0*MR+t]=acc0_4;
 Y[5*M+0*MR+t]=acc0_5;
 Y[6*M+0*MR+t]=acc0_6;
 Y[7*M+0*MR+t]=acc0_7;
}
__kernel void empty(__global float* y){}
__kernel void stream(__global const uint4* restrict W, __global uint* restrict Y, int C){ const int t=get_global_id(0),T=get_global_size(0); uint4 s=(uint4)0; for(int c=0;c<C;c++) s^=W[c*T+t]; Y[t]=s.x^s.y^s.z^s.w; }
