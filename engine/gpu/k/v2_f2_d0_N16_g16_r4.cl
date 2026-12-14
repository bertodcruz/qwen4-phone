#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#ifndef XQ
#define XQ __constant
#endif
#define MR (M/4)
__kernel __attribute__((reqd_work_group_size(WGS,1,1))) void gemm(__global const uint4* restrict W, XQ const uint4* restrict X, __global const half2* restrict DM, __global float* restrict Y, XQ const float2* restrict XD){
 const int ng=get_global_id(0)%1, t=get_global_id(0)/1; X+=ng*16*(K/64)*8; Y+=ng*16*M; XD+=ng*16*(K/64);
 float acc0_0=0.f,acc0_1=0.f,acc0_2=0.f,acc0_3=0.f,acc0_4=0.f,acc0_5=0.f,acc0_6=0.f,acc0_7=0.f,acc0_8=0.f,acc0_9=0.f,acc0_10=0.f,acc0_11=0.f,acc0_12=0.f,acc0_13=0.f,acc0_14=0.f,acc0_15=0.f;
 float acc1_0=0.f,acc1_1=0.f,acc1_2=0.f,acc1_3=0.f,acc1_4=0.f,acc1_5=0.f,acc1_6=0.f,acc1_7=0.f,acc1_8=0.f,acc1_9=0.f,acc1_10=0.f,acc1_11=0.f,acc1_12=0.f,acc1_13=0.f,acc1_14=0.f,acc1_15=0.f;
 float acc2_0=0.f,acc2_1=0.f,acc2_2=0.f,acc2_3=0.f,acc2_4=0.f,acc2_5=0.f,acc2_6=0.f,acc2_7=0.f,acc2_8=0.f,acc2_9=0.f,acc2_10=0.f,acc2_11=0.f,acc2_12=0.f,acc2_13=0.f,acc2_14=0.f,acc2_15=0.f;
 float acc3_0=0.f,acc3_1=0.f,acc3_2=0.f,acc3_3=0.f,acc3_4=0.f,acc3_5=0.f,acc3_6=0.f,acc3_7=0.f,acc3_8=0.f,acc3_9=0.f,acc3_10=0.f,acc3_11=0.f,acc3_12=0.f,acc3_13=0.f,acc3_14=0.f,acc3_15=0.f;
 for(int b=0;b<K/64;b++){
  float2 dm0=convert_float2(DM[b*M+0*MR+t]);
  uint4 v0_0=W[(b*M+0*MR+t)*2];
  uint4 v0_1=W[(b*M+0*MR+t)*2+1];
  float2 dm1=convert_float2(DM[b*M+1*MR+t]);
  uint4 v1_0=W[(b*M+1*MR+t)*2];
  uint4 v1_1=W[(b*M+1*MR+t)*2+1];
  float2 dm2=convert_float2(DM[b*M+2*MR+t]);
  uint4 v2_0=W[(b*M+2*MR+t)*2];
  uint4 v2_1=W[(b*M+2*MR+t)*2+1];
  float2 dm3=convert_float2(DM[b*M+3*MR+t]);
  uint4 v3_0=W[(b*M+3*MR+t)*2];
  uint4 v3_1=W[(b*M+3*MR+t)*2+1];
  half8 h0_0=as_half8(((v0_0>>0)&(uint4)0x000F000Fu)|(uint4)0x64006400u)-(half8)1024;
  half8 h0_4=as_half8(((v0_1>>0)&(uint4)0x000F000Fu)|(uint4)0x64006400u)-(half8)1024;
  half8 h0_1=as_half8(((v0_0>>4)&(uint4)0x000F000Fu)|(uint4)0x64006400u)-(half8)1024;
  half8 h0_5=as_half8(((v0_1>>4)&(uint4)0x000F000Fu)|(uint4)0x64006400u)-(half8)1024;
  half8 h0_2=as_half8(((v0_0>>8)&(uint4)0x000F000Fu)|(uint4)0x64006400u)-(half8)1024;
  half8 h0_6=as_half8(((v0_1>>8)&(uint4)0x000F000Fu)|(uint4)0x64006400u)-(half8)1024;
  half8 h0_3=as_half8(((v0_0>>12)&(uint4)0x000F000Fu)|(uint4)0x64006400u)-(half8)1024;
  half8 h0_7=as_half8(((v0_1>>12)&(uint4)0x000F000Fu)|(uint4)0x64006400u)-(half8)1024;
  half8 h1_0=as_half8(((v1_0>>0)&(uint4)0x000F000Fu)|(uint4)0x64006400u)-(half8)1024;
  half8 h1_4=as_half8(((v1_1>>0)&(uint4)0x000F000Fu)|(uint4)0x64006400u)-(half8)1024;
  half8 h1_1=as_half8(((v1_0>>4)&(uint4)0x000F000Fu)|(uint4)0x64006400u)-(half8)1024;
  half8 h1_5=as_half8(((v1_1>>4)&(uint4)0x000F000Fu)|(uint4)0x64006400u)-(half8)1024;
  half8 h1_2=as_half8(((v1_0>>8)&(uint4)0x000F000Fu)|(uint4)0x64006400u)-(half8)1024;
  half8 h1_6=as_half8(((v1_1>>8)&(uint4)0x000F000Fu)|(uint4)0x64006400u)-(half8)1024;
  half8 h1_3=as_half8(((v1_0>>12)&(uint4)0x000F000Fu)|(uint4)0x64006400u)-(half8)1024;
  half8 h1_7=as_half8(((v1_1>>12)&(uint4)0x000F000Fu)|(uint4)0x64006400u)-(half8)1024;
  half8 h2_0=as_half8(((v2_0>>0)&(uint4)0x000F000Fu)|(uint4)0x64006400u)-(half8)1024;
  half8 h2_4=as_half8(((v2_1>>0)&(uint4)0x000F000Fu)|(uint4)0x64006400u)-(half8)1024;
  half8 h2_1=as_half8(((v2_0>>4)&(uint4)0x000F000Fu)|(uint4)0x64006400u)-(half8)1024;
  half8 h2_5=as_half8(((v2_1>>4)&(uint4)0x000F000Fu)|(uint4)0x64006400u)-(half8)1024;
  half8 h2_2=as_half8(((v2_0>>8)&(uint4)0x000F000Fu)|(uint4)0x64006400u)-(half8)1024;
  half8 h2_6=as_half8(((v2_1>>8)&(uint4)0x000F000Fu)|(uint4)0x64006400u)-(half8)1024;
  half8 h2_3=as_half8(((v2_0>>12)&(uint4)0x000F000Fu)|(uint4)0x64006400u)-(half8)1024;
  half8 h2_7=as_half8(((v2_1>>12)&(uint4)0x000F000Fu)|(uint4)0x64006400u)-(half8)1024;
  half8 h3_0=as_half8(((v3_0>>0)&(uint4)0x000F000Fu)|(uint4)0x64006400u)-(half8)1024;
  half8 h3_4=as_half8(((v3_1>>0)&(uint4)0x000F000Fu)|(uint4)0x64006400u)-(half8)1024;
  half8 h3_1=as_half8(((v3_0>>4)&(uint4)0x000F000Fu)|(uint4)0x64006400u)-(half8)1024;
  half8 h3_5=as_half8(((v3_1>>4)&(uint4)0x000F000Fu)|(uint4)0x64006400u)-(half8)1024;
  half8 h3_2=as_half8(((v3_0>>8)&(uint4)0x000F000Fu)|(uint4)0x64006400u)-(half8)1024;
  half8 h3_6=as_half8(((v3_1>>8)&(uint4)0x000F000Fu)|(uint4)0x64006400u)-(half8)1024;
  half8 h3_3=as_half8(((v3_0>>12)&(uint4)0x000F000Fu)|(uint4)0x64006400u)-(half8)1024;
  half8 h3_7=as_half8(((v3_1>>12)&(uint4)0x000F000Fu)|(uint4)0x64006400u)-(half8)1024;
  XQ const half8* xh=(XQ const half8*)X;
  { float2 xd=XD[0*(K/64)+b];
    half4 a0=(half4)0;
    half4 a1=(half4)0;
    half4 a2=(half4)0;
    half4 a3=(half4)0;
    { half8 x=xh[(0*(K/64)+b)*8+0];
      a0=mad(h0_0.lo,x.lo,mad(h0_0.hi,x.hi,a0));
      a1=mad(h1_0.lo,x.lo,mad(h1_0.hi,x.hi,a1));
      a2=mad(h2_0.lo,x.lo,mad(h2_0.hi,x.hi,a2));
      a3=mad(h3_0.lo,x.lo,mad(h3_0.hi,x.hi,a3));
    }
    { half8 x=xh[(0*(K/64)+b)*8+1];
      a0=mad(h0_1.lo,x.lo,mad(h0_1.hi,x.hi,a0));
      a1=mad(h1_1.lo,x.lo,mad(h1_1.hi,x.hi,a1));
      a2=mad(h2_1.lo,x.lo,mad(h2_1.hi,x.hi,a2));
      a3=mad(h3_1.lo,x.lo,mad(h3_1.hi,x.hi,a3));
    }
    { half8 x=xh[(0*(K/64)+b)*8+2];
      a0=mad(h0_2.lo,x.lo,mad(h0_2.hi,x.hi,a0));
      a1=mad(h1_2.lo,x.lo,mad(h1_2.hi,x.hi,a1));
      a2=mad(h2_2.lo,x.lo,mad(h2_2.hi,x.hi,a2));
      a3=mad(h3_2.lo,x.lo,mad(h3_2.hi,x.hi,a3));
    }
    { half8 x=xh[(0*(K/64)+b)*8+3];
      a0=mad(h0_3.lo,x.lo,mad(h0_3.hi,x.hi,a0));
      a1=mad(h1_3.lo,x.lo,mad(h1_3.hi,x.hi,a1));
      a2=mad(h2_3.lo,x.lo,mad(h2_3.hi,x.hi,a2));
      a3=mad(h3_3.lo,x.lo,mad(h3_3.hi,x.hi,a3));
    }
    { half8 x=xh[(0*(K/64)+b)*8+4];
      a0=mad(h0_4.lo,x.lo,mad(h0_4.hi,x.hi,a0));
      a1=mad(h1_4.lo,x.lo,mad(h1_4.hi,x.hi,a1));
      a2=mad(h2_4.lo,x.lo,mad(h2_4.hi,x.hi,a2));
      a3=mad(h3_4.lo,x.lo,mad(h3_4.hi,x.hi,a3));
    }
    { half8 x=xh[(0*(K/64)+b)*8+5];
      a0=mad(h0_5.lo,x.lo,mad(h0_5.hi,x.hi,a0));
      a1=mad(h1_5.lo,x.lo,mad(h1_5.hi,x.hi,a1));
      a2=mad(h2_5.lo,x.lo,mad(h2_5.hi,x.hi,a2));
      a3=mad(h3_5.lo,x.lo,mad(h3_5.hi,x.hi,a3));
    }
    { half8 x=xh[(0*(K/64)+b)*8+6];
      a0=mad(h0_6.lo,x.lo,mad(h0_6.hi,x.hi,a0));
      a1=mad(h1_6.lo,x.lo,mad(h1_6.hi,x.hi,a1));
      a2=mad(h2_6.lo,x.lo,mad(h2_6.hi,x.hi,a2));
      a3=mad(h3_6.lo,x.lo,mad(h3_6.hi,x.hi,a3));
    }
    { half8 x=xh[(0*(K/64)+b)*8+7];
      a0=mad(h0_7.lo,x.lo,mad(h0_7.hi,x.hi,a0));
      a1=mad(h1_7.lo,x.lo,mad(h1_7.hi,x.hi,a1));
      a2=mad(h2_7.lo,x.lo,mad(h2_7.hi,x.hi,a2));
      a3=mad(h3_7.lo,x.lo,mad(h3_7.hi,x.hi,a3));
    }
    acc0_0=mad(dm0.x,((float)a0.x+(float)a0.y)+((float)a0.z+(float)a0.w),mad(dm0.y,xd.y,acc0_0));
    acc1_0=mad(dm1.x,((float)a1.x+(float)a1.y)+((float)a1.z+(float)a1.w),mad(dm1.y,xd.y,acc1_0));
    acc2_0=mad(dm2.x,((float)a2.x+(float)a2.y)+((float)a2.z+(float)a2.w),mad(dm2.y,xd.y,acc2_0));
    acc3_0=mad(dm3.x,((float)a3.x+(float)a3.y)+((float)a3.z+(float)a3.w),mad(dm3.y,xd.y,acc3_0));
  }
  { float2 xd=XD[1*(K/64)+b];
    half4 a0=(half4)0;
    half4 a1=(half4)0;
    half4 a2=(half4)0;
    half4 a3=(half4)0;
    { half8 x=xh[(1*(K/64)+b)*8+0];
      a0=mad(h0_0.lo,x.lo,mad(h0_0.hi,x.hi,a0));
      a1=mad(h1_0.lo,x.lo,mad(h1_0.hi,x.hi,a1));
      a2=mad(h2_0.lo,x.lo,mad(h2_0.hi,x.hi,a2));
      a3=mad(h3_0.lo,x.lo,mad(h3_0.hi,x.hi,a3));
    }
    { half8 x=xh[(1*(K/64)+b)*8+1];
      a0=mad(h0_1.lo,x.lo,mad(h0_1.hi,x.hi,a0));
      a1=mad(h1_1.lo,x.lo,mad(h1_1.hi,x.hi,a1));
      a2=mad(h2_1.lo,x.lo,mad(h2_1.hi,x.hi,a2));
      a3=mad(h3_1.lo,x.lo,mad(h3_1.hi,x.hi,a3));
    }
    { half8 x=xh[(1*(K/64)+b)*8+2];
      a0=mad(h0_2.lo,x.lo,mad(h0_2.hi,x.hi,a0));
      a1=mad(h1_2.lo,x.lo,mad(h1_2.hi,x.hi,a1));
      a2=mad(h2_2.lo,x.lo,mad(h2_2.hi,x.hi,a2));
      a3=mad(h3_2.lo,x.lo,mad(h3_2.hi,x.hi,a3));
    }
    { half8 x=xh[(1*(K/64)+b)*8+3];
      a0=mad(h0_3.lo,x.lo,mad(h0_3.hi,x.hi,a0));
      a1=mad(h1_3.lo,x.lo,mad(h1_3.hi,x.hi,a1));
      a2=mad(h2_3.lo,x.lo,mad(h2_3.hi,x.hi,a2));
      a3=mad(h3_3.lo,x.lo,mad(h3_3.hi,x.hi,a3));
    }
    { half8 x=xh[(1*(K/64)+b)*8+4];
      a0=mad(h0_4.lo,x.lo,mad(h0_4.hi,x.hi,a0));
      a1=mad(h1_4.lo,x.lo,mad(h1_4.hi,x.hi,a1));
      a2=mad(h2_4.lo,x.lo,mad(h2_4.hi,x.hi,a2));
      a3=mad(h3_4.lo,x.lo,mad(h3_4.hi,x.hi,a3));
    }
    { half8 x=xh[(1*(K/64)+b)*8+5];
      a0=mad(h0_5.lo,x.lo,mad(h0_5.hi,x.hi,a0));
      a1=mad(h1_5.lo,x.lo,mad(h1_5.hi,x.hi,a1));
      a2=mad(h2_5.lo,x.lo,mad(h2_5.hi,x.hi,a2));
      a3=mad(h3_5.lo,x.lo,mad(h3_5.hi,x.hi,a3));
    }
    { half8 x=xh[(1*(K/64)+b)*8+6];
      a0=mad(h0_6.lo,x.lo,mad(h0_6.hi,x.hi,a0));
      a1=mad(h1_6.lo,x.lo,mad(h1_6.hi,x.hi,a1));
      a2=mad(h2_6.lo,x.lo,mad(h2_6.hi,x.hi,a2));
      a3=mad(h3_6.lo,x.lo,mad(h3_6.hi,x.hi,a3));
    }
    { half8 x=xh[(1*(K/64)+b)*8+7];
      a0=mad(h0_7.lo,x.lo,mad(h0_7.hi,x.hi,a0));
      a1=mad(h1_7.lo,x.lo,mad(h1_7.hi,x.hi,a1));
      a2=mad(h2_7.lo,x.lo,mad(h2_7.hi,x.hi,a2));
      a3=mad(h3_7.lo,x.lo,mad(h3_7.hi,x.hi,a3));
    }
    acc0_1=mad(dm0.x,((float)a0.x+(float)a0.y)+((float)a0.z+(float)a0.w),mad(dm0.y,xd.y,acc0_1));
    acc1_1=mad(dm1.x,((float)a1.x+(float)a1.y)+((float)a1.z+(float)a1.w),mad(dm1.y,xd.y,acc1_1));
    acc2_1=mad(dm2.x,((float)a2.x+(float)a2.y)+((float)a2.z+(float)a2.w),mad(dm2.y,xd.y,acc2_1));
    acc3_1=mad(dm3.x,((float)a3.x+(float)a3.y)+((float)a3.z+(float)a3.w),mad(dm3.y,xd.y,acc3_1));
  }
  { float2 xd=XD[2*(K/64)+b];
    half4 a0=(half4)0;
    half4 a1=(half4)0;
    half4 a2=(half4)0;
    half4 a3=(half4)0;
    { half8 x=xh[(2*(K/64)+b)*8+0];
      a0=mad(h0_0.lo,x.lo,mad(h0_0.hi,x.hi,a0));
      a1=mad(h1_0.lo,x.lo,mad(h1_0.hi,x.hi,a1));
      a2=mad(h2_0.lo,x.lo,mad(h2_0.hi,x.hi,a2));
      a3=mad(h3_0.lo,x.lo,mad(h3_0.hi,x.hi,a3));
    }
    { half8 x=xh[(2*(K/64)+b)*8+1];
      a0=mad(h0_1.lo,x.lo,mad(h0_1.hi,x.hi,a0));
      a1=mad(h1_1.lo,x.lo,mad(h1_1.hi,x.hi,a1));
      a2=mad(h2_1.lo,x.lo,mad(h2_1.hi,x.hi,a2));
      a3=mad(h3_1.lo,x.lo,mad(h3_1.hi,x.hi,a3));
    }
    { half8 x=xh[(2*(K/64)+b)*8+2];
      a0=mad(h0_2.lo,x.lo,mad(h0_2.hi,x.hi,a0));
      a1=mad(h1_2.lo,x.lo,mad(h1_2.hi,x.hi,a1));
      a2=mad(h2_2.lo,x.lo,mad(h2_2.hi,x.hi,a2));
      a3=mad(h3_2.lo,x.lo,mad(h3_2.hi,x.hi,a3));
    }
    { half8 x=xh[(2*(K/64)+b)*8+3];
      a0=mad(h0_3.lo,x.lo,mad(h0_3.hi,x.hi,a0));
      a1=mad(h1_3.lo,x.lo,mad(h1_3.hi,x.hi,a1));
      a2=mad(h2_3.lo,x.lo,mad(h2_3.hi,x.hi,a2));
      a3=mad(h3_3.lo,x.lo,mad(h3_3.hi,x.hi,a3));
    }
    { half8 x=xh[(2*(K/64)+b)*8+4];
      a0=mad(h0_4.lo,x.lo,mad(h0_4.hi,x.hi,a0));
      a1=mad(h1_4.lo,x.lo,mad(h1_4.hi,x.hi,a1));
      a2=mad(h2_4.lo,x.lo,mad(h2_4.hi,x.hi,a2));
      a3=mad(h3_4.lo,x.lo,mad(h3_4.hi,x.hi,a3));
    }
    { half8 x=xh[(2*(K/64)+b)*8+5];
      a0=mad(h0_5.lo,x.lo,mad(h0_5.hi,x.hi,a0));
      a1=mad(h1_5.lo,x.lo,mad(h1_5.hi,x.hi,a1));
      a2=mad(h2_5.lo,x.lo,mad(h2_5.hi,x.hi,a2));
      a3=mad(h3_5.lo,x.lo,mad(h3_5.hi,x.hi,a3));
    }
    { half8 x=xh[(2*(K/64)+b)*8+6];
      a0=mad(h0_6.lo,x.lo,mad(h0_6.hi,x.hi,a0));
      a1=mad(h1_6.lo,x.lo,mad(h1_6.hi,x.hi,a1));
      a2=mad(h2_6.lo,x.lo,mad(h2_6.hi,x.hi,a2));
      a3=mad(h3_6.lo,x.lo,mad(h3_6.hi,x.hi,a3));
    }
    { half8 x=xh[(2*(K/64)+b)*8+7];
      a0=mad(h0_7.lo,x.lo,mad(h0_7.hi,x.hi,a0));
      a1=mad(h1_7.lo,x.lo,mad(h1_7.hi,x.hi,a1));
      a2=mad(h2_7.lo,x.lo,mad(h2_7.hi,x.hi,a2));
      a3=mad(h3_7.lo,x.lo,mad(h3_7.hi,x.hi,a3));
    }
    acc0_2=mad(dm0.x,((float)a0.x+(float)a0.y)+((float)a0.z+(float)a0.w),mad(dm0.y,xd.y,acc0_2));
    acc1_2=mad(dm1.x,((float)a1.x+(float)a1.y)+((float)a1.z+(float)a1.w),mad(dm1.y,xd.y,acc1_2));
    acc2_2=mad(dm2.x,((float)a2.x+(float)a2.y)+((float)a2.z+(float)a2.w),mad(dm2.y,xd.y,acc2_2));
    acc3_2=mad(dm3.x,((float)a3.x+(float)a3.y)+((float)a3.z+(float)a3.w),mad(dm3.y,xd.y,acc3_2));
  }
  { float2 xd=XD[3*(K/64)+b];
    half4 a0=(half4)0;
    half4 a1=(half4)0;
    half4 a2=(half4)0;
    half4 a3=(half4)0;
    { half8 x=xh[(3*(K/64)+b)*8+0];
      a0=mad(h0_0.lo,x.lo,mad(h0_0.hi,x.hi,a0));
      a1=mad(h1_0.lo,x.lo,mad(h1_0.hi,x.hi,a1));
      a2=mad(h2_0.lo,x.lo,mad(h2_0.hi,x.hi,a2));
      a3=mad(h3_0.lo,x.lo,mad(h3_0.hi,x.hi,a3));
    }
    { half8 x=xh[(3*(K/64)+b)*8+1];
      a0=mad(h0_1.lo,x.lo,mad(h0_1.hi,x.hi,a0));
      a1=mad(h1_1.lo,x.lo,mad(h1_1.hi,x.hi,a1));
      a2=mad(h2_1.lo,x.lo,mad(h2_1.hi,x.hi,a2));
      a3=mad(h3_1.lo,x.lo,mad(h3_1.hi,x.hi,a3));
    }
    { half8 x=xh[(3*(K/64)+b)*8+2];
      a0=mad(h0_2.lo,x.lo,mad(h0_2.hi,x.hi,a0));
      a1=mad(h1_2.lo,x.lo,mad(h1_2.hi,x.hi,a1));
      a2=mad(h2_2.lo,x.lo,mad(h2_2.hi,x.hi,a2));
      a3=mad(h3_2.lo,x.lo,mad(h3_2.hi,x.hi,a3));
    }
    { half8 x=xh[(3*(K/64)+b)*8+3];
      a0=mad(h0_3.lo,x.lo,mad(h0_3.hi,x.hi,a0));
      a1=mad(h1_3.lo,x.lo,mad(h1_3.hi,x.hi,a1));
      a2=mad(h2_3.lo,x.lo,mad(h2_3.hi,x.hi,a2));
      a3=mad(h3_3.lo,x.lo,mad(h3_3.hi,x.hi,a3));
    }
    { half8 x=xh[(3*(K/64)+b)*8+4];
      a0=mad(h0_4.lo,x.lo,mad(h0_4.hi,x.hi,a0));
      a1=mad(h1_4.lo,x.lo,mad(h1_4.hi,x.hi,a1));
      a2=mad(h2_4.lo,x.lo,mad(h2_4.hi,x.hi,a2));
      a3=mad(h3_4.lo,x.lo,mad(h3_4.hi,x.hi,a3));
    }
    { half8 x=xh[(3*(K/64)+b)*8+5];
      a0=mad(h0_5.lo,x.lo,mad(h0_5.hi,x.hi,a0));
      a1=mad(h1_5.lo,x.lo,mad(h1_5.hi,x.hi,a1));
      a2=mad(h2_5.lo,x.lo,mad(h2_5.hi,x.hi,a2));
      a3=mad(h3_5.lo,x.lo,mad(h3_5.hi,x.hi,a3));
    }
    { half8 x=xh[(3*(K/64)+b)*8+6];
      a0=mad(h0_6.lo,x.lo,mad(h0_6.hi,x.hi,a0));
      a1=mad(h1_6.lo,x.lo,mad(h1_6.hi,x.hi,a1));
      a2=mad(h2_6.lo,x.lo,mad(h2_6.hi,x.hi,a2));
      a3=mad(h3_6.lo,x.lo,mad(h3_6.hi,x.hi,a3));
    }
    { half8 x=xh[(3*(K/64)+b)*8+7];
      a0=mad(h0_7.lo,x.lo,mad(h0_7.hi,x.hi,a0));
      a1=mad(h1_7.lo,x.lo,mad(h1_7.hi,x.hi,a1));
      a2=mad(h2_7.lo,x.lo,mad(h2_7.hi,x.hi,a2));
      a3=mad(h3_7.lo,x.lo,mad(h3_7.hi,x.hi,a3));
    }
    acc0_3=mad(dm0.x,((float)a0.x+(float)a0.y)+((float)a0.z+(float)a0.w),mad(dm0.y,xd.y,acc0_3));
    acc1_3=mad(dm1.x,((float)a1.x+(float)a1.y)+((float)a1.z+(float)a1.w),mad(dm1.y,xd.y,acc1_3));
    acc2_3=mad(dm2.x,((float)a2.x+(float)a2.y)+((float)a2.z+(float)a2.w),mad(dm2.y,xd.y,acc2_3));
    acc3_3=mad(dm3.x,((float)a3.x+(float)a3.y)+((float)a3.z+(float)a3.w),mad(dm3.y,xd.y,acc3_3));
  }
  { float2 xd=XD[4*(K/64)+b];
    half4 a0=(half4)0;
    half4 a1=(half4)0;
    half4 a2=(half4)0;
    half4 a3=(half4)0;
    { half8 x=xh[(4*(K/64)+b)*8+0];
      a0=mad(h0_0.lo,x.lo,mad(h0_0.hi,x.hi,a0));
      a1=mad(h1_0.lo,x.lo,mad(h1_0.hi,x.hi,a1));
      a2=mad(h2_0.lo,x.lo,mad(h2_0.hi,x.hi,a2));
      a3=mad(h3_0.lo,x.lo,mad(h3_0.hi,x.hi,a3));
    }
    { half8 x=xh[(4*(K/64)+b)*8+1];
      a0=mad(h0_1.lo,x.lo,mad(h0_1.hi,x.hi,a0));
      a1=mad(h1_1.lo,x.lo,mad(h1_1.hi,x.hi,a1));
      a2=mad(h2_1.lo,x.lo,mad(h2_1.hi,x.hi,a2));
      a3=mad(h3_1.lo,x.lo,mad(h3_1.hi,x.hi,a3));
    }
    { half8 x=xh[(4*(K/64)+b)*8+2];
      a0=mad(h0_2.lo,x.lo,mad(h0_2.hi,x.hi,a0));
      a1=mad(h1_2.lo,x.lo,mad(h1_2.hi,x.hi,a1));
      a2=mad(h2_2.lo,x.lo,mad(h2_2.hi,x.hi,a2));
      a3=mad(h3_2.lo,x.lo,mad(h3_2.hi,x.hi,a3));
    }
    { half8 x=xh[(4*(K/64)+b)*8+3];
      a0=mad(h0_3.lo,x.lo,mad(h0_3.hi,x.hi,a0));
      a1=mad(h1_3.lo,x.lo,mad(h1_3.hi,x.hi,a1));
      a2=mad(h2_3.lo,x.lo,mad(h2_3.hi,x.hi,a2));
      a3=mad(h3_3.lo,x.lo,mad(h3_3.hi,x.hi,a3));
    }
    { half8 x=xh[(4*(K/64)+b)*8+4];
      a0=mad(h0_4.lo,x.lo,mad(h0_4.hi,x.hi,a0));
      a1=mad(h1_4.lo,x.lo,mad(h1_4.hi,x.hi,a1));
      a2=mad(h2_4.lo,x.lo,mad(h2_4.hi,x.hi,a2));
      a3=mad(h3_4.lo,x.lo,mad(h3_4.hi,x.hi,a3));
    }
    { half8 x=xh[(4*(K/64)+b)*8+5];
      a0=mad(h0_5.lo,x.lo,mad(h0_5.hi,x.hi,a0));
      a1=mad(h1_5.lo,x.lo,mad(h1_5.hi,x.hi,a1));
      a2=mad(h2_5.lo,x.lo,mad(h2_5.hi,x.hi,a2));
      a3=mad(h3_5.lo,x.lo,mad(h3_5.hi,x.hi,a3));
    }
    { half8 x=xh[(4*(K/64)+b)*8+6];
      a0=mad(h0_6.lo,x.lo,mad(h0_6.hi,x.hi,a0));
      a1=mad(h1_6.lo,x.lo,mad(h1_6.hi,x.hi,a1));
      a2=mad(h2_6.lo,x.lo,mad(h2_6.hi,x.hi,a2));
      a3=mad(h3_6.lo,x.lo,mad(h3_6.hi,x.hi,a3));
    }
    { half8 x=xh[(4*(K/64)+b)*8+7];
      a0=mad(h0_7.lo,x.lo,mad(h0_7.hi,x.hi,a0));
      a1=mad(h1_7.lo,x.lo,mad(h1_7.hi,x.hi,a1));
      a2=mad(h2_7.lo,x.lo,mad(h2_7.hi,x.hi,a2));
      a3=mad(h3_7.lo,x.lo,mad(h3_7.hi,x.hi,a3));
    }
    acc0_4=mad(dm0.x,((float)a0.x+(float)a0.y)+((float)a0.z+(float)a0.w),mad(dm0.y,xd.y,acc0_4));
    acc1_4=mad(dm1.x,((float)a1.x+(float)a1.y)+((float)a1.z+(float)a1.w),mad(dm1.y,xd.y,acc1_4));
    acc2_4=mad(dm2.x,((float)a2.x+(float)a2.y)+((float)a2.z+(float)a2.w),mad(dm2.y,xd.y,acc2_4));
    acc3_4=mad(dm3.x,((float)a3.x+(float)a3.y)+((float)a3.z+(float)a3.w),mad(dm3.y,xd.y,acc3_4));
  }
  { float2 xd=XD[5*(K/64)+b];
    half4 a0=(half4)0;
    half4 a1=(half4)0;
    half4 a2=(half4)0;
    half4 a3=(half4)0;
    { half8 x=xh[(5*(K/64)+b)*8+0];
      a0=mad(h0_0.lo,x.lo,mad(h0_0.hi,x.hi,a0));
      a1=mad(h1_0.lo,x.lo,mad(h1_0.hi,x.hi,a1));
      a2=mad(h2_0.lo,x.lo,mad(h2_0.hi,x.hi,a2));
      a3=mad(h3_0.lo,x.lo,mad(h3_0.hi,x.hi,a3));
    }
    { half8 x=xh[(5*(K/64)+b)*8+1];
      a0=mad(h0_1.lo,x.lo,mad(h0_1.hi,x.hi,a0));
      a1=mad(h1_1.lo,x.lo,mad(h1_1.hi,x.hi,a1));
      a2=mad(h2_1.lo,x.lo,mad(h2_1.hi,x.hi,a2));
      a3=mad(h3_1.lo,x.lo,mad(h3_1.hi,x.hi,a3));
    }
    { half8 x=xh[(5*(K/64)+b)*8+2];
      a0=mad(h0_2.lo,x.lo,mad(h0_2.hi,x.hi,a0));
      a1=mad(h1_2.lo,x.lo,mad(h1_2.hi,x.hi,a1));
      a2=mad(h2_2.lo,x.lo,mad(h2_2.hi,x.hi,a2));
      a3=mad(h3_2.lo,x.lo,mad(h3_2.hi,x.hi,a3));
    }
    { half8 x=xh[(5*(K/64)+b)*8+3];
      a0=mad(h0_3.lo,x.lo,mad(h0_3.hi,x.hi,a0));
      a1=mad(h1_3.lo,x.lo,mad(h1_3.hi,x.hi,a1));
      a2=mad(h2_3.lo,x.lo,mad(h2_3.hi,x.hi,a2));
      a3=mad(h3_3.lo,x.lo,mad(h3_3.hi,x.hi,a3));
    }
    { half8 x=xh[(5*(K/64)+b)*8+4];
      a0=mad(h0_4.lo,x.lo,mad(h0_4.hi,x.hi,a0));
      a1=mad(h1_4.lo,x.lo,mad(h1_4.hi,x.hi,a1));
      a2=mad(h2_4.lo,x.lo,mad(h2_4.hi,x.hi,a2));
      a3=mad(h3_4.lo,x.lo,mad(h3_4.hi,x.hi,a3));
    }
    { half8 x=xh[(5*(K/64)+b)*8+5];
      a0=mad(h0_5.lo,x.lo,mad(h0_5.hi,x.hi,a0));
      a1=mad(h1_5.lo,x.lo,mad(h1_5.hi,x.hi,a1));
      a2=mad(h2_5.lo,x.lo,mad(h2_5.hi,x.hi,a2));
      a3=mad(h3_5.lo,x.lo,mad(h3_5.hi,x.hi,a3));
    }
    { half8 x=xh[(5*(K/64)+b)*8+6];
      a0=mad(h0_6.lo,x.lo,mad(h0_6.hi,x.hi,a0));
      a1=mad(h1_6.lo,x.lo,mad(h1_6.hi,x.hi,a1));
      a2=mad(h2_6.lo,x.lo,mad(h2_6.hi,x.hi,a2));
      a3=mad(h3_6.lo,x.lo,mad(h3_6.hi,x.hi,a3));
    }
    { half8 x=xh[(5*(K/64)+b)*8+7];
      a0=mad(h0_7.lo,x.lo,mad(h0_7.hi,x.hi,a0));
      a1=mad(h1_7.lo,x.lo,mad(h1_7.hi,x.hi,a1));
      a2=mad(h2_7.lo,x.lo,mad(h2_7.hi,x.hi,a2));
      a3=mad(h3_7.lo,x.lo,mad(h3_7.hi,x.hi,a3));
    }
    acc0_5=mad(dm0.x,((float)a0.x+(float)a0.y)+((float)a0.z+(float)a0.w),mad(dm0.y,xd.y,acc0_5));
    acc1_5=mad(dm1.x,((float)a1.x+(float)a1.y)+((float)a1.z+(float)a1.w),mad(dm1.y,xd.y,acc1_5));
    acc2_5=mad(dm2.x,((float)a2.x+(float)a2.y)+((float)a2.z+(float)a2.w),mad(dm2.y,xd.y,acc2_5));
    acc3_5=mad(dm3.x,((float)a3.x+(float)a3.y)+((float)a3.z+(float)a3.w),mad(dm3.y,xd.y,acc3_5));
  }
  { float2 xd=XD[6*(K/64)+b];
    half4 a0=(half4)0;
    half4 a1=(half4)0;
    half4 a2=(half4)0;
    half4 a3=(half4)0;
    { half8 x=xh[(6*(K/64)+b)*8+0];
      a0=mad(h0_0.lo,x.lo,mad(h0_0.hi,x.hi,a0));
      a1=mad(h1_0.lo,x.lo,mad(h1_0.hi,x.hi,a1));
      a2=mad(h2_0.lo,x.lo,mad(h2_0.hi,x.hi,a2));
      a3=mad(h3_0.lo,x.lo,mad(h3_0.hi,x.hi,a3));
    }
    { half8 x=xh[(6*(K/64)+b)*8+1];
      a0=mad(h0_1.lo,x.lo,mad(h0_1.hi,x.hi,a0));
      a1=mad(h1_1.lo,x.lo,mad(h1_1.hi,x.hi,a1));
      a2=mad(h2_1.lo,x.lo,mad(h2_1.hi,x.hi,a2));
      a3=mad(h3_1.lo,x.lo,mad(h3_1.hi,x.hi,a3));
    }
    { half8 x=xh[(6*(K/64)+b)*8+2];
      a0=mad(h0_2.lo,x.lo,mad(h0_2.hi,x.hi,a0));
      a1=mad(h1_2.lo,x.lo,mad(h1_2.hi,x.hi,a1));
      a2=mad(h2_2.lo,x.lo,mad(h2_2.hi,x.hi,a2));
      a3=mad(h3_2.lo,x.lo,mad(h3_2.hi,x.hi,a3));
    }
    { half8 x=xh[(6*(K/64)+b)*8+3];
      a0=mad(h0_3.lo,x.lo,mad(h0_3.hi,x.hi,a0));
      a1=mad(h1_3.lo,x.lo,mad(h1_3.hi,x.hi,a1));
      a2=mad(h2_3.lo,x.lo,mad(h2_3.hi,x.hi,a2));
      a3=mad(h3_3.lo,x.lo,mad(h3_3.hi,x.hi,a3));
    }
    { half8 x=xh[(6*(K/64)+b)*8+4];
      a0=mad(h0_4.lo,x.lo,mad(h0_4.hi,x.hi,a0));
      a1=mad(h1_4.lo,x.lo,mad(h1_4.hi,x.hi,a1));
      a2=mad(h2_4.lo,x.lo,mad(h2_4.hi,x.hi,a2));
      a3=mad(h3_4.lo,x.lo,mad(h3_4.hi,x.hi,a3));
    }
    { half8 x=xh[(6*(K/64)+b)*8+5];
      a0=mad(h0_5.lo,x.lo,mad(h0_5.hi,x.hi,a0));
      a1=mad(h1_5.lo,x.lo,mad(h1_5.hi,x.hi,a1));
      a2=mad(h2_5.lo,x.lo,mad(h2_5.hi,x.hi,a2));
      a3=mad(h3_5.lo,x.lo,mad(h3_5.hi,x.hi,a3));
    }
    { half8 x=xh[(6*(K/64)+b)*8+6];
      a0=mad(h0_6.lo,x.lo,mad(h0_6.hi,x.hi,a0));
      a1=mad(h1_6.lo,x.lo,mad(h1_6.hi,x.hi,a1));
      a2=mad(h2_6.lo,x.lo,mad(h2_6.hi,x.hi,a2));
      a3=mad(h3_6.lo,x.lo,mad(h3_6.hi,x.hi,a3));
    }
    { half8 x=xh[(6*(K/64)+b)*8+7];
      a0=mad(h0_7.lo,x.lo,mad(h0_7.hi,x.hi,a0));
      a1=mad(h1_7.lo,x.lo,mad(h1_7.hi,x.hi,a1));
      a2=mad(h2_7.lo,x.lo,mad(h2_7.hi,x.hi,a2));
      a3=mad(h3_7.lo,x.lo,mad(h3_7.hi,x.hi,a3));
    }
    acc0_6=mad(dm0.x,((float)a0.x+(float)a0.y)+((float)a0.z+(float)a0.w),mad(dm0.y,xd.y,acc0_6));
    acc1_6=mad(dm1.x,((float)a1.x+(float)a1.y)+((float)a1.z+(float)a1.w),mad(dm1.y,xd.y,acc1_6));
    acc2_6=mad(dm2.x,((float)a2.x+(float)a2.y)+((float)a2.z+(float)a2.w),mad(dm2.y,xd.y,acc2_6));
    acc3_6=mad(dm3.x,((float)a3.x+(float)a3.y)+((float)a3.z+(float)a3.w),mad(dm3.y,xd.y,acc3_6));
  }
  { float2 xd=XD[7*(K/64)+b];
    half4 a0=(half4)0;
    half4 a1=(half4)0;
    half4 a2=(half4)0;
    half4 a3=(half4)0;
    { half8 x=xh[(7*(K/64)+b)*8+0];
      a0=mad(h0_0.lo,x.lo,mad(h0_0.hi,x.hi,a0));
      a1=mad(h1_0.lo,x.lo,mad(h1_0.hi,x.hi,a1));
      a2=mad(h2_0.lo,x.lo,mad(h2_0.hi,x.hi,a2));
      a3=mad(h3_0.lo,x.lo,mad(h3_0.hi,x.hi,a3));
    }
    { half8 x=xh[(7*(K/64)+b)*8+1];
      a0=mad(h0_1.lo,x.lo,mad(h0_1.hi,x.hi,a0));
      a1=mad(h1_1.lo,x.lo,mad(h1_1.hi,x.hi,a1));
      a2=mad(h2_1.lo,x.lo,mad(h2_1.hi,x.hi,a2));
      a3=mad(h3_1.lo,x.lo,mad(h3_1.hi,x.hi,a3));
    }
    { half8 x=xh[(7*(K/64)+b)*8+2];
      a0=mad(h0_2.lo,x.lo,mad(h0_2.hi,x.hi,a0));
      a1=mad(h1_2.lo,x.lo,mad(h1_2.hi,x.hi,a1));
      a2=mad(h2_2.lo,x.lo,mad(h2_2.hi,x.hi,a2));
      a3=mad(h3_2.lo,x.lo,mad(h3_2.hi,x.hi,a3));
    }
    { half8 x=xh[(7*(K/64)+b)*8+3];
      a0=mad(h0_3.lo,x.lo,mad(h0_3.hi,x.hi,a0));
      a1=mad(h1_3.lo,x.lo,mad(h1_3.hi,x.hi,a1));
      a2=mad(h2_3.lo,x.lo,mad(h2_3.hi,x.hi,a2));
      a3=mad(h3_3.lo,x.lo,mad(h3_3.hi,x.hi,a3));
    }
    { half8 x=xh[(7*(K/64)+b)*8+4];
      a0=mad(h0_4.lo,x.lo,mad(h0_4.hi,x.hi,a0));
      a1=mad(h1_4.lo,x.lo,mad(h1_4.hi,x.hi,a1));
      a2=mad(h2_4.lo,x.lo,mad(h2_4.hi,x.hi,a2));
      a3=mad(h3_4.lo,x.lo,mad(h3_4.hi,x.hi,a3));
    }
    { half8 x=xh[(7*(K/64)+b)*8+5];
      a0=mad(h0_5.lo,x.lo,mad(h0_5.hi,x.hi,a0));
      a1=mad(h1_5.lo,x.lo,mad(h1_5.hi,x.hi,a1));
      a2=mad(h2_5.lo,x.lo,mad(h2_5.hi,x.hi,a2));
      a3=mad(h3_5.lo,x.lo,mad(h3_5.hi,x.hi,a3));
    }
    { half8 x=xh[(7*(K/64)+b)*8+6];
      a0=mad(h0_6.lo,x.lo,mad(h0_6.hi,x.hi,a0));
      a1=mad(h1_6.lo,x.lo,mad(h1_6.hi,x.hi,a1));
      a2=mad(h2_6.lo,x.lo,mad(h2_6.hi,x.hi,a2));
      a3=mad(h3_6.lo,x.lo,mad(h3_6.hi,x.hi,a3));
    }
    { half8 x=xh[(7*(K/64)+b)*8+7];
      a0=mad(h0_7.lo,x.lo,mad(h0_7.hi,x.hi,a0));
      a1=mad(h1_7.lo,x.lo,mad(h1_7.hi,x.hi,a1));
      a2=mad(h2_7.lo,x.lo,mad(h2_7.hi,x.hi,a2));
      a3=mad(h3_7.lo,x.lo,mad(h3_7.hi,x.hi,a3));
    }
    acc0_7=mad(dm0.x,((float)a0.x+(float)a0.y)+((float)a0.z+(float)a0.w),mad(dm0.y,xd.y,acc0_7));
    acc1_7=mad(dm1.x,((float)a1.x+(float)a1.y)+((float)a1.z+(float)a1.w),mad(dm1.y,xd.y,acc1_7));
    acc2_7=mad(dm2.x,((float)a2.x+(float)a2.y)+((float)a2.z+(float)a2.w),mad(dm2.y,xd.y,acc2_7));
    acc3_7=mad(dm3.x,((float)a3.x+(float)a3.y)+((float)a3.z+(float)a3.w),mad(dm3.y,xd.y,acc3_7));
  }
  { float2 xd=XD[8*(K/64)+b];
    half4 a0=(half4)0;
    half4 a1=(half4)0;
    half4 a2=(half4)0;
    half4 a3=(half4)0;
    { half8 x=xh[(8*(K/64)+b)*8+0];
      a0=mad(h0_0.lo,x.lo,mad(h0_0.hi,x.hi,a0));
      a1=mad(h1_0.lo,x.lo,mad(h1_0.hi,x.hi,a1));
      a2=mad(h2_0.lo,x.lo,mad(h2_0.hi,x.hi,a2));
      a3=mad(h3_0.lo,x.lo,mad(h3_0.hi,x.hi,a3));
    }
    { half8 x=xh[(8*(K/64)+b)*8+1];
      a0=mad(h0_1.lo,x.lo,mad(h0_1.hi,x.hi,a0));
      a1=mad(h1_1.lo,x.lo,mad(h1_1.hi,x.hi,a1));
      a2=mad(h2_1.lo,x.lo,mad(h2_1.hi,x.hi,a2));
      a3=mad(h3_1.lo,x.lo,mad(h3_1.hi,x.hi,a3));
    }
    { half8 x=xh[(8*(K/64)+b)*8+2];
      a0=mad(h0_2.lo,x.lo,mad(h0_2.hi,x.hi,a0));
      a1=mad(h1_2.lo,x.lo,mad(h1_2.hi,x.hi,a1));
      a2=mad(h2_2.lo,x.lo,mad(h2_2.hi,x.hi,a2));
      a3=mad(h3_2.lo,x.lo,mad(h3_2.hi,x.hi,a3));
    }
    { half8 x=xh[(8*(K/64)+b)*8+3];
      a0=mad(h0_3.lo,x.lo,mad(h0_3.hi,x.hi,a0));
      a1=mad(h1_3.lo,x.lo,mad(h1_3.hi,x.hi,a1));
      a2=mad(h2_3.lo,x.lo,mad(h2_3.hi,x.hi,a2));
      a3=mad(h3_3.lo,x.lo,mad(h3_3.hi,x.hi,a3));
    }
    { half8 x=xh[(8*(K/64)+b)*8+4];
      a0=mad(h0_4.lo,x.lo,mad(h0_4.hi,x.hi,a0));
      a1=mad(h1_4.lo,x.lo,mad(h1_4.hi,x.hi,a1));
      a2=mad(h2_4.lo,x.lo,mad(h2_4.hi,x.hi,a2));
      a3=mad(h3_4.lo,x.lo,mad(h3_4.hi,x.hi,a3));
    }
    { half8 x=xh[(8*(K/64)+b)*8+5];
      a0=mad(h0_5.lo,x.lo,mad(h0_5.hi,x.hi,a0));
      a1=mad(h1_5.lo,x.lo,mad(h1_5.hi,x.hi,a1));
      a2=mad(h2_5.lo,x.lo,mad(h2_5.hi,x.hi,a2));
      a3=mad(h3_5.lo,x.lo,mad(h3_5.hi,x.hi,a3));
    }
    { half8 x=xh[(8*(K/64)+b)*8+6];
      a0=mad(h0_6.lo,x.lo,mad(h0_6.hi,x.hi,a0));
      a1=mad(h1_6.lo,x.lo,mad(h1_6.hi,x.hi,a1));
      a2=mad(h2_6.lo,x.lo,mad(h2_6.hi,x.hi,a2));
      a3=mad(h3_6.lo,x.lo,mad(h3_6.hi,x.hi,a3));
    }
    { half8 x=xh[(8*(K/64)+b)*8+7];
      a0=mad(h0_7.lo,x.lo,mad(h0_7.hi,x.hi,a0));
      a1=mad(h1_7.lo,x.lo,mad(h1_7.hi,x.hi,a1));
      a2=mad(h2_7.lo,x.lo,mad(h2_7.hi,x.hi,a2));
      a3=mad(h3_7.lo,x.lo,mad(h3_7.hi,x.hi,a3));
    }
    acc0_8=mad(dm0.x,((float)a0.x+(float)a0.y)+((float)a0.z+(float)a0.w),mad(dm0.y,xd.y,acc0_8));
    acc1_8=mad(dm1.x,((float)a1.x+(float)a1.y)+((float)a1.z+(float)a1.w),mad(dm1.y,xd.y,acc1_8));
    acc2_8=mad(dm2.x,((float)a2.x+(float)a2.y)+((float)a2.z+(float)a2.w),mad(dm2.y,xd.y,acc2_8));
    acc3_8=mad(dm3.x,((float)a3.x+(float)a3.y)+((float)a3.z+(float)a3.w),mad(dm3.y,xd.y,acc3_8));
  }
  { float2 xd=XD[9*(K/64)+b];
    half4 a0=(half4)0;
    half4 a1=(half4)0;
    half4 a2=(half4)0;
    half4 a3=(half4)0;
    { half8 x=xh[(9*(K/64)+b)*8+0];
      a0=mad(h0_0.lo,x.lo,mad(h0_0.hi,x.hi,a0));
      a1=mad(h1_0.lo,x.lo,mad(h1_0.hi,x.hi,a1));
      a2=mad(h2_0.lo,x.lo,mad(h2_0.hi,x.hi,a2));
      a3=mad(h3_0.lo,x.lo,mad(h3_0.hi,x.hi,a3));
    }
    { half8 x=xh[(9*(K/64)+b)*8+1];
      a0=mad(h0_1.lo,x.lo,mad(h0_1.hi,x.hi,a0));
      a1=mad(h1_1.lo,x.lo,mad(h1_1.hi,x.hi,a1));
      a2=mad(h2_1.lo,x.lo,mad(h2_1.hi,x.hi,a2));
      a3=mad(h3_1.lo,x.lo,mad(h3_1.hi,x.hi,a3));
    }
    { half8 x=xh[(9*(K/64)+b)*8+2];
      a0=mad(h0_2.lo,x.lo,mad(h0_2.hi,x.hi,a0));
      a1=mad(h1_2.lo,x.lo,mad(h1_2.hi,x.hi,a1));
      a2=mad(h2_2.lo,x.lo,mad(h2_2.hi,x.hi,a2));
      a3=mad(h3_2.lo,x.lo,mad(h3_2.hi,x.hi,a3));
    }
    { half8 x=xh[(9*(K/64)+b)*8+3];
      a0=mad(h0_3.lo,x.lo,mad(h0_3.hi,x.hi,a0));
      a1=mad(h1_3.lo,x.lo,mad(h1_3.hi,x.hi,a1));
      a2=mad(h2_3.lo,x.lo,mad(h2_3.hi,x.hi,a2));
      a3=mad(h3_3.lo,x.lo,mad(h3_3.hi,x.hi,a3));
    }
    { half8 x=xh[(9*(K/64)+b)*8+4];
      a0=mad(h0_4.lo,x.lo,mad(h0_4.hi,x.hi,a0));
      a1=mad(h1_4.lo,x.lo,mad(h1_4.hi,x.hi,a1));
      a2=mad(h2_4.lo,x.lo,mad(h2_4.hi,x.hi,a2));
      a3=mad(h3_4.lo,x.lo,mad(h3_4.hi,x.hi,a3));
    }
    { half8 x=xh[(9*(K/64)+b)*8+5];
      a0=mad(h0_5.lo,x.lo,mad(h0_5.hi,x.hi,a0));
      a1=mad(h1_5.lo,x.lo,mad(h1_5.hi,x.hi,a1));
      a2=mad(h2_5.lo,x.lo,mad(h2_5.hi,x.hi,a2));
      a3=mad(h3_5.lo,x.lo,mad(h3_5.hi,x.hi,a3));
    }
    { half8 x=xh[(9*(K/64)+b)*8+6];
      a0=mad(h0_6.lo,x.lo,mad(h0_6.hi,x.hi,a0));
      a1=mad(h1_6.lo,x.lo,mad(h1_6.hi,x.hi,a1));
      a2=mad(h2_6.lo,x.lo,mad(h2_6.hi,x.hi,a2));
      a3=mad(h3_6.lo,x.lo,mad(h3_6.hi,x.hi,a3));
    }
    { half8 x=xh[(9*(K/64)+b)*8+7];
      a0=mad(h0_7.lo,x.lo,mad(h0_7.hi,x.hi,a0));
      a1=mad(h1_7.lo,x.lo,mad(h1_7.hi,x.hi,a1));
      a2=mad(h2_7.lo,x.lo,mad(h2_7.hi,x.hi,a2));
      a3=mad(h3_7.lo,x.lo,mad(h3_7.hi,x.hi,a3));
    }
    acc0_9=mad(dm0.x,((float)a0.x+(float)a0.y)+((float)a0.z+(float)a0.w),mad(dm0.y,xd.y,acc0_9));
    acc1_9=mad(dm1.x,((float)a1.x+(float)a1.y)+((float)a1.z+(float)a1.w),mad(dm1.y,xd.y,acc1_9));
    acc2_9=mad(dm2.x,((float)a2.x+(float)a2.y)+((float)a2.z+(float)a2.w),mad(dm2.y,xd.y,acc2_9));
    acc3_9=mad(dm3.x,((float)a3.x+(float)a3.y)+((float)a3.z+(float)a3.w),mad(dm3.y,xd.y,acc3_9));
  }
  { float2 xd=XD[10*(K/64)+b];
    half4 a0=(half4)0;
    half4 a1=(half4)0;
    half4 a2=(half4)0;
    half4 a3=(half4)0;
    { half8 x=xh[(10*(K/64)+b)*8+0];
      a0=mad(h0_0.lo,x.lo,mad(h0_0.hi,x.hi,a0));
      a1=mad(h1_0.lo,x.lo,mad(h1_0.hi,x.hi,a1));
      a2=mad(h2_0.lo,x.lo,mad(h2_0.hi,x.hi,a2));
      a3=mad(h3_0.lo,x.lo,mad(h3_0.hi,x.hi,a3));
    }
    { half8 x=xh[(10*(K/64)+b)*8+1];
      a0=mad(h0_1.lo,x.lo,mad(h0_1.hi,x.hi,a0));
      a1=mad(h1_1.lo,x.lo,mad(h1_1.hi,x.hi,a1));
      a2=mad(h2_1.lo,x.lo,mad(h2_1.hi,x.hi,a2));
      a3=mad(h3_1.lo,x.lo,mad(h3_1.hi,x.hi,a3));
    }
    { half8 x=xh[(10*(K/64)+b)*8+2];
      a0=mad(h0_2.lo,x.lo,mad(h0_2.hi,x.hi,a0));
      a1=mad(h1_2.lo,x.lo,mad(h1_2.hi,x.hi,a1));
      a2=mad(h2_2.lo,x.lo,mad(h2_2.hi,x.hi,a2));
      a3=mad(h3_2.lo,x.lo,mad(h3_2.hi,x.hi,a3));
    }
    { half8 x=xh[(10*(K/64)+b)*8+3];
      a0=mad(h0_3.lo,x.lo,mad(h0_3.hi,x.hi,a0));
      a1=mad(h1_3.lo,x.lo,mad(h1_3.hi,x.hi,a1));
      a2=mad(h2_3.lo,x.lo,mad(h2_3.hi,x.hi,a2));
      a3=mad(h3_3.lo,x.lo,mad(h3_3.hi,x.hi,a3));
    }
    { half8 x=xh[(10*(K/64)+b)*8+4];
      a0=mad(h0_4.lo,x.lo,mad(h0_4.hi,x.hi,a0));
      a1=mad(h1_4.lo,x.lo,mad(h1_4.hi,x.hi,a1));
      a2=mad(h2_4.lo,x.lo,mad(h2_4.hi,x.hi,a2));
      a3=mad(h3_4.lo,x.lo,mad(h3_4.hi,x.hi,a3));
    }
    { half8 x=xh[(10*(K/64)+b)*8+5];
      a0=mad(h0_5.lo,x.lo,mad(h0_5.hi,x.hi,a0));
      a1=mad(h1_5.lo,x.lo,mad(h1_5.hi,x.hi,a1));
      a2=mad(h2_5.lo,x.lo,mad(h2_5.hi,x.hi,a2));
      a3=mad(h3_5.lo,x.lo,mad(h3_5.hi,x.hi,a3));
    }
    { half8 x=xh[(10*(K/64)+b)*8+6];
      a0=mad(h0_6.lo,x.lo,mad(h0_6.hi,x.hi,a0));
      a1=mad(h1_6.lo,x.lo,mad(h1_6.hi,x.hi,a1));
      a2=mad(h2_6.lo,x.lo,mad(h2_6.hi,x.hi,a2));
      a3=mad(h3_6.lo,x.lo,mad(h3_6.hi,x.hi,a3));
    }
    { half8 x=xh[(10*(K/64)+b)*8+7];
      a0=mad(h0_7.lo,x.lo,mad(h0_7.hi,x.hi,a0));
      a1=mad(h1_7.lo,x.lo,mad(h1_7.hi,x.hi,a1));
      a2=mad(h2_7.lo,x.lo,mad(h2_7.hi,x.hi,a2));
      a3=mad(h3_7.lo,x.lo,mad(h3_7.hi,x.hi,a3));
    }
    acc0_10=mad(dm0.x,((float)a0.x+(float)a0.y)+((float)a0.z+(float)a0.w),mad(dm0.y,xd.y,acc0_10));
    acc1_10=mad(dm1.x,((float)a1.x+(float)a1.y)+((float)a1.z+(float)a1.w),mad(dm1.y,xd.y,acc1_10));
    acc2_10=mad(dm2.x,((float)a2.x+(float)a2.y)+((float)a2.z+(float)a2.w),mad(dm2.y,xd.y,acc2_10));
    acc3_10=mad(dm3.x,((float)a3.x+(float)a3.y)+((float)a3.z+(float)a3.w),mad(dm3.y,xd.y,acc3_10));
  }
  { float2 xd=XD[11*(K/64)+b];
    half4 a0=(half4)0;
    half4 a1=(half4)0;
    half4 a2=(half4)0;
    half4 a3=(half4)0;
    { half8 x=xh[(11*(K/64)+b)*8+0];
      a0=mad(h0_0.lo,x.lo,mad(h0_0.hi,x.hi,a0));
      a1=mad(h1_0.lo,x.lo,mad(h1_0.hi,x.hi,a1));
      a2=mad(h2_0.lo,x.lo,mad(h2_0.hi,x.hi,a2));
      a3=mad(h3_0.lo,x.lo,mad(h3_0.hi,x.hi,a3));
    }
    { half8 x=xh[(11*(K/64)+b)*8+1];
      a0=mad(h0_1.lo,x.lo,mad(h0_1.hi,x.hi,a0));
      a1=mad(h1_1.lo,x.lo,mad(h1_1.hi,x.hi,a1));
      a2=mad(h2_1.lo,x.lo,mad(h2_1.hi,x.hi,a2));
      a3=mad(h3_1.lo,x.lo,mad(h3_1.hi,x.hi,a3));
    }
    { half8 x=xh[(11*(K/64)+b)*8+2];
      a0=mad(h0_2.lo,x.lo,mad(h0_2.hi,x.hi,a0));
      a1=mad(h1_2.lo,x.lo,mad(h1_2.hi,x.hi,a1));
      a2=mad(h2_2.lo,x.lo,mad(h2_2.hi,x.hi,a2));
      a3=mad(h3_2.lo,x.lo,mad(h3_2.hi,x.hi,a3));
    }
    { half8 x=xh[(11*(K/64)+b)*8+3];
      a0=mad(h0_3.lo,x.lo,mad(h0_3.hi,x.hi,a0));
      a1=mad(h1_3.lo,x.lo,mad(h1_3.hi,x.hi,a1));
      a2=mad(h2_3.lo,x.lo,mad(h2_3.hi,x.hi,a2));
      a3=mad(h3_3.lo,x.lo,mad(h3_3.hi,x.hi,a3));
    }
    { half8 x=xh[(11*(K/64)+b)*8+4];
      a0=mad(h0_4.lo,x.lo,mad(h0_4.hi,x.hi,a0));
      a1=mad(h1_4.lo,x.lo,mad(h1_4.hi,x.hi,a1));
      a2=mad(h2_4.lo,x.lo,mad(h2_4.hi,x.hi,a2));
      a3=mad(h3_4.lo,x.lo,mad(h3_4.hi,x.hi,a3));
    }
    { half8 x=xh[(11*(K/64)+b)*8+5];
      a0=mad(h0_5.lo,x.lo,mad(h0_5.hi,x.hi,a0));
      a1=mad(h1_5.lo,x.lo,mad(h1_5.hi,x.hi,a1));
      a2=mad(h2_5.lo,x.lo,mad(h2_5.hi,x.hi,a2));
      a3=mad(h3_5.lo,x.lo,mad(h3_5.hi,x.hi,a3));
    }
    { half8 x=xh[(11*(K/64)+b)*8+6];
      a0=mad(h0_6.lo,x.lo,mad(h0_6.hi,x.hi,a0));
      a1=mad(h1_6.lo,x.lo,mad(h1_6.hi,x.hi,a1));
      a2=mad(h2_6.lo,x.lo,mad(h2_6.hi,x.hi,a2));
      a3=mad(h3_6.lo,x.lo,mad(h3_6.hi,x.hi,a3));
    }
    { half8 x=xh[(11*(K/64)+b)*8+7];
      a0=mad(h0_7.lo,x.lo,mad(h0_7.hi,x.hi,a0));
      a1=mad(h1_7.lo,x.lo,mad(h1_7.hi,x.hi,a1));
      a2=mad(h2_7.lo,x.lo,mad(h2_7.hi,x.hi,a2));
      a3=mad(h3_7.lo,x.lo,mad(h3_7.hi,x.hi,a3));
    }
    acc0_11=mad(dm0.x,((float)a0.x+(float)a0.y)+((float)a0.z+(float)a0.w),mad(dm0.y,xd.y,acc0_11));
    acc1_11=mad(dm1.x,((float)a1.x+(float)a1.y)+((float)a1.z+(float)a1.w),mad(dm1.y,xd.y,acc1_11));
    acc2_11=mad(dm2.x,((float)a2.x+(float)a2.y)+((float)a2.z+(float)a2.w),mad(dm2.y,xd.y,acc2_11));
    acc3_11=mad(dm3.x,((float)a3.x+(float)a3.y)+((float)a3.z+(float)a3.w),mad(dm3.y,xd.y,acc3_11));
  }
  { float2 xd=XD[12*(K/64)+b];
    half4 a0=(half4)0;
    half4 a1=(half4)0;
    half4 a2=(half4)0;
    half4 a3=(half4)0;
    { half8 x=xh[(12*(K/64)+b)*8+0];
      a0=mad(h0_0.lo,x.lo,mad(h0_0.hi,x.hi,a0));
      a1=mad(h1_0.lo,x.lo,mad(h1_0.hi,x.hi,a1));
      a2=mad(h2_0.lo,x.lo,mad(h2_0.hi,x.hi,a2));
      a3=mad(h3_0.lo,x.lo,mad(h3_0.hi,x.hi,a3));
    }
    { half8 x=xh[(12*(K/64)+b)*8+1];
      a0=mad(h0_1.lo,x.lo,mad(h0_1.hi,x.hi,a0));
      a1=mad(h1_1.lo,x.lo,mad(h1_1.hi,x.hi,a1));
      a2=mad(h2_1.lo,x.lo,mad(h2_1.hi,x.hi,a2));
      a3=mad(h3_1.lo,x.lo,mad(h3_1.hi,x.hi,a3));
    }
    { half8 x=xh[(12*(K/64)+b)*8+2];
      a0=mad(h0_2.lo,x.lo,mad(h0_2.hi,x.hi,a0));
      a1=mad(h1_2.lo,x.lo,mad(h1_2.hi,x.hi,a1));
      a2=mad(h2_2.lo,x.lo,mad(h2_2.hi,x.hi,a2));
      a3=mad(h3_2.lo,x.lo,mad(h3_2.hi,x.hi,a3));
    }
    { half8 x=xh[(12*(K/64)+b)*8+3];
      a0=mad(h0_3.lo,x.lo,mad(h0_3.hi,x.hi,a0));
      a1=mad(h1_3.lo,x.lo,mad(h1_3.hi,x.hi,a1));
      a2=mad(h2_3.lo,x.lo,mad(h2_3.hi,x.hi,a2));
      a3=mad(h3_3.lo,x.lo,mad(h3_3.hi,x.hi,a3));
    }
    { half8 x=xh[(12*(K/64)+b)*8+4];
      a0=mad(h0_4.lo,x.lo,mad(h0_4.hi,x.hi,a0));
      a1=mad(h1_4.lo,x.lo,mad(h1_4.hi,x.hi,a1));
      a2=mad(h2_4.lo,x.lo,mad(h2_4.hi,x.hi,a2));
      a3=mad(h3_4.lo,x.lo,mad(h3_4.hi,x.hi,a3));
    }
    { half8 x=xh[(12*(K/64)+b)*8+5];
      a0=mad(h0_5.lo,x.lo,mad(h0_5.hi,x.hi,a0));
      a1=mad(h1_5.lo,x.lo,mad(h1_5.hi,x.hi,a1));
      a2=mad(h2_5.lo,x.lo,mad(h2_5.hi,x.hi,a2));
      a3=mad(h3_5.lo,x.lo,mad(h3_5.hi,x.hi,a3));
    }
    { half8 x=xh[(12*(K/64)+b)*8+6];
      a0=mad(h0_6.lo,x.lo,mad(h0_6.hi,x.hi,a0));
      a1=mad(h1_6.lo,x.lo,mad(h1_6.hi,x.hi,a1));
      a2=mad(h2_6.lo,x.lo,mad(h2_6.hi,x.hi,a2));
      a3=mad(h3_6.lo,x.lo,mad(h3_6.hi,x.hi,a3));
    }
    { half8 x=xh[(12*(K/64)+b)*8+7];
      a0=mad(h0_7.lo,x.lo,mad(h0_7.hi,x.hi,a0));
      a1=mad(h1_7.lo,x.lo,mad(h1_7.hi,x.hi,a1));
      a2=mad(h2_7.lo,x.lo,mad(h2_7.hi,x.hi,a2));
      a3=mad(h3_7.lo,x.lo,mad(h3_7.hi,x.hi,a3));
    }
    acc0_12=mad(dm0.x,((float)a0.x+(float)a0.y)+((float)a0.z+(float)a0.w),mad(dm0.y,xd.y,acc0_12));
    acc1_12=mad(dm1.x,((float)a1.x+(float)a1.y)+((float)a1.z+(float)a1.w),mad(dm1.y,xd.y,acc1_12));
    acc2_12=mad(dm2.x,((float)a2.x+(float)a2.y)+((float)a2.z+(float)a2.w),mad(dm2.y,xd.y,acc2_12));
    acc3_12=mad(dm3.x,((float)a3.x+(float)a3.y)+((float)a3.z+(float)a3.w),mad(dm3.y,xd.y,acc3_12));
  }
  { float2 xd=XD[13*(K/64)+b];
    half4 a0=(half4)0;
    half4 a1=(half4)0;
    half4 a2=(half4)0;
    half4 a3=(half4)0;
    { half8 x=xh[(13*(K/64)+b)*8+0];
      a0=mad(h0_0.lo,x.lo,mad(h0_0.hi,x.hi,a0));
      a1=mad(h1_0.lo,x.lo,mad(h1_0.hi,x.hi,a1));
      a2=mad(h2_0.lo,x.lo,mad(h2_0.hi,x.hi,a2));
      a3=mad(h3_0.lo,x.lo,mad(h3_0.hi,x.hi,a3));
    }
    { half8 x=xh[(13*(K/64)+b)*8+1];
      a0=mad(h0_1.lo,x.lo,mad(h0_1.hi,x.hi,a0));
      a1=mad(h1_1.lo,x.lo,mad(h1_1.hi,x.hi,a1));
      a2=mad(h2_1.lo,x.lo,mad(h2_1.hi,x.hi,a2));
      a3=mad(h3_1.lo,x.lo,mad(h3_1.hi,x.hi,a3));
    }
    { half8 x=xh[(13*(K/64)+b)*8+2];
      a0=mad(h0_2.lo,x.lo,mad(h0_2.hi,x.hi,a0));
      a1=mad(h1_2.lo,x.lo,mad(h1_2.hi,x.hi,a1));
      a2=mad(h2_2.lo,x.lo,mad(h2_2.hi,x.hi,a2));
      a3=mad(h3_2.lo,x.lo,mad(h3_2.hi,x.hi,a3));
    }
    { half8 x=xh[(13*(K/64)+b)*8+3];
      a0=mad(h0_3.lo,x.lo,mad(h0_3.hi,x.hi,a0));
      a1=mad(h1_3.lo,x.lo,mad(h1_3.hi,x.hi,a1));
      a2=mad(h2_3.lo,x.lo,mad(h2_3.hi,x.hi,a2));
      a3=mad(h3_3.lo,x.lo,mad(h3_3.hi,x.hi,a3));
    }
    { half8 x=xh[(13*(K/64)+b)*8+4];
      a0=mad(h0_4.lo,x.lo,mad(h0_4.hi,x.hi,a0));
      a1=mad(h1_4.lo,x.lo,mad(h1_4.hi,x.hi,a1));
      a2=mad(h2_4.lo,x.lo,mad(h2_4.hi,x.hi,a2));
      a3=mad(h3_4.lo,x.lo,mad(h3_4.hi,x.hi,a3));
    }
    { half8 x=xh[(13*(K/64)+b)*8+5];
      a0=mad(h0_5.lo,x.lo,mad(h0_5.hi,x.hi,a0));
      a1=mad(h1_5.lo,x.lo,mad(h1_5.hi,x.hi,a1));
      a2=mad(h2_5.lo,x.lo,mad(h2_5.hi,x.hi,a2));
      a3=mad(h3_5.lo,x.lo,mad(h3_5.hi,x.hi,a3));
    }
    { half8 x=xh[(13*(K/64)+b)*8+6];
      a0=mad(h0_6.lo,x.lo,mad(h0_6.hi,x.hi,a0));
      a1=mad(h1_6.lo,x.lo,mad(h1_6.hi,x.hi,a1));
      a2=mad(h2_6.lo,x.lo,mad(h2_6.hi,x.hi,a2));
      a3=mad(h3_6.lo,x.lo,mad(h3_6.hi,x.hi,a3));
    }
    { half8 x=xh[(13*(K/64)+b)*8+7];
      a0=mad(h0_7.lo,x.lo,mad(h0_7.hi,x.hi,a0));
      a1=mad(h1_7.lo,x.lo,mad(h1_7.hi,x.hi,a1));
      a2=mad(h2_7.lo,x.lo,mad(h2_7.hi,x.hi,a2));
      a3=mad(h3_7.lo,x.lo,mad(h3_7.hi,x.hi,a3));
    }
    acc0_13=mad(dm0.x,((float)a0.x+(float)a0.y)+((float)a0.z+(float)a0.w),mad(dm0.y,xd.y,acc0_13));
    acc1_13=mad(dm1.x,((float)a1.x+(float)a1.y)+((float)a1.z+(float)a1.w),mad(dm1.y,xd.y,acc1_13));
    acc2_13=mad(dm2.x,((float)a2.x+(float)a2.y)+((float)a2.z+(float)a2.w),mad(dm2.y,xd.y,acc2_13));
    acc3_13=mad(dm3.x,((float)a3.x+(float)a3.y)+((float)a3.z+(float)a3.w),mad(dm3.y,xd.y,acc3_13));
  }
  { float2 xd=XD[14*(K/64)+b];
    half4 a0=(half4)0;
    half4 a1=(half4)0;
    half4 a2=(half4)0;
    half4 a3=(half4)0;
    { half8 x=xh[(14*(K/64)+b)*8+0];
      a0=mad(h0_0.lo,x.lo,mad(h0_0.hi,x.hi,a0));
      a1=mad(h1_0.lo,x.lo,mad(h1_0.hi,x.hi,a1));
      a2=mad(h2_0.lo,x.lo,mad(h2_0.hi,x.hi,a2));
      a3=mad(h3_0.lo,x.lo,mad(h3_0.hi,x.hi,a3));
    }
    { half8 x=xh[(14*(K/64)+b)*8+1];
      a0=mad(h0_1.lo,x.lo,mad(h0_1.hi,x.hi,a0));
      a1=mad(h1_1.lo,x.lo,mad(h1_1.hi,x.hi,a1));
      a2=mad(h2_1.lo,x.lo,mad(h2_1.hi,x.hi,a2));
      a3=mad(h3_1.lo,x.lo,mad(h3_1.hi,x.hi,a3));
    }
    { half8 x=xh[(14*(K/64)+b)*8+2];
      a0=mad(h0_2.lo,x.lo,mad(h0_2.hi,x.hi,a0));
      a1=mad(h1_2.lo,x.lo,mad(h1_2.hi,x.hi,a1));
      a2=mad(h2_2.lo,x.lo,mad(h2_2.hi,x.hi,a2));
      a3=mad(h3_2.lo,x.lo,mad(h3_2.hi,x.hi,a3));
    }
    { half8 x=xh[(14*(K/64)+b)*8+3];
      a0=mad(h0_3.lo,x.lo,mad(h0_3.hi,x.hi,a0));
      a1=mad(h1_3.lo,x.lo,mad(h1_3.hi,x.hi,a1));
      a2=mad(h2_3.lo,x.lo,mad(h2_3.hi,x.hi,a2));
      a3=mad(h3_3.lo,x.lo,mad(h3_3.hi,x.hi,a3));
    }
    { half8 x=xh[(14*(K/64)+b)*8+4];
      a0=mad(h0_4.lo,x.lo,mad(h0_4.hi,x.hi,a0));
      a1=mad(h1_4.lo,x.lo,mad(h1_4.hi,x.hi,a1));
      a2=mad(h2_4.lo,x.lo,mad(h2_4.hi,x.hi,a2));
      a3=mad(h3_4.lo,x.lo,mad(h3_4.hi,x.hi,a3));
    }
    { half8 x=xh[(14*(K/64)+b)*8+5];
      a0=mad(h0_5.lo,x.lo,mad(h0_5.hi,x.hi,a0));
      a1=mad(h1_5.lo,x.lo,mad(h1_5.hi,x.hi,a1));
      a2=mad(h2_5.lo,x.lo,mad(h2_5.hi,x.hi,a2));
      a3=mad(h3_5.lo,x.lo,mad(h3_5.hi,x.hi,a3));
    }
    { half8 x=xh[(14*(K/64)+b)*8+6];
      a0=mad(h0_6.lo,x.lo,mad(h0_6.hi,x.hi,a0));
      a1=mad(h1_6.lo,x.lo,mad(h1_6.hi,x.hi,a1));
      a2=mad(h2_6.lo,x.lo,mad(h2_6.hi,x.hi,a2));
      a3=mad(h3_6.lo,x.lo,mad(h3_6.hi,x.hi,a3));
    }
    { half8 x=xh[(14*(K/64)+b)*8+7];
      a0=mad(h0_7.lo,x.lo,mad(h0_7.hi,x.hi,a0));
      a1=mad(h1_7.lo,x.lo,mad(h1_7.hi,x.hi,a1));
      a2=mad(h2_7.lo,x.lo,mad(h2_7.hi,x.hi,a2));
      a3=mad(h3_7.lo,x.lo,mad(h3_7.hi,x.hi,a3));
    }
    acc0_14=mad(dm0.x,((float)a0.x+(float)a0.y)+((float)a0.z+(float)a0.w),mad(dm0.y,xd.y,acc0_14));
    acc1_14=mad(dm1.x,((float)a1.x+(float)a1.y)+((float)a1.z+(float)a1.w),mad(dm1.y,xd.y,acc1_14));
    acc2_14=mad(dm2.x,((float)a2.x+(float)a2.y)+((float)a2.z+(float)a2.w),mad(dm2.y,xd.y,acc2_14));
    acc3_14=mad(dm3.x,((float)a3.x+(float)a3.y)+((float)a3.z+(float)a3.w),mad(dm3.y,xd.y,acc3_14));
  }
  { float2 xd=XD[15*(K/64)+b];
    half4 a0=(half4)0;
    half4 a1=(half4)0;
    half4 a2=(half4)0;
    half4 a3=(half4)0;
    { half8 x=xh[(15*(K/64)+b)*8+0];
      a0=mad(h0_0.lo,x.lo,mad(h0_0.hi,x.hi,a0));
      a1=mad(h1_0.lo,x.lo,mad(h1_0.hi,x.hi,a1));
      a2=mad(h2_0.lo,x.lo,mad(h2_0.hi,x.hi,a2));
      a3=mad(h3_0.lo,x.lo,mad(h3_0.hi,x.hi,a3));
    }
    { half8 x=xh[(15*(K/64)+b)*8+1];
      a0=mad(h0_1.lo,x.lo,mad(h0_1.hi,x.hi,a0));
      a1=mad(h1_1.lo,x.lo,mad(h1_1.hi,x.hi,a1));
      a2=mad(h2_1.lo,x.lo,mad(h2_1.hi,x.hi,a2));
      a3=mad(h3_1.lo,x.lo,mad(h3_1.hi,x.hi,a3));
    }
    { half8 x=xh[(15*(K/64)+b)*8+2];
      a0=mad(h0_2.lo,x.lo,mad(h0_2.hi,x.hi,a0));
      a1=mad(h1_2.lo,x.lo,mad(h1_2.hi,x.hi,a1));
      a2=mad(h2_2.lo,x.lo,mad(h2_2.hi,x.hi,a2));
      a3=mad(h3_2.lo,x.lo,mad(h3_2.hi,x.hi,a3));
    }
    { half8 x=xh[(15*(K/64)+b)*8+3];
      a0=mad(h0_3.lo,x.lo,mad(h0_3.hi,x.hi,a0));
      a1=mad(h1_3.lo,x.lo,mad(h1_3.hi,x.hi,a1));
      a2=mad(h2_3.lo,x.lo,mad(h2_3.hi,x.hi,a2));
      a3=mad(h3_3.lo,x.lo,mad(h3_3.hi,x.hi,a3));
    }
    { half8 x=xh[(15*(K/64)+b)*8+4];
      a0=mad(h0_4.lo,x.lo,mad(h0_4.hi,x.hi,a0));
      a1=mad(h1_4.lo,x.lo,mad(h1_4.hi,x.hi,a1));
      a2=mad(h2_4.lo,x.lo,mad(h2_4.hi,x.hi,a2));
      a3=mad(h3_4.lo,x.lo,mad(h3_4.hi,x.hi,a3));
    }
    { half8 x=xh[(15*(K/64)+b)*8+5];
      a0=mad(h0_5.lo,x.lo,mad(h0_5.hi,x.hi,a0));
      a1=mad(h1_5.lo,x.lo,mad(h1_5.hi,x.hi,a1));
      a2=mad(h2_5.lo,x.lo,mad(h2_5.hi,x.hi,a2));
      a3=mad(h3_5.lo,x.lo,mad(h3_5.hi,x.hi,a3));
    }
    { half8 x=xh[(15*(K/64)+b)*8+6];
      a0=mad(h0_6.lo,x.lo,mad(h0_6.hi,x.hi,a0));
      a1=mad(h1_6.lo,x.lo,mad(h1_6.hi,x.hi,a1));
      a2=mad(h2_6.lo,x.lo,mad(h2_6.hi,x.hi,a2));
      a3=mad(h3_6.lo,x.lo,mad(h3_6.hi,x.hi,a3));
    }
    { half8 x=xh[(15*(K/64)+b)*8+7];
      a0=mad(h0_7.lo,x.lo,mad(h0_7.hi,x.hi,a0));
      a1=mad(h1_7.lo,x.lo,mad(h1_7.hi,x.hi,a1));
      a2=mad(h2_7.lo,x.lo,mad(h2_7.hi,x.hi,a2));
      a3=mad(h3_7.lo,x.lo,mad(h3_7.hi,x.hi,a3));
    }
    acc0_15=mad(dm0.x,((float)a0.x+(float)a0.y)+((float)a0.z+(float)a0.w),mad(dm0.y,xd.y,acc0_15));
    acc1_15=mad(dm1.x,((float)a1.x+(float)a1.y)+((float)a1.z+(float)a1.w),mad(dm1.y,xd.y,acc1_15));
    acc2_15=mad(dm2.x,((float)a2.x+(float)a2.y)+((float)a2.z+(float)a2.w),mad(dm2.y,xd.y,acc2_15));
    acc3_15=mad(dm3.x,((float)a3.x+(float)a3.y)+((float)a3.z+(float)a3.w),mad(dm3.y,xd.y,acc3_15));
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
 Y[8*M+0*MR+t]=acc0_8;
 Y[9*M+0*MR+t]=acc0_9;
 Y[10*M+0*MR+t]=acc0_10;
 Y[11*M+0*MR+t]=acc0_11;
 Y[12*M+0*MR+t]=acc0_12;
 Y[13*M+0*MR+t]=acc0_13;
 Y[14*M+0*MR+t]=acc0_14;
 Y[15*M+0*MR+t]=acc0_15;
 Y[0*M+1*MR+t]=acc1_0;
 Y[1*M+1*MR+t]=acc1_1;
 Y[2*M+1*MR+t]=acc1_2;
 Y[3*M+1*MR+t]=acc1_3;
 Y[4*M+1*MR+t]=acc1_4;
 Y[5*M+1*MR+t]=acc1_5;
 Y[6*M+1*MR+t]=acc1_6;
 Y[7*M+1*MR+t]=acc1_7;
 Y[8*M+1*MR+t]=acc1_8;
 Y[9*M+1*MR+t]=acc1_9;
 Y[10*M+1*MR+t]=acc1_10;
 Y[11*M+1*MR+t]=acc1_11;
 Y[12*M+1*MR+t]=acc1_12;
 Y[13*M+1*MR+t]=acc1_13;
 Y[14*M+1*MR+t]=acc1_14;
 Y[15*M+1*MR+t]=acc1_15;
 Y[0*M+2*MR+t]=acc2_0;
 Y[1*M+2*MR+t]=acc2_1;
 Y[2*M+2*MR+t]=acc2_2;
 Y[3*M+2*MR+t]=acc2_3;
 Y[4*M+2*MR+t]=acc2_4;
 Y[5*M+2*MR+t]=acc2_5;
 Y[6*M+2*MR+t]=acc2_6;
 Y[7*M+2*MR+t]=acc2_7;
 Y[8*M+2*MR+t]=acc2_8;
 Y[9*M+2*MR+t]=acc2_9;
 Y[10*M+2*MR+t]=acc2_10;
 Y[11*M+2*MR+t]=acc2_11;
 Y[12*M+2*MR+t]=acc2_12;
 Y[13*M+2*MR+t]=acc2_13;
 Y[14*M+2*MR+t]=acc2_14;
 Y[15*M+2*MR+t]=acc2_15;
 Y[0*M+3*MR+t]=acc3_0;
 Y[1*M+3*MR+t]=acc3_1;
 Y[2*M+3*MR+t]=acc3_2;
 Y[3*M+3*MR+t]=acc3_3;
 Y[4*M+3*MR+t]=acc3_4;
 Y[5*M+3*MR+t]=acc3_5;
 Y[6*M+3*MR+t]=acc3_6;
 Y[7*M+3*MR+t]=acc3_7;
 Y[8*M+3*MR+t]=acc3_8;
 Y[9*M+3*MR+t]=acc3_9;
 Y[10*M+3*MR+t]=acc3_10;
 Y[11*M+3*MR+t]=acc3_11;
 Y[12*M+3*MR+t]=acc3_12;
 Y[13*M+3*MR+t]=acc3_13;
 Y[14*M+3*MR+t]=acc3_14;
 Y[15*M+3*MR+t]=acc3_15;
}
__kernel void empty(__global float* y){}
__kernel void stream(__global const uint4* restrict W, __global uint* restrict Y, int C){ const int t=get_global_id(0),T=get_global_size(0); uint4 s=(uint4)0; for(int c=0;c<C;c++) s^=W[c*T+t]; Y[t]=s.x^s.y^s.z^s.w; }
