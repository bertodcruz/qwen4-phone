#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#ifndef XQ
#define XQ __constant
#endif
#define MR (M/4)
__kernel __attribute__((reqd_work_group_size(WGS,1,1))) void gemm(__global const uint4* restrict W, XQ const uint4* restrict X, __global const float2* restrict SW, __global float* restrict Y, XQ const float* restrict XS){
 const int ng=get_global_id(0)%1, t=get_global_id(0)/1; X+=ng*16*(K/16); Y+=ng*16*M; XS+=ng*16;
 int acc0_0=0,acc0_1=0,acc0_2=0,acc0_3=0,acc0_4=0,acc0_5=0,acc0_6=0,acc0_7=0,acc0_8=0,acc0_9=0,acc0_10=0,acc0_11=0,acc0_12=0,acc0_13=0,acc0_14=0,acc0_15=0;
 int acc1_0=0,acc1_1=0,acc1_2=0,acc1_3=0,acc1_4=0,acc1_5=0,acc1_6=0,acc1_7=0,acc1_8=0,acc1_9=0,acc1_10=0,acc1_11=0,acc1_12=0,acc1_13=0,acc1_14=0,acc1_15=0;
 int acc2_0=0,acc2_1=0,acc2_2=0,acc2_3=0,acc2_4=0,acc2_5=0,acc2_6=0,acc2_7=0,acc2_8=0,acc2_9=0,acc2_10=0,acc2_11=0,acc2_12=0,acc2_13=0,acc2_14=0,acc2_15=0;
 int acc3_0=0,acc3_1=0,acc3_2=0,acc3_3=0,acc3_4=0,acc3_5=0,acc3_6=0,acc3_7=0,acc3_8=0,acc3_9=0,acc3_10=0,acc3_11=0,acc3_12=0,acc3_13=0,acc3_14=0,acc3_15=0;
 for(int c=0;c<K/16;c++){
  uint4 w0=W[c*M+0*MR+t];
  uint4 w1=W[c*M+1*MR+t];
  uint4 w2=W[c*M+2*MR+t];
  uint4 w3=W[c*M+3*MR+t];
  short16 ws0=convert_short16(as_char16(w0));
  short16 ws1=convert_short16(as_char16(w1));
  short16 ws2=convert_short16(as_char16(w2));
  short16 ws3=convert_short16(as_char16(w3));
  { uint4 x=X[0*(K/16)+c];
    short16 xs=convert_short16(as_uchar16(x));
    { short16 p=ws0*xs; int8 q=convert_int8(p.lo)+convert_int8(p.hi); int4 s=q.lo+q.hi; acc0_0+=(s.x+s.y)+(s.z+s.w); }
    { short16 p=ws1*xs; int8 q=convert_int8(p.lo)+convert_int8(p.hi); int4 s=q.lo+q.hi; acc1_0+=(s.x+s.y)+(s.z+s.w); }
    { short16 p=ws2*xs; int8 q=convert_int8(p.lo)+convert_int8(p.hi); int4 s=q.lo+q.hi; acc2_0+=(s.x+s.y)+(s.z+s.w); }
    { short16 p=ws3*xs; int8 q=convert_int8(p.lo)+convert_int8(p.hi); int4 s=q.lo+q.hi; acc3_0+=(s.x+s.y)+(s.z+s.w); }
  }
  { uint4 x=X[1*(K/16)+c];
    short16 xs=convert_short16(as_uchar16(x));
    { short16 p=ws0*xs; int8 q=convert_int8(p.lo)+convert_int8(p.hi); int4 s=q.lo+q.hi; acc0_1+=(s.x+s.y)+(s.z+s.w); }
    { short16 p=ws1*xs; int8 q=convert_int8(p.lo)+convert_int8(p.hi); int4 s=q.lo+q.hi; acc1_1+=(s.x+s.y)+(s.z+s.w); }
    { short16 p=ws2*xs; int8 q=convert_int8(p.lo)+convert_int8(p.hi); int4 s=q.lo+q.hi; acc2_1+=(s.x+s.y)+(s.z+s.w); }
    { short16 p=ws3*xs; int8 q=convert_int8(p.lo)+convert_int8(p.hi); int4 s=q.lo+q.hi; acc3_1+=(s.x+s.y)+(s.z+s.w); }
  }
  { uint4 x=X[2*(K/16)+c];
    short16 xs=convert_short16(as_uchar16(x));
    { short16 p=ws0*xs; int8 q=convert_int8(p.lo)+convert_int8(p.hi); int4 s=q.lo+q.hi; acc0_2+=(s.x+s.y)+(s.z+s.w); }
    { short16 p=ws1*xs; int8 q=convert_int8(p.lo)+convert_int8(p.hi); int4 s=q.lo+q.hi; acc1_2+=(s.x+s.y)+(s.z+s.w); }
    { short16 p=ws2*xs; int8 q=convert_int8(p.lo)+convert_int8(p.hi); int4 s=q.lo+q.hi; acc2_2+=(s.x+s.y)+(s.z+s.w); }
    { short16 p=ws3*xs; int8 q=convert_int8(p.lo)+convert_int8(p.hi); int4 s=q.lo+q.hi; acc3_2+=(s.x+s.y)+(s.z+s.w); }
  }
  { uint4 x=X[3*(K/16)+c];
    short16 xs=convert_short16(as_uchar16(x));
    { short16 p=ws0*xs; int8 q=convert_int8(p.lo)+convert_int8(p.hi); int4 s=q.lo+q.hi; acc0_3+=(s.x+s.y)+(s.z+s.w); }
    { short16 p=ws1*xs; int8 q=convert_int8(p.lo)+convert_int8(p.hi); int4 s=q.lo+q.hi; acc1_3+=(s.x+s.y)+(s.z+s.w); }
    { short16 p=ws2*xs; int8 q=convert_int8(p.lo)+convert_int8(p.hi); int4 s=q.lo+q.hi; acc2_3+=(s.x+s.y)+(s.z+s.w); }
    { short16 p=ws3*xs; int8 q=convert_int8(p.lo)+convert_int8(p.hi); int4 s=q.lo+q.hi; acc3_3+=(s.x+s.y)+(s.z+s.w); }
  }
  { uint4 x=X[4*(K/16)+c];
    short16 xs=convert_short16(as_uchar16(x));
    { short16 p=ws0*xs; int8 q=convert_int8(p.lo)+convert_int8(p.hi); int4 s=q.lo+q.hi; acc0_4+=(s.x+s.y)+(s.z+s.w); }
    { short16 p=ws1*xs; int8 q=convert_int8(p.lo)+convert_int8(p.hi); int4 s=q.lo+q.hi; acc1_4+=(s.x+s.y)+(s.z+s.w); }
    { short16 p=ws2*xs; int8 q=convert_int8(p.lo)+convert_int8(p.hi); int4 s=q.lo+q.hi; acc2_4+=(s.x+s.y)+(s.z+s.w); }
    { short16 p=ws3*xs; int8 q=convert_int8(p.lo)+convert_int8(p.hi); int4 s=q.lo+q.hi; acc3_4+=(s.x+s.y)+(s.z+s.w); }
  }
  { uint4 x=X[5*(K/16)+c];
    short16 xs=convert_short16(as_uchar16(x));
    { short16 p=ws0*xs; int8 q=convert_int8(p.lo)+convert_int8(p.hi); int4 s=q.lo+q.hi; acc0_5+=(s.x+s.y)+(s.z+s.w); }
    { short16 p=ws1*xs; int8 q=convert_int8(p.lo)+convert_int8(p.hi); int4 s=q.lo+q.hi; acc1_5+=(s.x+s.y)+(s.z+s.w); }
    { short16 p=ws2*xs; int8 q=convert_int8(p.lo)+convert_int8(p.hi); int4 s=q.lo+q.hi; acc2_5+=(s.x+s.y)+(s.z+s.w); }
    { short16 p=ws3*xs; int8 q=convert_int8(p.lo)+convert_int8(p.hi); int4 s=q.lo+q.hi; acc3_5+=(s.x+s.y)+(s.z+s.w); }
  }
  { uint4 x=X[6*(K/16)+c];
    short16 xs=convert_short16(as_uchar16(x));
    { short16 p=ws0*xs; int8 q=convert_int8(p.lo)+convert_int8(p.hi); int4 s=q.lo+q.hi; acc0_6+=(s.x+s.y)+(s.z+s.w); }
    { short16 p=ws1*xs; int8 q=convert_int8(p.lo)+convert_int8(p.hi); int4 s=q.lo+q.hi; acc1_6+=(s.x+s.y)+(s.z+s.w); }
    { short16 p=ws2*xs; int8 q=convert_int8(p.lo)+convert_int8(p.hi); int4 s=q.lo+q.hi; acc2_6+=(s.x+s.y)+(s.z+s.w); }
    { short16 p=ws3*xs; int8 q=convert_int8(p.lo)+convert_int8(p.hi); int4 s=q.lo+q.hi; acc3_6+=(s.x+s.y)+(s.z+s.w); }
  }
  { uint4 x=X[7*(K/16)+c];
    short16 xs=convert_short16(as_uchar16(x));
    { short16 p=ws0*xs; int8 q=convert_int8(p.lo)+convert_int8(p.hi); int4 s=q.lo+q.hi; acc0_7+=(s.x+s.y)+(s.z+s.w); }
    { short16 p=ws1*xs; int8 q=convert_int8(p.lo)+convert_int8(p.hi); int4 s=q.lo+q.hi; acc1_7+=(s.x+s.y)+(s.z+s.w); }
    { short16 p=ws2*xs; int8 q=convert_int8(p.lo)+convert_int8(p.hi); int4 s=q.lo+q.hi; acc2_7+=(s.x+s.y)+(s.z+s.w); }
    { short16 p=ws3*xs; int8 q=convert_int8(p.lo)+convert_int8(p.hi); int4 s=q.lo+q.hi; acc3_7+=(s.x+s.y)+(s.z+s.w); }
  }
  { uint4 x=X[8*(K/16)+c];
    short16 xs=convert_short16(as_uchar16(x));
    { short16 p=ws0*xs; int8 q=convert_int8(p.lo)+convert_int8(p.hi); int4 s=q.lo+q.hi; acc0_8+=(s.x+s.y)+(s.z+s.w); }
    { short16 p=ws1*xs; int8 q=convert_int8(p.lo)+convert_int8(p.hi); int4 s=q.lo+q.hi; acc1_8+=(s.x+s.y)+(s.z+s.w); }
    { short16 p=ws2*xs; int8 q=convert_int8(p.lo)+convert_int8(p.hi); int4 s=q.lo+q.hi; acc2_8+=(s.x+s.y)+(s.z+s.w); }
    { short16 p=ws3*xs; int8 q=convert_int8(p.lo)+convert_int8(p.hi); int4 s=q.lo+q.hi; acc3_8+=(s.x+s.y)+(s.z+s.w); }
  }
  { uint4 x=X[9*(K/16)+c];
    short16 xs=convert_short16(as_uchar16(x));
    { short16 p=ws0*xs; int8 q=convert_int8(p.lo)+convert_int8(p.hi); int4 s=q.lo+q.hi; acc0_9+=(s.x+s.y)+(s.z+s.w); }
    { short16 p=ws1*xs; int8 q=convert_int8(p.lo)+convert_int8(p.hi); int4 s=q.lo+q.hi; acc1_9+=(s.x+s.y)+(s.z+s.w); }
    { short16 p=ws2*xs; int8 q=convert_int8(p.lo)+convert_int8(p.hi); int4 s=q.lo+q.hi; acc2_9+=(s.x+s.y)+(s.z+s.w); }
    { short16 p=ws3*xs; int8 q=convert_int8(p.lo)+convert_int8(p.hi); int4 s=q.lo+q.hi; acc3_9+=(s.x+s.y)+(s.z+s.w); }
  }
  { uint4 x=X[10*(K/16)+c];
    short16 xs=convert_short16(as_uchar16(x));
    { short16 p=ws0*xs; int8 q=convert_int8(p.lo)+convert_int8(p.hi); int4 s=q.lo+q.hi; acc0_10+=(s.x+s.y)+(s.z+s.w); }
    { short16 p=ws1*xs; int8 q=convert_int8(p.lo)+convert_int8(p.hi); int4 s=q.lo+q.hi; acc1_10+=(s.x+s.y)+(s.z+s.w); }
    { short16 p=ws2*xs; int8 q=convert_int8(p.lo)+convert_int8(p.hi); int4 s=q.lo+q.hi; acc2_10+=(s.x+s.y)+(s.z+s.w); }
    { short16 p=ws3*xs; int8 q=convert_int8(p.lo)+convert_int8(p.hi); int4 s=q.lo+q.hi; acc3_10+=(s.x+s.y)+(s.z+s.w); }
  }
  { uint4 x=X[11*(K/16)+c];
    short16 xs=convert_short16(as_uchar16(x));
    { short16 p=ws0*xs; int8 q=convert_int8(p.lo)+convert_int8(p.hi); int4 s=q.lo+q.hi; acc0_11+=(s.x+s.y)+(s.z+s.w); }
    { short16 p=ws1*xs; int8 q=convert_int8(p.lo)+convert_int8(p.hi); int4 s=q.lo+q.hi; acc1_11+=(s.x+s.y)+(s.z+s.w); }
    { short16 p=ws2*xs; int8 q=convert_int8(p.lo)+convert_int8(p.hi); int4 s=q.lo+q.hi; acc2_11+=(s.x+s.y)+(s.z+s.w); }
    { short16 p=ws3*xs; int8 q=convert_int8(p.lo)+convert_int8(p.hi); int4 s=q.lo+q.hi; acc3_11+=(s.x+s.y)+(s.z+s.w); }
  }
  { uint4 x=X[12*(K/16)+c];
    short16 xs=convert_short16(as_uchar16(x));
    { short16 p=ws0*xs; int8 q=convert_int8(p.lo)+convert_int8(p.hi); int4 s=q.lo+q.hi; acc0_12+=(s.x+s.y)+(s.z+s.w); }
    { short16 p=ws1*xs; int8 q=convert_int8(p.lo)+convert_int8(p.hi); int4 s=q.lo+q.hi; acc1_12+=(s.x+s.y)+(s.z+s.w); }
    { short16 p=ws2*xs; int8 q=convert_int8(p.lo)+convert_int8(p.hi); int4 s=q.lo+q.hi; acc2_12+=(s.x+s.y)+(s.z+s.w); }
    { short16 p=ws3*xs; int8 q=convert_int8(p.lo)+convert_int8(p.hi); int4 s=q.lo+q.hi; acc3_12+=(s.x+s.y)+(s.z+s.w); }
  }
  { uint4 x=X[13*(K/16)+c];
    short16 xs=convert_short16(as_uchar16(x));
    { short16 p=ws0*xs; int8 q=convert_int8(p.lo)+convert_int8(p.hi); int4 s=q.lo+q.hi; acc0_13+=(s.x+s.y)+(s.z+s.w); }
    { short16 p=ws1*xs; int8 q=convert_int8(p.lo)+convert_int8(p.hi); int4 s=q.lo+q.hi; acc1_13+=(s.x+s.y)+(s.z+s.w); }
    { short16 p=ws2*xs; int8 q=convert_int8(p.lo)+convert_int8(p.hi); int4 s=q.lo+q.hi; acc2_13+=(s.x+s.y)+(s.z+s.w); }
    { short16 p=ws3*xs; int8 q=convert_int8(p.lo)+convert_int8(p.hi); int4 s=q.lo+q.hi; acc3_13+=(s.x+s.y)+(s.z+s.w); }
  }
  { uint4 x=X[14*(K/16)+c];
    short16 xs=convert_short16(as_uchar16(x));
    { short16 p=ws0*xs; int8 q=convert_int8(p.lo)+convert_int8(p.hi); int4 s=q.lo+q.hi; acc0_14+=(s.x+s.y)+(s.z+s.w); }
    { short16 p=ws1*xs; int8 q=convert_int8(p.lo)+convert_int8(p.hi); int4 s=q.lo+q.hi; acc1_14+=(s.x+s.y)+(s.z+s.w); }
    { short16 p=ws2*xs; int8 q=convert_int8(p.lo)+convert_int8(p.hi); int4 s=q.lo+q.hi; acc2_14+=(s.x+s.y)+(s.z+s.w); }
    { short16 p=ws3*xs; int8 q=convert_int8(p.lo)+convert_int8(p.hi); int4 s=q.lo+q.hi; acc3_14+=(s.x+s.y)+(s.z+s.w); }
  }
  { uint4 x=X[15*(K/16)+c];
    short16 xs=convert_short16(as_uchar16(x));
    { short16 p=ws0*xs; int8 q=convert_int8(p.lo)+convert_int8(p.hi); int4 s=q.lo+q.hi; acc0_15+=(s.x+s.y)+(s.z+s.w); }
    { short16 p=ws1*xs; int8 q=convert_int8(p.lo)+convert_int8(p.hi); int4 s=q.lo+q.hi; acc1_15+=(s.x+s.y)+(s.z+s.w); }
    { short16 p=ws2*xs; int8 q=convert_int8(p.lo)+convert_int8(p.hi); int4 s=q.lo+q.hi; acc2_15+=(s.x+s.y)+(s.z+s.w); }
    { short16 p=ws3*xs; int8 q=convert_int8(p.lo)+convert_int8(p.hi); int4 s=q.lo+q.hi; acc3_15+=(s.x+s.y)+(s.z+s.w); }
  }
 }
 { float2 sw=SW[0*MR+t];
   Y[0*M+0*MR+t]=sw.x*XS[0]*(float)(acc0_0-128*(int)sw.y);
   Y[1*M+0*MR+t]=sw.x*XS[1]*(float)(acc0_1-128*(int)sw.y);
   Y[2*M+0*MR+t]=sw.x*XS[2]*(float)(acc0_2-128*(int)sw.y);
   Y[3*M+0*MR+t]=sw.x*XS[3]*(float)(acc0_3-128*(int)sw.y);
   Y[4*M+0*MR+t]=sw.x*XS[4]*(float)(acc0_4-128*(int)sw.y);
   Y[5*M+0*MR+t]=sw.x*XS[5]*(float)(acc0_5-128*(int)sw.y);
   Y[6*M+0*MR+t]=sw.x*XS[6]*(float)(acc0_6-128*(int)sw.y);
   Y[7*M+0*MR+t]=sw.x*XS[7]*(float)(acc0_7-128*(int)sw.y);
   Y[8*M+0*MR+t]=sw.x*XS[8]*(float)(acc0_8-128*(int)sw.y);
   Y[9*M+0*MR+t]=sw.x*XS[9]*(float)(acc0_9-128*(int)sw.y);
   Y[10*M+0*MR+t]=sw.x*XS[10]*(float)(acc0_10-128*(int)sw.y);
   Y[11*M+0*MR+t]=sw.x*XS[11]*(float)(acc0_11-128*(int)sw.y);
   Y[12*M+0*MR+t]=sw.x*XS[12]*(float)(acc0_12-128*(int)sw.y);
   Y[13*M+0*MR+t]=sw.x*XS[13]*(float)(acc0_13-128*(int)sw.y);
   Y[14*M+0*MR+t]=sw.x*XS[14]*(float)(acc0_14-128*(int)sw.y);
   Y[15*M+0*MR+t]=sw.x*XS[15]*(float)(acc0_15-128*(int)sw.y);
 }
 { float2 sw=SW[1*MR+t];
   Y[0*M+1*MR+t]=sw.x*XS[0]*(float)(acc1_0-128*(int)sw.y);
   Y[1*M+1*MR+t]=sw.x*XS[1]*(float)(acc1_1-128*(int)sw.y);
   Y[2*M+1*MR+t]=sw.x*XS[2]*(float)(acc1_2-128*(int)sw.y);
   Y[3*M+1*MR+t]=sw.x*XS[3]*(float)(acc1_3-128*(int)sw.y);
   Y[4*M+1*MR+t]=sw.x*XS[4]*(float)(acc1_4-128*(int)sw.y);
   Y[5*M+1*MR+t]=sw.x*XS[5]*(float)(acc1_5-128*(int)sw.y);
   Y[6*M+1*MR+t]=sw.x*XS[6]*(float)(acc1_6-128*(int)sw.y);
   Y[7*M+1*MR+t]=sw.x*XS[7]*(float)(acc1_7-128*(int)sw.y);
   Y[8*M+1*MR+t]=sw.x*XS[8]*(float)(acc1_8-128*(int)sw.y);
   Y[9*M+1*MR+t]=sw.x*XS[9]*(float)(acc1_9-128*(int)sw.y);
   Y[10*M+1*MR+t]=sw.x*XS[10]*(float)(acc1_10-128*(int)sw.y);
   Y[11*M+1*MR+t]=sw.x*XS[11]*(float)(acc1_11-128*(int)sw.y);
   Y[12*M+1*MR+t]=sw.x*XS[12]*(float)(acc1_12-128*(int)sw.y);
   Y[13*M+1*MR+t]=sw.x*XS[13]*(float)(acc1_13-128*(int)sw.y);
   Y[14*M+1*MR+t]=sw.x*XS[14]*(float)(acc1_14-128*(int)sw.y);
   Y[15*M+1*MR+t]=sw.x*XS[15]*(float)(acc1_15-128*(int)sw.y);
 }
 { float2 sw=SW[2*MR+t];
   Y[0*M+2*MR+t]=sw.x*XS[0]*(float)(acc2_0-128*(int)sw.y);
   Y[1*M+2*MR+t]=sw.x*XS[1]*(float)(acc2_1-128*(int)sw.y);
   Y[2*M+2*MR+t]=sw.x*XS[2]*(float)(acc2_2-128*(int)sw.y);
   Y[3*M+2*MR+t]=sw.x*XS[3]*(float)(acc2_3-128*(int)sw.y);
   Y[4*M+2*MR+t]=sw.x*XS[4]*(float)(acc2_4-128*(int)sw.y);
   Y[5*M+2*MR+t]=sw.x*XS[5]*(float)(acc2_5-128*(int)sw.y);
   Y[6*M+2*MR+t]=sw.x*XS[6]*(float)(acc2_6-128*(int)sw.y);
   Y[7*M+2*MR+t]=sw.x*XS[7]*(float)(acc2_7-128*(int)sw.y);
   Y[8*M+2*MR+t]=sw.x*XS[8]*(float)(acc2_8-128*(int)sw.y);
   Y[9*M+2*MR+t]=sw.x*XS[9]*(float)(acc2_9-128*(int)sw.y);
   Y[10*M+2*MR+t]=sw.x*XS[10]*(float)(acc2_10-128*(int)sw.y);
   Y[11*M+2*MR+t]=sw.x*XS[11]*(float)(acc2_11-128*(int)sw.y);
   Y[12*M+2*MR+t]=sw.x*XS[12]*(float)(acc2_12-128*(int)sw.y);
   Y[13*M+2*MR+t]=sw.x*XS[13]*(float)(acc2_13-128*(int)sw.y);
   Y[14*M+2*MR+t]=sw.x*XS[14]*(float)(acc2_14-128*(int)sw.y);
   Y[15*M+2*MR+t]=sw.x*XS[15]*(float)(acc2_15-128*(int)sw.y);
 }
 { float2 sw=SW[3*MR+t];
   Y[0*M+3*MR+t]=sw.x*XS[0]*(float)(acc3_0-128*(int)sw.y);
   Y[1*M+3*MR+t]=sw.x*XS[1]*(float)(acc3_1-128*(int)sw.y);
   Y[2*M+3*MR+t]=sw.x*XS[2]*(float)(acc3_2-128*(int)sw.y);
   Y[3*M+3*MR+t]=sw.x*XS[3]*(float)(acc3_3-128*(int)sw.y);
   Y[4*M+3*MR+t]=sw.x*XS[4]*(float)(acc3_4-128*(int)sw.y);
   Y[5*M+3*MR+t]=sw.x*XS[5]*(float)(acc3_5-128*(int)sw.y);
   Y[6*M+3*MR+t]=sw.x*XS[6]*(float)(acc3_6-128*(int)sw.y);
   Y[7*M+3*MR+t]=sw.x*XS[7]*(float)(acc3_7-128*(int)sw.y);
   Y[8*M+3*MR+t]=sw.x*XS[8]*(float)(acc3_8-128*(int)sw.y);
   Y[9*M+3*MR+t]=sw.x*XS[9]*(float)(acc3_9-128*(int)sw.y);
   Y[10*M+3*MR+t]=sw.x*XS[10]*(float)(acc3_10-128*(int)sw.y);
   Y[11*M+3*MR+t]=sw.x*XS[11]*(float)(acc3_11-128*(int)sw.y);
   Y[12*M+3*MR+t]=sw.x*XS[12]*(float)(acc3_12-128*(int)sw.y);
   Y[13*M+3*MR+t]=sw.x*XS[13]*(float)(acc3_13-128*(int)sw.y);
   Y[14*M+3*MR+t]=sw.x*XS[14]*(float)(acc3_14-128*(int)sw.y);
   Y[15*M+3*MR+t]=sw.x*XS[15]*(float)(acc3_15-128*(int)sw.y);
 }
}
__kernel void empty(__global float* y){}
__kernel void stream(__global const uint4* restrict W, __global uint* restrict Y, int C){ const int t=get_global_id(0),T=get_global_size(0); uint4 s=(uint4)0; for(int c=0;c<C;c++) s^=W[c*T+t]; Y[t]=s.x^s.y^s.z^s.w; }
