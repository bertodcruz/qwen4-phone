#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#ifndef XQ
#define XQ __constant
#endif
#define MR (M/2)
__kernel __attribute__((reqd_work_group_size(WGS,1,1))) void gemm(__global const uint4* restrict W, XQ const uint4* restrict X, __global const float2* restrict SW, __global float* restrict Y, XQ const float* restrict XS){
 const int ng=get_global_id(0)%2, t=get_global_id(0)/2; X+=ng*8*(K/16); Y+=ng*8*M; XS+=ng*8;
 int acc0_0=0,acc0_1=0,acc0_2=0,acc0_3=0,acc0_4=0,acc0_5=0,acc0_6=0,acc0_7=0;
 int acc1_0=0,acc1_1=0,acc1_2=0,acc1_3=0,acc1_4=0,acc1_5=0,acc1_6=0,acc1_7=0;
 for(int c=0;c<K/16;c++){
  uint4 w0=W[c*M+0*MR+t];
  uint4 w1=W[c*M+1*MR+t];
  short16 ws0=convert_short16(as_char16(w0));
  short16 ws1=convert_short16(as_char16(w1));
  { uint4 x=X[0*(K/16)+c];
    short16 xs=convert_short16(as_uchar16(x));
    { short16 p=ws0*xs; int8 q=convert_int8(p.lo)+convert_int8(p.hi); int4 s=q.lo+q.hi; acc0_0+=(s.x+s.y)+(s.z+s.w); }
    { short16 p=ws1*xs; int8 q=convert_int8(p.lo)+convert_int8(p.hi); int4 s=q.lo+q.hi; acc1_0+=(s.x+s.y)+(s.z+s.w); }
  }
  { uint4 x=X[1*(K/16)+c];
    short16 xs=convert_short16(as_uchar16(x));
    { short16 p=ws0*xs; int8 q=convert_int8(p.lo)+convert_int8(p.hi); int4 s=q.lo+q.hi; acc0_1+=(s.x+s.y)+(s.z+s.w); }
    { short16 p=ws1*xs; int8 q=convert_int8(p.lo)+convert_int8(p.hi); int4 s=q.lo+q.hi; acc1_1+=(s.x+s.y)+(s.z+s.w); }
  }
  { uint4 x=X[2*(K/16)+c];
    short16 xs=convert_short16(as_uchar16(x));
    { short16 p=ws0*xs; int8 q=convert_int8(p.lo)+convert_int8(p.hi); int4 s=q.lo+q.hi; acc0_2+=(s.x+s.y)+(s.z+s.w); }
    { short16 p=ws1*xs; int8 q=convert_int8(p.lo)+convert_int8(p.hi); int4 s=q.lo+q.hi; acc1_2+=(s.x+s.y)+(s.z+s.w); }
  }
  { uint4 x=X[3*(K/16)+c];
    short16 xs=convert_short16(as_uchar16(x));
    { short16 p=ws0*xs; int8 q=convert_int8(p.lo)+convert_int8(p.hi); int4 s=q.lo+q.hi; acc0_3+=(s.x+s.y)+(s.z+s.w); }
    { short16 p=ws1*xs; int8 q=convert_int8(p.lo)+convert_int8(p.hi); int4 s=q.lo+q.hi; acc1_3+=(s.x+s.y)+(s.z+s.w); }
  }
  { uint4 x=X[4*(K/16)+c];
    short16 xs=convert_short16(as_uchar16(x));
    { short16 p=ws0*xs; int8 q=convert_int8(p.lo)+convert_int8(p.hi); int4 s=q.lo+q.hi; acc0_4+=(s.x+s.y)+(s.z+s.w); }
    { short16 p=ws1*xs; int8 q=convert_int8(p.lo)+convert_int8(p.hi); int4 s=q.lo+q.hi; acc1_4+=(s.x+s.y)+(s.z+s.w); }
  }
  { uint4 x=X[5*(K/16)+c];
    short16 xs=convert_short16(as_uchar16(x));
    { short16 p=ws0*xs; int8 q=convert_int8(p.lo)+convert_int8(p.hi); int4 s=q.lo+q.hi; acc0_5+=(s.x+s.y)+(s.z+s.w); }
    { short16 p=ws1*xs; int8 q=convert_int8(p.lo)+convert_int8(p.hi); int4 s=q.lo+q.hi; acc1_5+=(s.x+s.y)+(s.z+s.w); }
  }
  { uint4 x=X[6*(K/16)+c];
    short16 xs=convert_short16(as_uchar16(x));
    { short16 p=ws0*xs; int8 q=convert_int8(p.lo)+convert_int8(p.hi); int4 s=q.lo+q.hi; acc0_6+=(s.x+s.y)+(s.z+s.w); }
    { short16 p=ws1*xs; int8 q=convert_int8(p.lo)+convert_int8(p.hi); int4 s=q.lo+q.hi; acc1_6+=(s.x+s.y)+(s.z+s.w); }
  }
  { uint4 x=X[7*(K/16)+c];
    short16 xs=convert_short16(as_uchar16(x));
    { short16 p=ws0*xs; int8 q=convert_int8(p.lo)+convert_int8(p.hi); int4 s=q.lo+q.hi; acc0_7+=(s.x+s.y)+(s.z+s.w); }
    { short16 p=ws1*xs; int8 q=convert_int8(p.lo)+convert_int8(p.hi); int4 s=q.lo+q.hi; acc1_7+=(s.x+s.y)+(s.z+s.w); }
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
 }
}
__kernel void empty(__global float* y){}
__kernel void stream(__global const uint4* restrict W, __global uint* restrict Y, int C){ const int t=get_global_id(0),T=get_global_size(0); uint4 s=(uint4)0; for(int c=0;c<C;c++) s^=W[c*T+t]; Y[t]=s.x^s.y^s.z^s.w; }
