#!/usr/bin/env python3
"""Generate fully unrolled batched-GEMV kernels (no private arrays: the Adreno compiler spills arrays).
usage: gen.py <fmt 0..3> <dot 0|1> <N> <R>  -> prints OpenCL source. Layout/semantics as in gemm.cl."""
import sys
fmt,dot,N,R=map(int,sys.argv[1:5]); V2=int(sys.argv[5]) if len(sys.argv)>5 else 0
import os; UNR=os.environ.get("UNR","")
NG=int(os.environ.get("NG","1"))  # split the N vectors over NG work-items per row group: file N = vectors per work-item   # e.g. UNR="#pragma unroll 1\n " (outer loop unroll control)
J=range(R); NN=range(N)
o=[]; e=o.append
e('#pragma OPENCL EXTENSION cl_khr_fp16 : enable')
if dot: e('#pragma OPENCL EXTENSION cl_qcom_dot_product8 : enable')
e('#ifndef XQ\n#define XQ __constant\n#endif')
e(f'#define MR (M/{R})')
if fmt==0:
  e('__kernel __attribute__((reqd_work_group_size(WGS,1,1))) void gemm(__global const half8* restrict W, XQ const half8* restrict X, __global float* restrict Y){')
  e(f' const int ng=get_global_id(0)%{NG}, t=get_global_id(0)/{NG}; X+=ng*{N}*(K/8); Y+=ng*{N}*M;')
  for j in J: e(' float '+','.join(f'acc{j}_{n}=0.f' for n in NN)+';')
  e(' '+UNR+'for(int c0=0;c0<K/8;c0+=16){')
  for j in J: e('  half4 '+','.join(f'a{j}_{n}=(half4)0' for n in NN)+';')
  e('  for(int c=c0;c<c0+16;c++){')
  for j in J: e(f'   half8 w{j}=W[c*M+{j}*MR+t];')
  for n in NN:
    e(f'   {{ half8 x=X[{n}*(K/8)+c];')
    for j in J: e(f'     a{j}_{n}=mad(w{j}.lo,x.lo,mad(w{j}.hi,x.hi,a{j}_{n}));')
    e('   }')
  e('  }')
  for j in J:
    for n in NN: e(f'  acc{j}_{n}+=((float)a{j}_{n}.x+(float)a{j}_{n}.y)+((float)a{j}_{n}.z+(float)a{j}_{n}.w);')
  e(' }')
  for j in J:
    for n in NN: e(f' Y[{n}*M+{j}*MR+t]=acc{j}_{n};')
  e('}')
elif fmt==1:
  e('__kernel __attribute__((reqd_work_group_size(WGS,1,1))) void gemm(__global const uint4* restrict W, XQ const uint4* restrict X, __global const float2* restrict SW, __global float* restrict Y, XQ const float* restrict XS){')
  e(f' const int ng=get_global_id(0)%{NG}, t=get_global_id(0)/{NG}; X+=ng*{N}*(K/16); Y+=ng*{N}*M; XS+=ng*{N};')
  for j in J: e(' int '+','.join(f'acc{j}_{n}=0' for n in NN)+';')
  e(' '+UNR+'for(int c=0;c<K/16;c++){')
  for j in J: e(f'  uint4 w{j}=W[c*M+{j}*MR+t];')
  if not dot:
    for j in J: e(f'  short16 ws{j}=convert_short16(as_char16(w{j}));')
  if dot and V2:
    e('  XQ const uint* xs=(XQ const uint*)X;')
    for c,ch in enumerate('xyzw'):
      for n in NN:
        for j in J: e(f'  acc{j}_{n}=qcom_dot8_acc(w{j}.{ch},xs[({n}*(K/16)+c)*4+{c}],acc{j}_{n});')
  for n in (NN if not (dot and V2) else []):
    e(f'  {{ uint4 x=X[{n}*(K/16)+c];')
    if not dot: e('    short16 xs=convert_short16(as_uchar16(x));')
    for j in J:
      a=f'acc{j}_{n}'
      if dot: e(f'    {a}=qcom_dot8_acc(w{j}.x,x.x,{a}); {a}=qcom_dot8_acc(w{j}.y,x.y,{a}); {a}=qcom_dot8_acc(w{j}.z,x.z,{a}); {a}=qcom_dot8_acc(w{j}.w,x.w,{a});')
      else: e(f'    {{ short16 p=ws{j}*xs; int8 q=convert_int8(p.lo)+convert_int8(p.hi); int4 s=q.lo+q.hi; {a}+=(s.x+s.y)+(s.z+s.w); }}')
    e('  }')
  e(' }')
  for j in J:
    e(f' {{ float2 sw=SW[{j}*MR+t];')
    for n in NN: e(f'   Y[{n}*M+{j}*MR+t]=sw.x*XS[{n}]*(float)(acc{j}_{n}-128*(int)sw.y);')
    e(' }')
  e('}')
else:
  WPB=2 if fmt==2 else 1
  e('__kernel __attribute__((reqd_work_group_size(WGS,1,1))) void gemm(__global const uint4* restrict W, XQ const uint4* restrict X, __global const half2* restrict DM, __global float* restrict Y, XQ const float2* restrict XD){')
  e(f' const int ng=get_global_id(0)%{NG}, t=get_global_id(0)/{NG}; X+=ng*{N}*(K/64)*{8 if not dot else 4}; Y+=ng*{N}*M; XD+=ng*{N}*(K/64);')
  for j in J: e(' float '+','.join(f'acc{j}_{n}=0.f' for n in NN)+';')
  e(' '+UNR+'for(int b=0;b<K/64;b++){')
  for j in J:
    e(f'  float2 dm{j}=convert_float2(DM[b*M+{j}*MR+t]);')
    e(f'  uint4 v{j}_0=W[(b*M+{j}*MR+t)*{WPB}];')
    if WPB==2: e(f'  uint4 v{j}_1=W[(b*M+{j}*MR+t)*{WPB}+1];')
  if dot and V2:
    for j in J:
      if fmt==2: e(f'  uint4 q{j}_0=v{j}_0&(uint4)0x0F0F0F0Fu, q{j}_1=(v{j}_0>>4)&(uint4)0x0F0F0F0Fu, q{j}_2=v{j}_1&(uint4)0x0F0F0F0Fu, q{j}_3=(v{j}_1>>4)&(uint4)0x0F0F0F0Fu;')
      else: e(f'  uint4 q{j}_0=v{j}_0&(uint4)0x03030303u, q{j}_1=(v{j}_0>>2)&(uint4)0x03030303u, q{j}_2=(v{j}_0>>4)&(uint4)0x03030303u, q{j}_3=(v{j}_0>>6)&(uint4)0x03030303u;')
    e('  XQ const uint* xs=(XQ const uint*)X;')
    for j in J: e('  int '+','.join(f'i{j}_{n}=0' for n in NN)+';')
    for k in range(4):
      for c,ch in enumerate('xyzw'):
        for n in NN:
          for j in J: e(f'  i{j}_{n}=qcom_dot8_acc(xs[({n}*(K/64)+b)*16+{4*k+c}],q{j}_{k}.{ch},i{j}_{n});')
    for n in NN:
      e(f'  {{ float2 xd=XD[{n}*(K/64)+b];')
      for j in J: e(f'    acc{j}_{n}=mad(dm{j}.x*xd.x,(float)i{j}_{n},mad(dm{j}.y,xd.y,acc{j}_{n}));')
      e('  }')
  elif dot:
    for j in J:
      if fmt==2: e(f'  uint4 q{j}_0=v{j}_0&(uint4)0x0F0F0F0Fu, q{j}_1=(v{j}_0>>4)&(uint4)0x0F0F0F0Fu, q{j}_2=v{j}_1&(uint4)0x0F0F0F0Fu, q{j}_3=(v{j}_1>>4)&(uint4)0x0F0F0F0Fu;')
      else: e(f'  uint4 q{j}_0=v{j}_0&(uint4)0x03030303u, q{j}_1=(v{j}_0>>2)&(uint4)0x03030303u, q{j}_2=(v{j}_0>>4)&(uint4)0x03030303u, q{j}_3=(v{j}_0>>6)&(uint4)0x03030303u;')
    for n in NN:
      e(f'  {{ XQ const uint4* xp=X+({n}*(K/64)+b)*4; uint4 x0=xp[0],x1=xp[1],x2=xp[2],x3=xp[3]; float2 xd=XD[{n}*(K/64)+b];')
      for j in J:
        d=[]
        for k in range(4):
          for c,ch in enumerate('xyzw'):
            tv='t0' if c%2==0 else 't1'
            d.append(f'{tv}=qcom_dot8_acc(x{k}.{ch},q{j}_{k}.{ch},{tv});')
        e('    { int t0=0,t1=0; '+' '.join(d)+f' acc{j}_{n}=mad(dm{j}.x*xd.x,(float)(t0+t1),mad(dm{j}.y,xd.y,acc{j}_{n})); }}')
      e('  }')
  else:
    for j in J:
      if fmt==2:
        for i in range(4):
          e(f'  half8 h{j}_{i}=as_half8(((v{j}_0>>{4*i})&(uint4)0x000F000Fu)|(uint4)0x64006400u)-(half8)1024;')
          e(f'  half8 h{j}_{4+i}=as_half8(((v{j}_1>>{4*i})&(uint4)0x000F000Fu)|(uint4)0x64006400u)-(half8)1024;')
      else:
        for i in range(8): e(f'  half8 h{j}_{i}=as_half8(((v{j}_0>>{2*i})&(uint4)0x00030003u)|(uint4)0x64006400u)-(half8)1024;')
    e('  XQ const half8* xh=(XQ const half8*)X;')
    for n in NN:
      e(f'  {{ float2 xd=XD[{n}*(K/64)+b];')
      for j in J: e(f'    half4 a{j}=(half4)0;')
      for i in range(8):
        e(f'    {{ half8 x=xh[({n}*(K/64)+b)*8+{i}];')
        for j in J: e(f'      a{j}=mad(h{j}_{i}.lo,x.lo,mad(h{j}_{i}.hi,x.hi,a{j}));')
        e('    }')
      for j in J: e(f'    acc{j}_{n}=mad(dm{j}.x,((float)a{j}.x+(float)a{j}.y)+((float)a{j}.z+(float)a{j}.w),mad(dm{j}.y,xd.y,acc{j}_{n}));')
      e('  }')
  e(' }')
  for j in J:
    for n in NN: e(f' Y[{n}*M+{j}*MR+t]=acc{j}_{n};')
  e('}')
e('__kernel void empty(__global float* y){}')
e('__kernel void stream(__global const uint4* restrict W, __global uint* restrict Y, int C){ const int t=get_global_id(0),T=get_global_size(0); uint4 s=(uint4)0; for(int c=0;c<C;c++) s^=W[c*T+t]; Y[t]=s.x^s.y^s.z^s.w; }')
print('\n'.join(o))
