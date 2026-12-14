#!/usr/bin/env python3
"""Tiled batched-GEMV kernels for Adreno 620, sized to its measured limits.
A work-item owns R rows x G vectors. Measured (l1.c): L1/TP delivers ~3.7 G lane-loads/s (~60 GB/s of per-lane bytes)
and wave-uniform loads cost the same as distinct ones (no broadcast fast path, __constant included), so activation loads
must be reused over R rows and weight loads over G vectors. Rows of a work-item: t + j*M/R (coalesced).
Vector group: ng = gid % (N/G).
usage: gent.py fmt(0=f16,1=i8,2=q4,3=q2) G R      (N, K, M, WGS come from -D at build time)
Data layouts match gpubench.c's reference check (same as gemm.cl).
NOTE: never use fma(): fp32 fma is emulated on this GPU; mad() is native."""
import sys
fmt, G, R = map(int, sys.argv[1:4]); J = range(R); GG = range(G)
o = []; e = o.append
e('#pragma OPENCL EXTENSION cl_khr_fp16 : enable')
if fmt: e('#pragma OPENCL EXTENSION cl_qcom_dot_product8 : enable')
e(f'#define MR (M/{R})\n#define NGR (N/{G})')
import os
ORDER2 = os.environ.get('ORDER2') == '1'   # q4/q2: x for the whole block loaded once, then row by row (fewer live registers)
FENCE = os.environ.get('FENCE', '')          # optional statement between rows to stop the scheduler hoisting every row's loads
if fmt in (2, 3) and ORDER2:
    WPB = 2 if fmt == 2 else 1
    e('__kernel __attribute__((reqd_work_group_size(WGS,1,1))) void gemm(__global const uint4* restrict W, __global const uint4* restrict X, __global const half2* restrict DM, __global float* restrict Y, __global const float2* restrict XD){')
    e(f' const int ng=get_global_id(0)%NGR, t=get_global_id(0)/NGR; X+=ng*{G}*(K/64)*4; XD+=ng*{G}*(K/64); Y+=ng*{G}*M;')
    for j in J: e(' float ' + ','.join(f'f{j}_{g}=0.f' for g in GG) + ';')
    e(' for(int b=0;b<K/64;b++){')
    for g in GG:
        for k in range(4): e(f'  uint4 x{g}_{k}=X[({g}*(K/64)+b)*4+{k}];')
        e(f'  float2 xd{g}=XD[{g}*(K/64)+b];')
    for j in J:
        if FENCE and j: e('  ' + FENCE)
        e(f'  {{ uint4 v0=W[(b*M+{j}*MR+t)*{WPB}];' + (f' uint4 v1=W[(b*M+{j}*MR+t)*{WPB}+1];' if WPB == 2 else '') + f' float2 dm=convert_float2(DM[b*M+{j}*MR+t]);')
        e('    int ' + ','.join(f'a{g}=0' for g in GG) + ';')
        for k in range(4):
            if fmt == 2: src = f'v{k//2}'; sh = 4*(k % 2); m = '0x0F0F0F0Fu'
            else: src = 'v0'; sh = 2*k; m = '0x03030303u'
            e(f'    {{ uint4 q=({src}>>{sh})&(uint4){m};' if sh else f'    {{ uint4 q={src}&(uint4){m};')
            for g in GG:
                e(f'      a{g}=qcom_dot8_acc(x{g}_{k}.x,q.x,a{g}); a{g}=qcom_dot8_acc(x{g}_{k}.y,q.y,a{g}); a{g}=qcom_dot8_acc(x{g}_{k}.z,q.z,a{g}); a{g}=qcom_dot8_acc(x{g}_{k}.w,q.w,a{g});')
            e('    }')
        for g in GG: e(f'    f{j}_{g}=mad(dm.x*xd{g}.x,(float)a{g},mad(dm.y,xd{g}.y,f{j}_{g}));')
        e('  }')
    e(' }')
    for j in J:
        for g in GG: e(f' Y[{g}*M+{j}*MR+t]=f{j}_{g};')
    e('}')
elif fmt in (2, 3):
    WPB = 2 if fmt == 2 else 1
    e('__kernel __attribute__((reqd_work_group_size(WGS,1,1))) void gemm(__global const uint4* restrict W, __global const uint4* restrict X, __global const half2* restrict DM, __global float* restrict Y, __global const float2* restrict XD){')
    e(f' const int ng=get_global_id(0)%NGR, t=get_global_id(0)/NGR; X+=ng*{G}*(K/64)*4; XD+=ng*{G}*(K/64); Y+=ng*{G}*M;')
    for j in J: e(' float ' + ','.join(f'f{j}_{g}=0.f' for g in GG) + ';')
    e(' for(int b=0;b<K/64;b++){')
    for j in J:
        e(f'  uint4 v{j}_0=W[(b*M+{j}*MR+t)*{WPB}];')
        if WPB == 2: e(f'  uint4 v{j}_1=W[(b*M+{j}*MR+t)*{WPB}+1];')
    for j in J: e('  int ' + ','.join(f'a{j}_{g}=0' for g in GG) + ';')
    # 4 x-chunks per block; chunk k pairs with unpack k of the weight words. qcom_dot8_acc(signed s8x4, unsigned u8x4, acc)
    for k in range(4):
        e('  {')
        for g in GG: e(f'  uint4 x{g}=X[({g}*(K/64)+b)*4+{k}];')
        for j in J:
            if fmt == 2: src = f'v{j}_{k//2}'; sh = 4*(k % 2); m = '0x0F0F0F0Fu'
            else: src = f'v{j}_0'; sh = 2*k; m = '0x03030303u'
            e(f'  {{ uint4 q=({src}>>{sh})&(uint4){m};' if sh else f'  {{ uint4 q={src}&(uint4){m};')
            for g in GG:
                a = f'a{j}_{g}'
                e(f'    {a}=qcom_dot8_acc(x{g}.x,q.x,{a}); {a}=qcom_dot8_acc(x{g}.y,q.y,{a}); {a}=qcom_dot8_acc(x{g}.z,q.z,{a}); {a}=qcom_dot8_acc(x{g}.w,q.w,{a});')
            e('  }')
        e('  }')
    for g in GG: e(f'  float2 xd{g}=XD[{g}*(K/64)+b];')
    for j in J:
        e(f'  {{ float2 dm=convert_float2(DM[b*M+{j}*MR+t]);')
        for g in GG: e(f'    f{j}_{g}=mad(dm.x*xd{g}.x,(float)a{j}_{g},mad(dm.y,xd{g}.y,f{j}_{g}));')
        e('  }')
    e(' }')
    for j in J:
        for g in GG: e(f' Y[{g}*M+{j}*MR+t]=f{j}_{g};')
    e('}')
elif fmt == 1:
    e('__kernel __attribute__((reqd_work_group_size(WGS,1,1))) void gemm(__global const uint4* restrict W, __global const uint4* restrict X, __global const float2* restrict SW, __global float* restrict Y, __global const float* restrict XS){')
    e(f' const int ng=get_global_id(0)%NGR, t=get_global_id(0)/NGR; X+=ng*{G}*(K/16); XS+=ng*{G}; Y+=ng*{G}*M;')
    for j in J: e(' int ' + ','.join(f'a{j}_{g}=0' for g in GG) + ';')
    e(' for(int c=0;c<K/16;c++){')
    for g in GG: e(f'  uint4 x{g}=X[{g}*(K/16)+c];')
    for j in J:
        e(f'  {{ uint4 w=W[c*M+{j}*MR+t];')
        for g in GG:
            a = f'a{j}_{g}'
            e(f'    {a}=qcom_dot8_acc(w.x,x{g}.x,{a}); {a}=qcom_dot8_acc(w.y,x{g}.y,{a}); {a}=qcom_dot8_acc(w.z,x{g}.z,{a}); {a}=qcom_dot8_acc(w.w,x{g}.w,{a});')
        e('  }')
    e(' }')
    for j in J:
        e(f' {{ float2 sw=SW[{j}*MR+t];')
        for g in GG: e(f'   Y[{g}*M+{j}*MR+t]=sw.x*XS[{g}]*(float)(a{j}_{g}-128*(int)sw.y);')
        e(' }')
    e('}')
else:
    e('__kernel __attribute__((reqd_work_group_size(WGS,1,1))) void gemm(__global const half8* restrict W, __global const half8* restrict X, __global float* restrict Y){')
    e(f' const int ng=get_global_id(0)%NGR, t=get_global_id(0)/NGR; X+=ng*{G}*(K/8); Y+=ng*{G}*M;')
    for j in J: e(' float ' + ','.join(f'f{j}_{g}=0.f' for g in GG) + ';')
    e(' for(int c0=0;c0<K/8;c0+=8){')   # fp16 partials (half4) folded to fp32 every 64 elements
    for j in J: e('  half4 ' + ','.join(f'a{j}_{g}=(half4)0' for g in GG) + ';')
    e('  for(int c=c0;c<c0+8;c++){')
    for g in GG: e(f'   half8 x{g}=X[{g}*(K/8)+c];')
    for j in J:
        e(f'   {{ half8 w=W[c*M+{j}*MR+t];')
        for g in GG: e(f'     a{j}_{g}=mad(w.lo,x{g}.lo,mad(w.hi,x{g}.hi,a{j}_{g}));')
        e('   }')
    e('  }')
    for j in J:
        for g in GG: e(f'  f{j}_{g}+=((float)a{j}_{g}.x+(float)a{j}_{g}.y)+((float)a{j}_{g}.z+(float)a{j}_{g}.w);')
    e(' }')
    for j in J:
        for g in GG: e(f' Y[{g}*M+{j}*MR+t]=f{j}_{g};')
    e('}')
e('__kernel void empty(__global float* y){}')
e('__kernel void stream(__global const uint4* restrict W, __global uint* restrict Y, int C){ const int t=get_global_id(0),T=get_global_size(0); uint4 s=(uint4)0; for(int c=0;c<C;c++) s^=W[c*T+t]; Y[t]=s.x^s.y^s.z^s.w; }')
print('\n'.join(o))
