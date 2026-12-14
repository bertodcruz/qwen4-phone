import sys,os
R,G=4,4; xor=int(sys.argv[2]); flt=int(sys.argv[3]); out=sys.argv[1]
o=[];e=o.append
e('#pragma OPENCL EXTENSION cl_qcom_dot_product8 : enable\n#pragma OPENCL EXTENSION cl_khr_fp16 : enable')
e('#define MR (M/4)\n#define NGR (N/4)')
e('__kernel __attribute__((reqd_work_group_size(WGS,1,1))) void gemm(__global const uint4* restrict W, __global const uint4* restrict X, __global const float2* restrict SW, __global float* restrict Y, __global const float* restrict XS){')
e(' const int ng=get_global_id(0)%NGR, t=get_global_id(0)/NGR; X+=ng*4*(K/16); XS+=ng*4; Y+=ng*4*M;')
for j in range(R):
  for g in range(G): e(f' float f{j}_{g}=0.f; int i{j}_{g}=0;')
e(' for(int b=0;b<K/32;b++){')
X='^(uint4)(0x80808080u)' if xor else ''
for g in range(G): e(f'  const uint4 xa{g}=X[{g}*(K/16)+2*b]{X}, xc{g}=X[{g}*(K/16)+2*b+1]{X}; const float xs{g}=XS[{g}];')
for j in range(R):
  e(f'  {{ const uint4 w0=W[(2*b)*M+{j}*MR+t], w1=W[(2*b+1)*M+{j}*MR+t];')
  if flt: e(f'   const float2 sw=SW[{j}*MR+t]; const float d=sw.x;')
  for g in range(G):
    a=f'i{j}_{g}' if not flt else 'a'
    pre='' if not flt else 'int a=0; '
    e(f'    {{ {pre}{a}=qcom_dot8_acc(w0.x,xa{g}.x,{a}); {a}=qcom_dot8_acc(w0.y,xa{g}.y,{a}); {a}=qcom_dot8_acc(w0.z,xa{g}.z,{a}); {a}=qcom_dot8_acc(w0.w,xa{g}.w,{a});')
    e(f'      {a}=qcom_dot8_acc(w1.x,xc{g}.x,{a}); {a}=qcom_dot8_acc(w1.y,xc{g}.y,{a}); {a}=qcom_dot8_acc(w1.z,xc{g}.z,{a}); {a}=qcom_dot8_acc(w1.w,xc{g}.w,{a});'+(f' f{j}_{g}=mad((float)a,d*xs{g},f{j}_{g});' if flt else '')+' }')
  e('  }')
e(' }')
for j in range(R):
  for g in range(G): e(f' Y[{g}*M+{j}*MR+t]=f{j}_{g}+(float)i{j}_{g};')
e('}')
e('__kernel void empty(__global float* y){}')
os.makedirs(out,exist_ok=True); open(out+'/f1_g4_r4.cl','w').write('\n'.join(o))
