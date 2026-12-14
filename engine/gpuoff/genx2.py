import sys,os
R,G=int(sys.argv[2]),int(sys.argv[3]); out=sys.argv[1]; xor=1
o=[];e=o.append
e('#pragma OPENCL EXTENSION cl_qcom_dot_product8 : enable\n#pragma OPENCL EXTENSION cl_khr_fp16 : enable')
e(f'#define MR (M/{R})\n#define NGR (N/{G})')
e('__kernel __attribute__((reqd_work_group_size(WGS,1,1))) void gemm(__global const uint4* restrict W, __global const uint4* restrict X, __global const float2* restrict SW, __global float* restrict Y, __global const float* restrict XS){')
e(f' const int ng=get_global_id(0)%NGR, t=get_global_id(0)/NGR; X+=ng*{G}*(K/16); XS+=ng*{G}; Y+=ng*{G}*M;')
for j in range(R):
  e(' float '+','.join(f'f{j}_{g}=0.f' for g in range(G))+';')
e(' for(int b=0;b<K/32;b++){')
e('  '+' '.join(f'int '+','.join(f'a{j}_{g}=0' for g in range(G))+';' for j in range(R)))
for h in range(2):
  e('  {')
  for g in range(G): e(f'   const uint4 x{g}=X[{g}*(K/16)+2*b+{h}]^(uint4)(0x80808080u);')
  for j in range(R):
    e(f'   {{ const uint4 w=W[(2*b+{h})*M+{j}*MR+t];')
    for g in range(G):
      a=f'a{j}_{g}'
      e(f'     {a}=qcom_dot8_acc(w.x,x{g}.x,{a}); {a}=qcom_dot8_acc(w.y,x{g}.y,{a}); {a}=qcom_dot8_acc(w.z,x{g}.z,{a}); {a}=qcom_dot8_acc(w.w,x{g}.w,{a});')
    e('   }')
  e('  }')
for j in range(R):
  e(f'  {{ const float d=SW[{j}*MR+t].x;')
  for g in range(G): e(f'   f{j}_{g}=mad((float)a{j}_{g},d*XS[{g}],f{j}_{g});')
  e('  }')
e(' }')
for j in range(R):
  for g in range(G): e(f' Y[{g}*M+{j}*MR+t]=f{j}_{g};')
e('}')
e('__kernel void empty(__global float* y){}')
os.makedirs(out,exist_ok=True); open(out+f'/f1_g{G}_r{R}.cl','w').write('\n'.join(o))
