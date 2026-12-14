// clpeak-style ALU ceilings: each work-item runs 8 independent chains x ITER x 16 ops
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_qcom_dot_product8 : enable
#define ITER 64
__kernel void f32(__global float* o, float a){ float x[8]; for(int i=0;i<8;i++) x[i]=get_global_id(0)+i;
  for(int it=0;it<ITER;it++){ for(int j=0;j<16;j++) for(int i=0;i<8;i++) x[i]=mad(x[i],a,0.5f);} float s=0; for(int i=0;i<8;i++) s+=x[i]; o[get_global_id(0)]=s; }
__kernel void f16v(__global float* o, float a){ half4 x[8]; half ah=(half)a; for(int i=0;i<8;i++) x[i]=(half4)(get_global_id(0)+i);
  for(int it=0;it<ITER;it++){ for(int j=0;j<16;j++) for(int i=0;i<8;i++) x[i]=mad(x[i],ah,(half)0.5h);} half4 s=0; for(int i=0;i<8;i++) s+=x[i]; o[get_global_id(0)]=(float)(s.x+s.y+s.z+s.w); }
__kernel void dot8(__global float* o, float a){ int x[8]; uint b=as_uint(a); for(int i=0;i<8;i++) x[i]=get_global_id(0)+i;
  for(int it=0;it<ITER;it++){ for(int j=0;j<16;j++) for(int i=0;i<8;i++) x[i]=qcom_dot8_acc((uint)x[i],b,x[i]);} int s=0; for(int i=0;i<8;i++) s+=x[i]; o[get_global_id(0)]=s; }
__kernel void imad(__global float* o, float a){ int x[8]; int b=as_int(a); for(int i=0;i<8;i++) x[i]=get_global_id(0)+i;
  for(int it=0;it<ITER;it++){ for(int j=0;j<16;j++) for(int i=0;i<8;i++) x[i]=mad24(x[i],b,x[i]);} int s=0; for(int i=0;i<8;i++) s+=x[i]; o[get_global_id(0)]=s; }
__kernel void i8mul(__global float* o, float a){ int x[8]; uint b=as_uint(a); for(int i=0;i<8;i++) x[i]=get_global_id(0)+i;
  for(int it=0;it<ITER;it++){ for(int j=0;j<16;j++) for(int i=0;i<8;i++){ char4 p=as_char4(x[i]), q=as_char4(b); int4 m=convert_int4(p)*convert_int4(q); x[i]+=m.x+m.y+m.z+m.w;} } int s=0; for(int i=0;i<8;i++) s+=x[i]; o[get_global_id(0)]=s; }
__kernel void f16h8(__global float* o, float a){ half8 x[8]; half8 y=(half8)((half)a); for(int i=0;i<8;i++) x[i]=(half8)(get_global_id(0)+i);
  for(int it=0;it<ITER;it++){ for(int j=0;j<16;j++) for(int i=0;i<8;i++) x[i]=mad(x[i],y,x[i]);} half8 s=0; for(int i=0;i<8;i++) s+=x[i]; o[get_global_id(0)]=(float)(s.s0+s.s7); }
