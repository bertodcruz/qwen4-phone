// L1 load throughput: each work-item does 4096 uint4 loads from a 16 KB buffer
// mode 0: wave-uniform address; 1: lane-unique (coalesced) address; 2: uniform via __constant; 3: uniform scalar uint
__kernel void l1u(__global const uint4* restrict B, __global uint* o){ uint4 s=0; int i0=get_group_id(0)&7;
  for(int i=0;i<4096;i++) s^=B[(i0+i)&1023]; o[get_global_id(0)]=s.x^s.y^s.z^s.w; }
__kernel void l1c(__global const uint4* restrict B, __global uint* o){ uint4 s=0; int l=get_local_id(0);
  for(int i=0;i<4096;i++) s^=B[((i<<7)+l)&1023]; o[get_global_id(0)]=s.x^s.y^s.z^s.w; }
__kernel void l1k(__constant uint4* restrict B, __global uint* o){ uint4 s=0; int i0=get_group_id(0)&7;
  for(int i=0;i<4096;i++) s^=B[(i0+i)&1023]; o[get_global_id(0)]=s.x^s.y^s.z^s.w; }
__kernel void l1s(__global const uint* restrict B, __global uint* o){ uint s=0; int i0=get_group_id(0)&7;
  for(int i=0;i<4096;i++) s^=B[(i0+i)&4095]; o[get_global_id(0)]=s; }
__kernel void lds(__global const uint4* restrict B, __global uint* o){ __local uint4 L[1024]; int l=get_local_id(0);
  for(int i=l;i<1024;i+=get_local_size(0)) L[i]=B[i]; barrier(CLK_LOCAL_MEM_FENCE); uint4 s=0; int i0=get_group_id(0)&7;
  for(int i=0;i<4096;i++) s^=L[(i0+i)&1023]; o[get_global_id(0)]=s.x^s.y^s.z^s.w; }
