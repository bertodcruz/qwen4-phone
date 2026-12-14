// kinfo <file.cl> <kernel> [opts]: build and print max WG, private and local memory, and binary size
#include "clload.h"
#include <string.h>
int main(int c,char**v){ cl_load(); cl_platform_id pl; CK(p_clGetPlatformIDs(1,&pl,0)); cl_device_id d; CK(p_clGetDeviceIDs(pl,CL_DEVICE_TYPE_GPU,1,&d,0));
  cl_int e; cl_context ctx=p_clCreateContext(0,1,&d,0,0,&e); CK(e);
  FILE*f=fopen(v[1],"rb"); static char src[1<<20]; src[fread(src,1,sizeof src-1,f)]=0; const char*s=src;
  cl_program p=p_clCreateProgramWithSource(ctx,1,&s,0,&e); CK(e); e=p_clBuildProgram(p,1,&d,c>3?v[3]:"",0,0);
  if(e){ static char log[1<<16]; p_clGetProgramBuildInfo(p,d,CL_PROGRAM_BUILD_LOG,sizeof log,log,0); printf("build %d %s\n",e,log); return 1; }
  cl_kernel k=p_clCreateKernel(p,v[2],&e); CK(e); size_t wgs; cl_ulong pm,lm;
  p_clGetKernelWorkGroupInfo(k,d,CL_KERNEL_WORK_GROUP_SIZE,sizeof wgs,&wgs,0); p_clGetKernelWorkGroupInfo(k,d,CL_KERNEL_PRIVATE_MEM_SIZE,8,&pm,0); p_clGetKernelWorkGroupInfo(k,d,CL_KERNEL_LOCAL_MEM_SIZE,8,&lm,0);
  printf("%s:%s maxWG %zu private %llu local %llu\n",v[1],v[2],wgs,(unsigned long long)pm,(unsigned long long)lm); }
