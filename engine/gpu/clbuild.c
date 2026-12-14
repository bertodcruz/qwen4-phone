// clbuild <file.cl> [opts]: compile a kernel file on the device, print build log; if kernel "probe" exists, run it 1 WI and print 8 ints of out.
#include "clload.h"
#include <string.h>
int main(int c,char**v){ cl_load(); cl_platform_id pl; CK(p_clGetPlatformIDs(1,&pl,0)); cl_device_id d; CK(p_clGetDeviceIDs(pl,CL_DEVICE_TYPE_GPU,1,&d,0));
  cl_int e; cl_context ctx=p_clCreateContext(0,1,&d,0,0,&e); CK(e); cl_command_queue q=p_clCreateCommandQueue(ctx,d,0,&e); CK(e);
  FILE*f=fopen(v[1],"rb"); static char src[1<<20]; size_t n=fread(src,1,sizeof src-1,f); src[n]=0; const char*s=src;
  cl_program p=p_clCreateProgramWithSource(ctx,1,&s,0,&e); CK(e); e=p_clBuildProgram(p,1,&d,c>2?v[2]:"",0,0);
  static char log[1<<16]; p_clGetProgramBuildInfo(p,d,CL_PROGRAM_BUILD_LOG,sizeof log,log,0); printf("build %d\n%s\n",e,log); if(e) return 1;
  cl_kernel k=p_clCreateKernel(p,"probe",&e); if(e) return 0;
  cl_mem b=p_clCreateBuffer(ctx,CL_MEM_READ_WRITE|CL_MEM_ALLOC_HOST_PTR,64,0,&e); CK(e); CK(p_clSetKernelArg(k,0,sizeof b,&b));
  size_t g=1; CK(p_clEnqueueNDRangeKernel(q,k,1,0,&g,0,0,0,0)); int out[16]; CK(p_clEnqueueReadBuffer(q,b,1,0,64,out,0,0,0));
  for(int i=0;i<16;i++) printf("%d ",out[i]); printf("\n"); }
