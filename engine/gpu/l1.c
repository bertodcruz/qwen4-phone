#include "clload.h"
int main(){ cl_load(); cl_platform_id pl; CK(p_clGetPlatformIDs(1,&pl,0)); cl_device_id d; CK(p_clGetDeviceIDs(pl,CL_DEVICE_TYPE_GPU,1,&d,0));
  cl_int e; cl_context ctx=p_clCreateContext(0,1,&d,0,0,&e); cl_command_queue q=p_clCreateCommandQueue(ctx,d,CL_QUEUE_PROFILING_ENABLE,&e);
  FILE*f=fopen("l1.cl","rb"); static char src[1<<16]; src[fread(src,1,sizeof src-1,f)]=0; const char*s=src;
  cl_program p=p_clCreateProgramWithSource(ctx,1,&s,0,&e); e=p_clBuildProgram(p,1,&d,"",0,0); if(e){static char l[1<<16];p_clGetProgramBuildInfo(p,d,CL_PROGRAM_BUILD_LOG,sizeof l,l,0);puts(l);return 1;}
  cl_mem b=p_clCreateBuffer(ctx,CL_MEM_READ_WRITE,16384,0,&e), o=p_clCreateBuffer(ctx,CL_MEM_READ_WRITE,1<<20,0,&e);
  const char*ks[]={"l1u","l1c","l1k","l1s","lds"}; int bytes[]={16,16,16,4,16};
  for(int i=0;i<5;i++){ cl_kernel k=p_clCreateKernel(p,ks[i],&e); CK(e); p_clSetKernelArg(k,0,sizeof b,&b); p_clSetKernelArg(k,1,sizeof o,&o);
    size_t G=16384, L=128; double best=1e9; for(int r=0;r<4;r++){ cl_event ev; CK(p_clEnqueueNDRangeKernel(q,k,1,0,&G,&L,0,0,&ev)); p_clFinish(q);
      cl_ulong a,c; p_clGetEventProfilingInfo(ev,CL_PROFILING_COMMAND_START,8,&a,0); p_clGetEventProfilingInfo(ev,CL_PROFILING_COMMAND_END,8,&c,0); if((c-a)*1e-9<best) best=(c-a)*1e-9; }
    double loads=(double)G*4096; printf("%s: %.1f G fiber-loads/s = %.1f GB/s fiber bytes, %.1f wave(128)-load instr per clk at 625MHz\n",ks[i],loads/best*1e-9,loads*bytes[i]/best*1e-9,loads/128/best/625e6); }
}
