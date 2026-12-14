#include "clload.h"
#include <time.h>
#include <string.h>
int main(){ cl_load(); cl_platform_id pl; CK(p_clGetPlatformIDs(1,&pl,0)); cl_device_id d; CK(p_clGetDeviceIDs(pl,CL_DEVICE_TYPE_GPU,1,&d,0));
  cl_int e; cl_context ctx=p_clCreateContext(0,1,&d,0,0,&e); CK(e); cl_command_queue q=p_clCreateCommandQueue(ctx,d,CL_QUEUE_PROFILING_ENABLE,&e); CK(e);
  FILE*f=fopen("peak.cl","rb"); static char src[1<<16]; src[fread(src,1,sizeof src-1,f)]=0; const char*s=src;
  cl_program p=p_clCreateProgramWithSource(ctx,1,&s,0,&e); CK(e); e=p_clBuildProgram(p,1,&d,"",0,0); if(e){static char l[1<<16];p_clGetProgramBuildInfo(p,d,CL_PROGRAM_BUILD_LOG,sizeof l,l,0);puts(l);return 1;}
  size_t G=1<<18; cl_mem o=p_clCreateBuffer(ctx,CL_MEM_READ_WRITE,G*4,0,&e); CK(e);
  const char* ks[]={"f32","f16v","dot8","imad","i8mul","f16h8"}; double opsper[]={2,8,8,2,8,16}; // f32 mad=2 flop; half4 mad=8 flop; dot8 = 4 mul+4 add
  for(int i=0;i<6;i++){ cl_kernel k=p_clCreateKernel(p,ks[i],&e); CK(e); float a=0.999f; CK(p_clSetKernelArg(k,0,sizeof o,&o)); CK(p_clSetKernelArg(k,1,4,&a));
    size_t ws; p_clGetKernelWorkGroupInfo(k,d,CL_KERNEL_WORK_GROUP_SIZE,sizeof ws,&ws,0);
    for(size_t ls=64; ls<=256; ls*=2){ if(ls>ws) break; double best=1e9; for(int r=0;r<5;r++){ cl_event ev; size_t gs=G; CK(p_clEnqueueNDRangeKernel(q,k,1,0,&gs,&ls,0,0,&ev)); CK(p_clFinish(q));
      cl_ulong a0,b0; p_clGetEventProfilingInfo(ev,CL_PROFILING_COMMAND_START,8,&a0,0); p_clGetEventProfilingInfo(ev,CL_PROFILING_COMMAND_END,8,&b0,0); double t=(b0-a0)*1e-9; if(t<best)best=t; p_clReleaseEvent(ev);}
      printf("%-5s wg=%3zu (max %zu): %7.1f G%s/s\n",ks[i],ls,ws,(double)G*64*16*8*opsper[i]/best*1e-9,i>=2?"OP":"FLOP"); } }
}
