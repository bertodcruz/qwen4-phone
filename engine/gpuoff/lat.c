// latency probes: how fast can a CPU thread learn that a GPU kernel finished?
#define _GNU_SOURCE
#include "clload.h"
#include <CL/cl_ext.h>
#include <string.h>
#include <time.h>
#include <sched.h>
static double now(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+t.tv_nsec*1e-9;}
static const char* SRC="__kernel void flag(__global volatile int* f, int v){ if(get_global_id(0)==0) f[0]=v; }\n"
"__kernel void flagw(__global volatile int* f, int v, __global int* sink, int n){ int s=0; for(int i=0;i<n;i++) s+=i*get_global_id(0); if(s==12345) sink[0]=s; barrier(CLK_GLOBAL_MEM_FENCE); if(get_global_id(0)==0) f[0]=v; }\n";
int main(int c,char**v){
  int cpu=c>1?atoi(v[1]):4; cpu_set_t s; CPU_ZERO(&s); CPU_SET(cpu,&s); sched_setaffinity(0,sizeof s,&s);
  cl_load(); cl_platform_id pl; cl_device_id dev; CK(p_clGetPlatformIDs(1,&pl,0)); CK(p_clGetDeviceIDs(pl,CL_DEVICE_TYPE_GPU,1,&dev,0));
  cl_int e; cl_context ctx=p_clCreateContext(0,1,&dev,0,0,&e); CK(e);
  cl_command_queue q=p_clCreateCommandQueue(ctx,dev,0,&e); CK(e);
  cl_program p=p_clCreateProgramWithSource(ctx,1,&SRC,0,&e); CK(e); CK(p_clBuildProgram(p,1,&dev,"",0,0));
  cl_kernel k=p_clCreateKernel(p,"flag",&e); CK(e);
  size_t pg=0; p_clGetDeviceInfo(dev,CL_DEVICE_PAGE_SIZE_QCOM,sizeof pg,&pg,0); size_t pad=0; p_clGetDeviceInfo(dev,CL_DEVICE_EXT_MEM_PADDING_IN_BYTES_QCOM,sizeof pad,&pad,0);
  printf("qcom page size %zu, ext padding %zu\n",pg,pad);
  // A: ALLOC_HOST_PTR, persistently mapped
  cl_mem A=p_clCreateBuffer(ctx,CL_MEM_READ_WRITE|CL_MEM_ALLOC_HOST_PTR,4096,0,&e); CK(e);
  volatile int* ha=p_clEnqueueMapBuffer(q,A,CL_TRUE,CL_MAP_READ|CL_MAP_WRITE,0,4096,0,0,0,&e); CK(e);
  // B: USE_HOST_PTR on page-aligned malloc
  size_t big=64<<20; void* hb=0; posix_memalign(&hb,4096,big); memset(hb,0,big);
  double t0=now(); cl_mem B=p_clCreateBuffer(ctx,CL_MEM_READ_WRITE|CL_MEM_USE_HOST_PTR,big,hb,&e); CK(e); double tb=now()-t0;
  // C: ext host ptr iocoherent on malloc memory
  void* hc=0; posix_memalign(&hc,4096,big+pad); memset(hc,0,big);
  cl_mem_ext_host_ptr eh={0}; eh.allocation_type=CL_MEM_HOST_IOCOHERENT_QCOM; eh.host_cache_policy=CL_MEM_HOST_WRITEBACK_QCOM;
  t0=now(); cl_mem C=p_clCreateBuffer(ctx,CL_MEM_READ_WRITE|CL_MEM_USE_HOST_PTR|CL_MEM_EXT_HOST_PTR_QCOM,big,&eh,&e); double tc=now()-t0;
  printf("USE_HOST_PTR create %.2f ms ; EXT iocoherent create err %d %.2f ms\n",tb*1e3,e,tc*1e3);
  struct { const char* name; cl_mem m; volatile int* h; } T[3]={{"alloc_host_ptr(mapped)",A,ha},{"use_host_ptr",B,(volatile int*)hb},{"ext_iocoherent",C,(volatile int*)hc}};
  for(int t=0;t<3;t++){ if(!T[t].m) continue;
    CK(p_clSetKernelArg(k,0,sizeof(cl_mem),&T[t].m)); size_t gs=64,ls=64;
    // warm
    for(int i=0;i<5;i++){ int val=1000+i; CK(p_clSetKernelArg(k,1,4,&val)); CK(p_clEnqueueNDRangeKernel(q,k,1,0,&gs,&ls,0,0,0)); CK(p_clFinish(q)); }
    double sum_enq=0,sum_seen=0,mx=0; int ok=0,n=200;
    for(int i=0;i<n;i++){ int val=i+1; CK(p_clSetKernelArg(k,1,4,&val)); double a=now(); CK(p_clEnqueueNDRangeKernel(q,k,1,0,&gs,&ls,0,0,0)); CK(p_clFlush(q)); double b=now();
      while(({ __asm__ volatile("dc civac, %0\n dsb sy"::"r"(T[t].h):"memory"); T[t].h[0]!=val; }) && now()-a<0.02){} double c2=now(); if(T[t].h[0]==val){ ok++; sum_enq+=b-a; sum_seen+=c2-a; if(c2-a>mx)mx=c2-a; } CK(p_clFinish(q)); }
    printf("%-24s flag seen by spinning CPU: %d/%d ; enqueue+flush %.1f us, seen after %.1f us (max %.1f)\n",T[t].name,ok,n,ok?sum_enq/ok*1e6:0,ok?sum_seen/ok*1e6:0,mx*1e6);
    // with clWaitForEvents
    double sw=0; for(int i=0;i<n;i++){ cl_event ev; double a=now(); CK(p_clEnqueueNDRangeKernel(q,k,1,0,&gs,&ls,0,0,&ev)); CK(p_clFlush(q)); CK(p_clWaitForEvents(1,&ev)); sw+=now()-a; p_clReleaseEvent(ev);} 
    printf("%-24s enqueue+flush+clWaitForEvents %.1f us\n",T[t].name,sw/n*1e6);
  }
  // pre-enqueued: enqueue happens long before; measure only flush->seen
  { CK(p_clSetKernelArg(k,0,sizeof(cl_mem),&A)); size_t gs=64,ls=64; double s2=0; int n=200;
    for(int i=0;i<n;i++){ int val=5000+i; CK(p_clSetKernelArg(k,1,4,&val)); CK(p_clEnqueueNDRangeKernel(q,k,1,0,&gs,&ls,0,0,0)); double a=now(); CK(p_clFlush(q)); while(({ __asm__ volatile("dc civac, %0\n dsb sy"::"r"(ha):"memory"); ha[0]!=val; }) && now()-a<0.02){} s2+=now()-a; CK(p_clFinish(q)); }
    printf("enqueue (not timed) then flush->seen: %.1f us\n",s2/n*1e6); }
  return 0;
}
