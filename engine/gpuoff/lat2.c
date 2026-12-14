// completion-detection options for a single small kernel on an ION iocoherent flag:
//  A) enqueue gemm-like kernel + 'done' kernel, spin on flag     B) enqueue with event, spin on clGetEventInfo status
//  C) pre-enqueued behind a user event, then clSetUserEventStatus -> flag
#define _GNU_SOURCE
#include "clload.h"
#include <CL/cl_ext.h>
#include <string.h>
#include <time.h>
#include <sched.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <stdint.h>
static double now(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+t.tv_nsec*1e-9;}
struct ion_allocation_data { uint64_t len; uint32_t heap_id_mask; uint32_t flags; uint32_t fd; uint32_t unused; };
#define ION_IOC_ALLOC _IOWR('I', 0, struct ion_allocation_data)
static const char* SRC="__kernel void work(__global float* y, int n){ float s=0; for(int i=0;i<n;i++) s=mad(s,0.999f,1.0f); y[get_global_id(0)]=s; }\n"
"__kernel void done(__global volatile int* f, int i, int v){ if(get_global_id(0)==0) f[i]=v; }\n";
int main(int c,char**v){
  int cpu=c>1?atoi(v[1]):7; int iters=c>2?atoi(v[2]):10; cpu_set_t s; CPU_ZERO(&s); CPU_SET(cpu,&s); sched_setaffinity(0,sizeof s,&s);
  int ion=open("/dev/ion",O_RDONLY);
  cl_load(); cl_platform_id pl; cl_device_id dev; CK(p_clGetPlatformIDs(1,&pl,0)); CK(p_clGetDeviceIDs(pl,CL_DEVICE_TYPE_GPU,1,&dev,0));
  cl_int e; cl_context_properties props[]={0x40C2,0x40C3,0x40C9,0x40CA,0}; cl_context ctx=p_clCreateContext(props,1,&dev,0,0,&e); CK(e);
  cl_command_queue q=p_clCreateCommandQueue(ctx,dev,0,&e); CK(e);
  cl_program p=p_clCreateProgramWithSource(ctx,1,&SRC,0,&e); CK(e); CK(p_clBuildProgram(p,1,&dev,"",0,0));
  cl_kernel kw=p_clCreateKernel(p,"work",&e), kd=p_clCreateKernel(p,"done",&e); CK(e);
  struct ion_allocation_data ad={1<<20,1u<<25,1,0,0}; ioctl(ion,ION_IOC_ALLOC,&ad); volatile int* h=mmap(0,1<<20,PROT_READ|PROT_WRITE,MAP_SHARED,ad.fd,0);
  cl_mem_ion_host_ptr ih={0}; ih.ext_host_ptr.allocation_type=CL_MEM_ION_HOST_PTR_QCOM; ih.ext_host_ptr.host_cache_policy=CL_MEM_HOST_IOCOHERENT_QCOM; ih.ion_filedesc=ad.fd; ih.ion_hostptr=(void*)h;
  cl_mem m=p_clCreateBuffer(ctx,CL_MEM_READ_WRITE|CL_MEM_USE_HOST_PTR|CL_MEM_EXT_HOST_PTR_QCOM,1<<20,&ih,&e); CK(e);
  CK(p_clSetKernelArg(kw,0,sizeof m,&m)); CK(p_clSetKernelArg(kw,1,4,&iters)); CK(p_clSetKernelArg(kd,0,sizeof m,&m)); int fi=1000; CK(p_clSetKernelArg(kd,1,4,&fi));
  size_t gs=4096,ls=128,one=1; int n=200;
  for(int i=0;i<20;i++) CK(p_clEnqueueNDRangeKernel(q,kw,1,0,&gs,&ls,0,0,0)); CK(p_clFinish(q));
  // A
  double se=0,st=0; for(int i=0;i<n;i++){ int val=i+1; double a=now(); CK(p_clEnqueueNDRangeKernel(q,kw,1,0,&gs,&ls,0,0,0)); CK(p_clSetKernelArg(kd,2,4,&val)); CK(p_clEnqueueNDRangeKernel(q,kd,1,0,&one,&one,0,0,0)); CK(p_clFlush(q)); double b=now(); {double z=now(); while(h[1000]!=val && now()-z<0.05){} if(h[1000]!=val){printf("timeout val %d have %d\n",val,h[1000]);fflush(stdout);}} st+=now()-a; se+=b-a; }
  printf("A work+done kernel, spin flag:      submit %.1f us, total %.1f us\n",se/n*1e6,st/n*1e6);
  fflush(stdout);
  // A1: work only, measure enqueue cost
  se=0; for(int i=0;i<n;i++){ double a=now(); CK(p_clEnqueueNDRangeKernel(q,kw,1,0,&gs,&ls,0,0,0)); CK(p_clFlush(q)); se+=now()-a; CK(p_clFinish(q)); }
  printf("A1 work kernel alone: enqueue+flush %.1f us\n",se/n*1e6);
  // B
  se=0; st=0; for(int i=0;i<n;i++){ cl_event ev; double a=now(); CK(p_clEnqueueNDRangeKernel(q,kw,1,0,&gs,&ls,0,0,&ev)); CK(p_clFlush(q)); double b=now(); cl_int es=1; while(es!=CL_COMPLETE){ CK(p_clGetEventInfo(ev,CL_EVENT_COMMAND_EXECUTION_STATUS,sizeof es,&es,0)); } st+=now()-a; se+=b-a; p_clReleaseEvent(ev); }
  printf("B work kernel w/ event, poll status: submit %.1f us, total %.1f us\n",se/n*1e6,st/n*1e6);
  // C: pre-enqueue behind user event
  se=0; st=0; for(int i=0;i<n;i++){ int val=100000+i; cl_event ue=p_clCreateUserEvent(ctx,&e); CK(e); CK(p_clEnqueueNDRangeKernel(q,kw,1,0,&gs,&ls,1,&ue,0)); CK(p_clSetKernelArg(kd,2,4,&val)); CK(p_clEnqueueNDRangeKernel(q,kd,1,0,&one,&one,0,0,0)); CK(p_clFlush(q));
    double a=now(); CK(p_clSetUserEventStatus(ue,CL_COMPLETE)); double b=now(); {double z=now(); while(h[1000]!=val && now()-z<0.05){} if(h[1000]!=val){printf("timeout val %d have %d\n",val,h[1000]);fflush(stdout);}} st+=now()-a; se+=b-a; p_clReleaseEvent(ue); }
  printf("C pre-enqueued, user event release:  set status %.1f us, total %.1f us\n",se/n*1e6,st/n*1e6);
  // GPU time of the work kernel
  { double a=now(); for(int i=0;i<n;i++) CK(p_clEnqueueNDRangeKernel(q,kw,1,0,&gs,&ls,0,0,0)); CK(p_clFinish(q)); printf("work kernel pipelined: %.1f us each\n",(now()-a)/n*1e6); }
  return 0;
}
