// ION allocation probe + CL import (iocoherent / writeback / uncached)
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
struct ion_heap_data { char name[32]; uint32_t type; uint32_t heap_id; uint32_t reserved0, reserved1, reserved2; };
struct ion_heap_query { uint32_t cnt; uint32_t reserved0; uint64_t heaps; uint32_t reserved1, reserved2; };
#define ION_IOC_ALLOC _IOWR('I', 0, struct ion_allocation_data)
#define ION_IOC_HEAP_QUERY _IOWR('I', 8, struct ion_heap_query)
static const char* SRC="__kernel void flag(__global volatile int* f, int v){ if(get_global_id(0)==0) f[0]=v; }\n";
int main(int c,char**v){
  int cpu=c>1?atoi(v[1]):7; cpu_set_t s; CPU_ZERO(&s); CPU_SET(cpu,&s); sched_setaffinity(0,sizeof s,&s);
  int ion=open("/dev/ion",O_RDONLY|O_CLOEXEC); if(ion<0){perror("ion");return 1;}
  struct ion_heap_data hd[32]; struct ion_heap_query hq={32,0,(uint64_t)(uintptr_t)hd};
  if(ioctl(ion,ION_IOC_HEAP_QUERY,&hq)) perror("heap query"); else for(unsigned i=0;i<hq.cnt;i++) printf("heap %u: %s type %u\n",hd[i].heap_id,hd[i].name,hd[i].type);
  int heap=c>2?atoi(v[2]):25;
  cl_load(); cl_platform_id pl; cl_device_id dev; CK(p_clGetPlatformIDs(1,&pl,0)); CK(p_clGetDeviceIDs(pl,CL_DEVICE_TYPE_GPU,1,&dev,0));
  cl_int e; cl_context ctx=p_clCreateContext(0,1,&dev,0,0,&e); CK(e);
  cl_command_queue q=p_clCreateCommandQueue(ctx,dev,0,&e); CK(e);
  cl_program p=p_clCreateProgramWithSource(ctx,1,&SRC,0,&e); CK(e); CK(p_clBuildProgram(p,1,&dev,"",0,0));
  cl_kernel k=p_clCreateKernel(p,"flag",&e); CK(e);
  cl_uint pols[3]={CL_MEM_HOST_IOCOHERENT_QCOM,CL_MEM_HOST_WRITEBACK_QCOM,CL_MEM_HOST_UNCACHED_QCOM}; const char* pn[3]={"iocoherent","writeback","uncached"};
  for(int pi=0;pi<3;pi++){
    struct ion_allocation_data ad={4096,1u<<heap,pi==2?0:1,0,0}; // ION_FLAG_CACHED=1
    if(ioctl(ion,ION_IOC_ALLOC,&ad)){perror("ion alloc");continue;}
    volatile int* h=mmap(0,4096,PROT_READ|PROT_WRITE,MAP_SHARED,ad.fd,0); if(h==MAP_FAILED){perror("mmap");continue;}
    h[0]=0;
    cl_mem_ion_host_ptr ih={0}; ih.ext_host_ptr.allocation_type=CL_MEM_ION_HOST_PTR_QCOM; ih.ext_host_ptr.host_cache_policy=pols[pi]; ih.ion_filedesc=ad.fd; ih.ion_hostptr=(void*)h;
    cl_mem m=p_clCreateBuffer(ctx,CL_MEM_READ_WRITE|CL_MEM_USE_HOST_PTR|CL_MEM_EXT_HOST_PTR_QCOM,4096,&ih,&e);
    if(e){ printf("%s: import err %d\n",pn[pi],e); continue; }
    CK(p_clSetKernelArg(k,0,sizeof m,&m)); size_t gs=64,ls=64; int n=300,ok=0; double se=0,ss=0,mx=0;
    for(int i=0;i<n+10;i++){ int val=i+7; CK(p_clSetKernelArg(k,1,4,&val)); double a=now(); CK(p_clEnqueueNDRangeKernel(q,k,1,0,&gs,&ls,0,0,0)); CK(p_clFlush(q)); double b=now();
      while(h[0]!=val && now()-a<0.01){} double c2=now(); if(h[0]==val){ if(i>=10){ok++; se+=b-a; ss+=c2-a; if(c2-a>mx)mx=c2-a;} } CK(p_clFinish(q)); }
    printf("%-10s plain-spin visible %d/%d ; enqueue+flush %.1f us, seen %.1f us (max %.1f)\n",pn[pi],ok,n,ok?se/ok*1e6:0,ok?ss/ok*1e6:0,mx*1e6);
  }
  return 0;
}
