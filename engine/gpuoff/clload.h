// Minimal runtime loader for the vendor libOpenCL.so (no link-time dependency).
#pragma once
#define CL_TARGET_OPENCL_VERSION 200
#include <CL/cl.h>
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#define CLFNS(X) \
 X(clGetPlatformIDs) X(clGetDeviceIDs) X(clGetDeviceInfo) X(clGetPlatformInfo) X(clCreateContext) \
 X(clCreateCommandQueue) X(clCreateBuffer) X(clCreateProgramWithSource) X(clBuildProgram) \
 X(clGetProgramBuildInfo) X(clCreateKernel) X(clSetKernelArg) X(clEnqueueNDRangeKernel) X(clFinish) X(clFlush) \
 X(clEnqueueMapBuffer) X(clEnqueueUnmapMemObject) X(clGetEventProfilingInfo) X(clReleaseEvent) X(clWaitForEvents) \
 X(clGetKernelWorkGroupInfo) X(clReleaseMemObject) X(clReleaseKernel) X(clReleaseProgram) X(clGetExtensionFunctionAddressForPlatform) \
 X(clEnqueueReadBuffer) X(clGetKernelInfo) X(clGetEventInfo) X(clCreateUserEvent) X(clSetUserEventStatus) X(clCreateSubBuffer)
#define DECL(f) static __typeof__(&f) p_##f;
CLFNS(DECL)
#undef DECL
static void cl_load(void){
  const char* paths[]={"/vendor/lib64/libOpenCL.so","/system/vendor/lib64/libOpenCL.so","libOpenCL.so",0};
  void*h=0; for(int i=0;paths[i]&&!h;i++) h=dlopen(paths[i],RTLD_NOW|RTLD_LOCAL);
  if(!h){fprintf(stderr,"dlopen libOpenCL: %s\n",dlerror());exit(1);}
#define LD(f) p_##f=(__typeof__(p_##f))dlsym(h,#f); if(!p_##f) fprintf(stderr,"missing %s\n",#f);
  CLFNS(LD)
#undef LD
}
#define CK(e) do{cl_int _e=(e); if(_e!=CL_SUCCESS){fprintf(stderr,"%s:%d CL err %d: %s\n",__FILE__,__LINE__,_e,#e);exit(1);}}while(0)
