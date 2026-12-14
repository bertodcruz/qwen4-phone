#include "clload.h"
#include <string.h>
int main(){ cl_load(); cl_platform_id pl; cl_uint n; CK(p_clGetPlatformIDs(1,&pl,&n));
  char s[16384]; p_clGetPlatformInfo(pl,CL_PLATFORM_VERSION,sizeof s,s,0); printf("platform: %s\n",s);
  cl_device_id d; CK(p_clGetDeviceIDs(pl,CL_DEVICE_TYPE_GPU,1,&d,0));
  p_clGetDeviceInfo(d,CL_DEVICE_NAME,sizeof s,s,0); printf("name: %s\n",s);
  p_clGetDeviceInfo(d,CL_DEVICE_VERSION,sizeof s,s,0); printf("version: %s\n",s);
  p_clGetDeviceInfo(d,CL_DRIVER_VERSION,sizeof s,s,0); printf("driver: %s\n",s);
  p_clGetDeviceInfo(d,CL_DEVICE_OPENCL_C_VERSION,sizeof s,s,0); printf("clc: %s\n",s);
  cl_uint u; size_t z; cl_ulong ul;
  p_clGetDeviceInfo(d,CL_DEVICE_MAX_COMPUTE_UNITS,sizeof u,&u,0); printf("CUs: %u\n",u);
  p_clGetDeviceInfo(d,CL_DEVICE_MAX_CLOCK_FREQUENCY,sizeof u,&u,0); printf("clock MHz: %u\n",u);
  p_clGetDeviceInfo(d,CL_DEVICE_MAX_WORK_GROUP_SIZE,sizeof z,&z,0); printf("max WG: %zu\n",z);
  p_clGetDeviceInfo(d,CL_DEVICE_LOCAL_MEM_SIZE,sizeof ul,&ul,0); printf("local mem: %llu\n",(unsigned long long)ul);
  p_clGetDeviceInfo(d,CL_DEVICE_GLOBAL_MEM_SIZE,sizeof ul,&ul,0); printf("global mem: %llu\n",(unsigned long long)ul);
  p_clGetDeviceInfo(d,CL_DEVICE_MAX_MEM_ALLOC_SIZE,sizeof ul,&ul,0); printf("max alloc: %llu\n",(unsigned long long)ul);
  p_clGetDeviceInfo(d,CL_DEVICE_GLOBAL_MEM_CACHE_SIZE,sizeof ul,&ul,0); printf("global cache: %llu\n",(unsigned long long)ul);
  p_clGetDeviceInfo(d,CL_DEVICE_GLOBAL_MEM_CACHELINE_SIZE,sizeof u,&u,0); printf("cacheline: %u\n",u);
  p_clGetDeviceInfo(d,CL_DEVICE_MAX_CONSTANT_BUFFER_SIZE,sizeof ul,&ul,0); printf("max constant buffer: %llu\n",(unsigned long long)ul);
  p_clGetDeviceInfo(d,CL_DEVICE_HOST_UNIFIED_MEMORY,sizeof u,&u,0); printf("unified: %u\n",u);
  p_clGetDeviceInfo(d,CL_DEVICE_PROFILING_TIMER_RESOLUTION,sizeof z,&z,0); printf("timer res ns: %zu\n",z);
  p_clGetDeviceInfo(d,CL_DEVICE_EXTENSIONS,sizeof s,s,0); printf("extensions:\n"); for(char*t=strtok(s," ");t;t=strtok(0," ")) printf("  %s\n",t);
}
