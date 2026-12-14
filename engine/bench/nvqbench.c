// Expert GEMV throughput on the phone: NVQ2 (V2K4-F16) vs the engine's own IQ2_XXS / IQ3_XXS kernels.
// Same harness for all: K=2048 (gate/up shape) and K=512 (down shape), 8 threads pinned (6,7,0-5), dynamic 64-row chunks.
// usage: nvqbench FMT K rows nthreads iters   FMT: nvq2 | iq2xxs | iq3xxs
#define _GNU_SOURCE
#include "../nord/nord.h"
#include "../../quant/nvq_kernel.c"
#include <pthread.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

static double tnow(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+t.tv_nsec*1e-9;}
static void pin(int cpu){cpu_set_t s;CPU_ZERO(&s);CPU_SET(cpu,&s);sched_setaffinity(0,sizeof s,&s);}
static int FMT, K, ROWS, ITERS; static uint8_t *data; static size_t stride; static Act act; static float *y;
static volatile int ready, go; static int nxt; enum { CH = 64 };
static void work(int r0,int r1){
  if(FMT==0) nvq2_rows(data,K,act.q[0],act.d[0],y,0,1.f,r0,r1);
  else { Mat w={FMT==1?NF_IQ2XXS:NF_IQ3XXS,ROWS,K,data,stride}; mat_mul_rows(&w,&act,y,ROWS,1.f,r0,r1); }
}
typedef struct{int cpu;}T;
static void* th(void*p){ pin(((T*)p)->cpu); __atomic_add_fetch(&ready,1,__ATOMIC_SEQ_CST); while(!go){}
  for(;;){ int a=__atomic_fetch_add(&nxt,CH,__ATOMIC_RELAXED); if(a>=ITERS*ROWS) break; int r=a%ROWS; work(r,r+CH);} return 0; }

int main(int argc,char**argv){
  const char*f=argv[1]; K=atoi(argv[2]); ROWS=atoi(argv[3]); int nt=atoi(argv[4]); ITERS=atoi(argv[5]);
  FMT=!strcmp(f,"nvq2")?0:!strcmp(f,"iq2xxs")?1:2;
  size_t total;
  if(FMT==0){ stride=2+K/64+K/4; total=512+stride*ROWS; }
  else { stride=(FMT==1?66:98)*(K/256); total=stride*ROWS; }
  data=aligned_alloc(64,(total+63)&~63ul); uint32_t s=777; for(size_t i=0;i<total;i++){ s=s*1664525u+1013904223u; data[i]=s>>24; }
  if(FMT==0){ for(int i=0;i<512;i++) data[i]=(uint8_t)((int)(data[i]%61)-30); for(int r=0;r<ROWS;r++){ __fp16 h=0.001f; memcpy(data+512+(size_t)r*stride,&h,2);} }
  else for(int r=0;r<ROWS;r++) for(int b=0;b<K/256;b++){ uint16_t one=0x2000; memcpy(data+(size_t)r*stride+b*(FMT==1?66:98),&one,2); }
  float*xf=malloc(K*4); for(int i=0;i<K;i++) xf[i]=sinf(i*0.37f);
  ActBuf b; b.K=K; b.q=malloc(K); b.d=malloc(K); b.s=malloc(K); b.f=malloc(K*4); act_quant(ACT_Q8K,xf,K,&b);
  memset(&act,0,sizeof act); act.type=ACT_Q8K; act.K=K; act.N=1; act.q[0]=b.q; act.d[0]=b.d; act.s[0]=b.s;
  y=malloc((size_t)ROWS*4); work(0,ROWS);
  int cpus[8]={6,7,0,1,2,3,4,5}; pthread_t h[8]; T ts[8]; ready=0; go=0; nxt=0;
  for(int i=0;i<nt;i++){ ts[i].cpu=cpus[i]; pthread_create(&h[i],0,th,&ts[i]); }
  while(ready<nt){} double t0=tnow(); go=1; for(int i=0;i<nt;i++) pthread_join(h[i],0); double dt=(tnow()-t0)/ITERS;
  double bytes=(double)stride*ROWS, w=(double)ROWS*K;
  printf("%-6s K=%4d thr=%d  %.3f bpw  %6.2f GB/s  %6.2f Gweights/s\n",f,K,nt,bytes*8/w,bytes/dt/1e9,w/dt/1e9);
  return 0;
}
