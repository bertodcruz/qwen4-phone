// Nord engine microbench: real read bandwidth + GEMV kernels for 4/3/2-bit weights on SM7250.
// build: aarch64-linux-android29-clang -O3 -march=armv8.2-a+dotprod+fp16 -pthread membw.c -o membw
#define _GNU_SOURCE
#include <arm_neon.h>
#include <pthread.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+t.tv_nsec*1e-9;}
static void pin(int cpu){cpu_set_t s;CPU_ZERO(&s);CPU_SET(cpu,&s);sched_setaffinity(0,sizeof s,&s);}

// ---------- weight formats (K = 2048 inputs per row, blocks of 32) ----------
// q4: 16 bytes nibbles + fp16 scale + fp16 min  -> 4.5..5 bpw (we use scale+min: 5.0)
// q2: 8 bytes (4 vals/byte) + fp16 scale + fp16 min -> 3.0 bpw ... use 64-blocks: 2.5 bpw
// q3: q2 plane + 1-bit plane (4 bytes) per 32 -> 3.5 bpw (64-blocks: 3.25)
typedef struct { int rows, K, bits; uint8_t *q; __fp16 *sc, *mn; } W;

static W mkW(int rows,int K,int bits){
  W w={rows,K,bits}; size_t nb=(size_t)rows*K/32;
  size_t qb = bits==4? 16 : bits==2? 8 : 12;
  w.q=aligned_alloc(64,nb*qb); w.sc=aligned_alloc(64,nb*2); w.mn=aligned_alloc(64,nb*2);
  for(size_t i=0;i<nb*qb;i++) w.q[i]=rand();
  for(size_t i=0;i<nb;i++){w.sc[i]=0.01f;w.mn[i]=-0.05f;}
  return w;
}
static size_t wbytes(W*w){size_t nb=(size_t)w->rows*w->K/32;return nb*((w->bits==4?16:w->bits==2?8:12)+4);}

// x quantized to int8 per 32-block with float scale, plus per-block sum for the min term
typedef struct { int8_t *q; float *d; float *s; } X;

static inline int32x4_t dot16(int32x4_t a,int8x16_t w,int8x16_t x){return vdotq_s32(a,w,x);}

static void gemv(W*w,X*x,float*y,int r0,int r1){
  const int nb=w->K/32; const uint8x16_t m4=vdupq_n_u8(0xF), m2=vdupq_n_u8(3);
  for(int r=r0;r<r1;r++){
    float acc=0;
    for(int b=0;b<nb;b++){
      size_t bi=(size_t)r*nb+b; int32x4_t a=vdupq_n_s32(0);
      const int8x16_t x0=vld1q_s8(x->q+b*32), x1=vld1q_s8(x->q+b*32+16);
      if(w->bits==4){
        uint8x16_t v=vld1q_u8(w->q+bi*16);
        a=dot16(a,vreinterpretq_s8_u8(vandq_u8(v,m4)),x0);
        a=dot16(a,vreinterpretq_s8_u8(vshrq_n_u8(v,4)),x1);
      } else if(w->bits==2){
        uint8x8_t v=vld1_u8(w->q+bi*8); uint8x16_t vv=vcombine_u8(v,v);
        uint8x16_t lo=vandq_u8(vv,m2); uint8x16_t hi=vandq_u8(vshrq_n_u8(vv,2),m2);
        uint8x16_t l2=vandq_u8(vshrq_n_u8(vv,4),m2); uint8x16_t h2=vshrq_n_u8(vv,6);
        // 32 weights: (lo|hi) low halves form w0..15, (l2|h2) form w16..31
        a=dot16(a,vreinterpretq_s8_u8(vcombine_u8(vget_low_u8(lo),vget_low_u8(hi))),x0);
        a=dot16(a,vreinterpretq_s8_u8(vcombine_u8(vget_low_u8(l2),vget_low_u8(h2))),x1);
      } else { // 3-bit: 8B 2-bit plane + 4B high-bit plane
        const uint8_t*p=w->q+bi*12; uint8x8_t v=vld1_u8(p); uint8x16_t vv=vcombine_u8(v,v);
        uint32_t hb; memcpy(&hb,p+8,4);
        uint8x16_t lo=vandq_u8(vv,m2), hi=vandq_u8(vshrq_n_u8(vv,2),m2), l2=vandq_u8(vshrq_n_u8(vv,4),m2), h2=vshrq_n_u8(vv,6);
        uint8x16_t w0=vcombine_u8(vget_low_u8(lo),vget_low_u8(hi)), w1=vcombine_u8(vget_low_u8(l2),vget_low_u8(h2));
        static const uint8_t bitsel[16]={1,2,4,8,16,32,64,128,1,2,4,8,16,32,64,128};
        uint8x16_t bs=vld1q_u8(bitsel);
        uint8x16_t hb0=vcombine_u8(vdup_n_u8(hb&0xff),vdup_n_u8((hb>>8)&0xff));
        uint8x16_t hb1=vcombine_u8(vdup_n_u8((hb>>16)&0xff),vdup_n_u8(hb>>24));
        w0=vorrq_u8(w0,vandq_u8(vtstq_u8(hb0,bs),vdupq_n_u8(4)));
        w1=vorrq_u8(w1,vandq_u8(vtstq_u8(hb1,bs),vdupq_n_u8(4)));
        a=dot16(a,vreinterpretq_s8_u8(w0),x0); a=dot16(a,vreinterpretq_s8_u8(w1),x1);
      }
      acc += (float)w->sc[bi]*x->d[b]*vaddvq_s32(a) + (float)w->mn[bi]*x->s[b];
    }
    y[r]=acc;
  }
}

typedef struct { int cpu; W*w; X*x; float*y; int r0,r1; volatile int*go; int iters; size_t bytes; uint64_t sink; } T;
static void* rd(void*p){T*t=p;pin(t->cpu);while(!*t->go);uint64x2_t s=vdupq_n_u64(0);
  for(int it=0;it<t->iters;it++){const uint64_t*b=(const uint64_t*)t->w->q+t->r0;const uint64_t*e=(const uint64_t*)t->w->q+t->r1;
    for(;b<e;b+=8){s=vaddq_u64(s,vld1q_u64(b));s=vaddq_u64(s,vld1q_u64(b+2));s=vaddq_u64(s,vld1q_u64(b+4));s=vaddq_u64(s,vld1q_u64(b+6));}}
  t->sink=vgetq_lane_u64(s,0);return 0;}
static void* gv(void*p){T*t=p;pin(t->cpu);while(!*t->go);for(int it=0;it<t->iters;it++)gemv(t->w,t->x,t->y,t->r0,t->r1);return 0;}

static double run(int n,const int*cpus,void*(*fn)(void*),W*w,X*x,float*y,int iters,int rowsplit){
  pthread_t th[8];T ts[8];volatile int go=0;size_t qb=(size_t)w->rows*w->K/32*(w->bits==4?16:w->bits==2?8:12); size_t total=rowsplit? (size_t)w->rows : qb/64*8;
  for(int i=0;i<n;i++){ts[i]=(T){cpus[i],w,x,y,(int)(total*i/n),(int)(total*(i+1)/n),&go,iters};pthread_create(&th[i],0,fn,&ts[i]);}
  double t0=now();go=1;for(int i=0;i<n;i++)pthread_join(th[i],0);return now()-t0;}

int main(int argc,char**argv){
  int K=2048, rows=argc>1?atoi(argv[1]):786432; // ~1.6B weights -> well above caches
  int sets[][9]={{1,7},{2,6,7},{4,0,1,2,3},{6,0,1,2,3,4,5},{8,0,1,2,3,4,5,6,7}};
  const char*names[]={"A76x1","A76x2","A55x4","A55x6","all8"};
  X x; x.q=aligned_alloc(64,K); x.d=malloc(K/32*4); x.s=malloc(K/32*4);
  for(int i=0;i<K;i++)x.q[i]=rand()%31-15; for(int b=0;b<K/32;b++){x.d[b]=0.02f;x.s[b]=1.f;}
  float*y=aligned_alloc(64,rows*4);
  for(int bits=4;bits>=2;bits--){
    W w=mkW(rows,K,bits); double gb=wbytes(&w)/1e9;
    printf("== %d-bit  %.2f GB weights (%.2f bpw)\n",bits,gb,wbytes(&w)*8.0/((double)rows*K));
    for(int s=0;s<5;s++){
      int n=sets[s][0];
      double tr=run(n,sets[s]+1,rd,&w,&x,y,3,0)/3, tg=run(n,sets[s]+1,gv,&w,&x,y,3,1)/3;
      printf("  %-6s read %5.1f GB/s   gemv %5.1f GB/s  (%.0f%% of read)\n",names[s],gb/tr,gb/tg,100*tr/tg);
    }
    free(w.q);free(w.sc);free(w.mn);
  }
  return 0;
}
