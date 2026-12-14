// Nord engine kernels v2: 4-row interleaved GEMV, int32 per-block accumulate, float per-block fma.
// Formats (block = 64 weights):
//   Q2R: 4 rows x 16B (2-bit) + 4 rows x (fp16 d, fp16 m)       -> 2.5 bpw
//   Q4R: 4 rows x 32B (4-bit) + 4 rows x (fp16 d, fp16 m)       -> 4.5 bpw
//   Q3R: 4 rows x (16B low2 + 8B hi1) + 4 x (fp16 d, fp16 m)    -> 3.5 bpw
// value = d * q + m ; y = sum_b d_b * (q.x)_b * xd_b + m_b * xs_b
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

enum { BK = 64 };
#include <sys/mman.h>
#ifndef MAP_HUGE_1GB
#define MAP_HUGE_1GB (30<<26)
#endif
static void* halloc(size_t n){ if(getenv("HUGE")){ size_t g=1ul<<30; size_t m=(n+g-1)&~(g-1);
  void*p=mmap(0,m,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS|MAP_HUGETLB|MAP_HUGE_1GB,-1,0);
  if(p!=MAP_FAILED) return p; perror("hugetlb 1G mmap"); }
  return aligned_alloc(64,(n+63)&~63ul); }
typedef struct { int rows, K, bits; uint8_t *q; __fp16 *dm; size_t qbytes_per_grp_blk; } W; // groups of 4 rows

static size_t qpb(int bits){ return bits==2?16: bits==3?24: 32; } // bytes per row per block
static W mkW(int rows,int K,int bits){
  W w={rows,K,bits}; size_t nblk=(size_t)rows*K/BK; w.qbytes_per_grp_blk=4*qpb(bits);
  w.q=halloc(nblk*qpb(bits)); w.dm=halloc(nblk*4);
  for(size_t i=0;i<nblk*qpb(bits);i++) w.q[i]=(uint8_t)(i*2654435761u>>13);
  for(size_t i=0;i<nblk*2;i+=2){w.dm[i]=0.01f;w.dm[i+1]=-0.02f;}
  return w;
}
static size_t wbytes(W*w){return (size_t)w->rows*w->K/BK*(qpb(w->bits)+4);}

typedef struct { int8_t *q; float *d; float *s; } X; // per 64-block: d (scale), s (sum q * d)

// rows [g0*4, g1*4)
static void gemv(const W*w,const X*x,float*y,int g0,int g1){
  const int nb=w->K/BK; const uint8x16_t m3=vdupq_n_u8(3), m4=vdupq_n_u8(15);
  for(int g=g0;g<g1;g++){
    float32x4_t acc=vdupq_n_f32(0);
    const uint8_t*q=w->q+(size_t)g*nb*w->qbytes_per_grp_blk;
    const __fp16*dm=w->dm+(size_t)g*nb*8;
    for(int b=0;b<nb;b++){
      const int8_t*xq=x->q+b*BK;
      int8x16_t x0=vld1q_s8(xq),x1=vld1q_s8(xq+16),x2=vld1q_s8(xq+32),x3=vld1q_s8(xq+48);
      int32x4_t a0=vdupq_n_s32(0),a1=a0,a2=a0,a3=a0;
      __builtin_prefetch(q+512);
      if(w->bits==2){
        uint8x16_t v0=vld1q_u8(q),v1=vld1q_u8(q+16),v2=vld1q_u8(q+32),v3=vld1q_u8(q+48); q+=64;
#define D2(a,v) a=vdotq_s32(a,vreinterpretq_s8_u8(vandq_u8(v,m3)),x0); a=vdotq_s32(a,vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(v,2),m3)),x1); \
                a=vdotq_s32(a,vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(v,4),m3)),x2); a=vdotq_s32(a,vreinterpretq_s8_u8(vshrq_n_u8(v,6)),x3);
        D2(a0,v0) D2(a1,v1) D2(a2,v2) D2(a3,v3)
      } else if(w->bits==4){
#define D4(a,p) { uint8x16_t u=vld1q_u8(p),v=vld1q_u8(p+16); \
                a=vdotq_s32(a,vreinterpretq_s8_u8(vandq_u8(u,m4)),x0); a=vdotq_s32(a,vreinterpretq_s8_u8(vshrq_n_u8(u,4)),x1); \
                a=vdotq_s32(a,vreinterpretq_s8_u8(vandq_u8(v,m4)),x2); a=vdotq_s32(a,vreinterpretq_s8_u8(vshrq_n_u8(v,4)),x3); }
        D4(a0,q) D4(a1,q+32) D4(a2,q+64) D4(a3,q+96) q+=128;
      } else { // 3-bit: low 2 bits like Q2R (16B) + high bit plane 8B: bit i of byte j -> value j*8+i ... use bit-sliced
#define D3(a,p) { uint8x16_t v=vld1q_u8(p); uint8x8_t h=vld1_u8(p+16); uint8x16_t hh=vcombine_u8(h,h); \
                uint8x16_t h0=vandq_u8(vshlq_n_u8(hh,2),vdupq_n_u8(4)), h1=vandq_u8(vshlq_n_u8(hh,1),vdupq_n_u8(4)); \
                uint8x16_t h2=vandq_u8(hh,vdupq_n_u8(4)), h3=vandq_u8(vshrq_n_u8(hh,1),vdupq_n_u8(4)); \
                a=vdotq_s32(a,vreinterpretq_s8_u8(vorrq_u8(vandq_u8(v,m3),h0)),x0); \
                a=vdotq_s32(a,vreinterpretq_s8_u8(vorrq_u8(vandq_u8(vshrq_n_u8(v,2),m3),h1)),x1); \
                a=vdotq_s32(a,vreinterpretq_s8_u8(vorrq_u8(vandq_u8(vshrq_n_u8(v,4),m3),h2)),x2); \
                a=vdotq_s32(a,vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(v,6),h3)),x3); }
        D3(a0,q) D3(a1,q+24) D3(a2,q+48) D3(a3,q+72) q+=96;
      }
      int32x4_t s=vpaddq_s32(vpaddq_s32(a0,a1),vpaddq_s32(a2,a3)); // [r0 r1 r2 r3]
      float16x8_t dmv=vld1q_f16(dm); dm+=8;                          // d0 m0 d1 m1 d2 m2 d3 m3
      float32x4_t lo=vcvt_f32_f16(vget_low_f16(dmv)), hi=vcvt_f32_f16(vget_high_f16(dmv));
      float32x4_t d=vuzp1q_f32(lo,hi), m=vuzp2q_f32(lo,hi);
      acc=vfmaq_n_f32(acc,vmulq_f32(d,vcvtq_f32_s32(s)),x->d[b]);
      acc=vfmaq_n_f32(acc,m,x->s[b]);
    }
    vst1q_f32(y+g*4,acc);
  }
}

typedef struct { int cpu; const W*w; const X*x; float*y; int g0,g1; volatile int*go; int iters; double dt; } T;
static volatile int ready; static int gnext; static int gtotal; enum{CH=32};
static void* gv(void*p){T*t=p;pin(t->cpu);gemv(t->w,t->x,t->y,t->g0,t->g1);__atomic_add_fetch(&ready,1,__ATOMIC_SEQ_CST);while(!*t->go){}double t0=now(); if(getenv("DYN")){ for(;;){int k=__atomic_fetch_add(&gnext,CH,__ATOMIC_RELAXED); if(k>=t->iters*gtotal)break; int g=k%gtotal; int e=g+CH>gtotal?gtotal:g+CH; gemv(t->w,t->x,t->y,g,e);} } else for(int it=0;it<t->iters;it++) gemv(t->w,t->x,t->y,t->g0,t->g1);t->dt=now()-t0;if(getenv("SHOWCPU"))fprintf(stderr,"thread want cpu%d ran on cpu%d\n",t->cpu,sched_getcpu());return 0;}

// split groups across cpus with weights (A76 share vs A55 share)
static double run(int n,const int*cpus,const float*share,const W*w,const X*x,float*y,int iters){
  pthread_t th[8];T ts[8];volatile int go=0;int G=w->rows/4;double tot=0;for(int i=0;i<n;i++)tot+=share[i];
  double acc=0;for(int i=0;i<n;i++){int g0=(int)(G*acc/tot);acc+=share[i];int g1=(int)(G*acc/tot);
    ts[i]=(T){cpus[i],w,x,y,g0,g1,&go,iters,0};pthread_create(&th[i],0,gv,&ts[i]);}
  gtotal=w->rows/4; gnext=0; while(ready<n){} go=1;double mx=0;for(int i=0;i<n;i++){pthread_join(th[i],0);if(ts[i].dt>mx)mx=ts[i].dt;}ready=0;return mx/iters;}

int main(int argc,char**argv){
  int K=2048, rows=argc>1?atoi(argv[1]):524288;
  float a55=argc>2?atof(argv[2]):0.35f; // relative A55 speed vs A76
  int c1[]={7},c2[]={6,7},c6[]={0,1,2,3,4,5},c8[]={6,7,0,1,2,3,4,5};
  float s1[]={1},s2[]={1,1},s6[]={1,1,1,1,1,1},s8[]={1,1,a55,a55,a55,a55,a55,a55};
  X x; x.q=aligned_alloc(64,K); x.d=malloc(K/BK*4); x.s=malloc(K/BK*4);
  for(int i=0;i<K;i++)x.q[i]=rand()%31-15; for(int b=0;b<K/BK;b++){x.d[b]=0.02f;x.s[b]=1.f;}
  float*y=aligned_alloc(64,rows*4);
  int bl[]={4,3,2};
  if(argc>3){ int bits=atoi(argv[3]); W w=mkW(rows,K,bits); double gb=wbytes(&w)/1e9; int which=argc>4?atoi(argv[4]):1;
    const int*cp= which==1?c1: which==2?c2: which==6?c6: c8; const float*sh= which==1?s1: which==2?s2: which==6?s6: s8;
    printf("Q%dR set%d %.1f GB/s\n",bits,which,gb/run(which,cp,sh,&w,&x,y,20)); return 0; }
  for(int i=0;i<3;i++){
    W w=mkW(rows,K,bl[i]); double gb=wbytes(&w)/1e9;
    gemv(&w,&x,y,0,rows/4); // warm
    printf("== Q%dR %.2f GB (%.2f bpw)  A76x1 %5.1f  A76x2 %5.1f  A55x6 %5.1f  all8 %5.1f GB/s\n",bl[i],gb,wbytes(&w)*8.0/((double)rows*K),
      gb/run(1,c1,s1,&w,&x,y,8),gb/run(2,c2,s2,&w,&x,y,8),gb/run(6,c6,s6,&w,&x,y,8),gb/run(8,c8,s8,&w,&x,y,8));
    free(w.q);free(w.dm);
  }
  return 0;
}
