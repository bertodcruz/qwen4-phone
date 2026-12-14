// NVQ decode + GEMV microbenchmark (A76/A55, NEON dotprod).  K = 2048 inputs per row, int8 activations.
// Every format: per-row fp16 scale, 4-bit scale per 32 weights (64 groups/row = 32 B/row), codes below.
//   V2K4 : 2-dim vectors, 4-bit code, 16x2 int8 codebook in 2 regs (TBL1)        codes 512 B/row  -> 2.133 bpw
//   V4K6 : 4-dim vectors, 6-bit code, 64x4 int8 codebook in 16 regs (TBL4)       codes 384 B/row  -> 1.633 bpw
//   V4K8 : 4-dim vectors, 8-bit code, 256x4 int8 codebook in L1 (1 KB, gather)   codes 512 B/row  -> 2.133 bpw
//   V8K12: 8-dim vectors,12-bit code, 4096x8 int8 codebook in L1 (32 KB, gather) codes 384 B/row  -> 1.633 bpw
// Activations are pre-permuted once per token to match the code layout (free: shared by all rows/experts).
// usage: vqgemv FMT rows cpuset(1|2|6|8) [iters]     FMT in {v2k4,v4k6,v4k8,v8k12,check}
#define _GNU_SOURCE
#include <arm_neon.h>
#include <pthread.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { K = 2048, NG = K / 32, SB = NG / 2 };
static double now(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+t.tv_nsec*1e-9;}
static void pin(int cpu){cpu_set_t s;CPU_ZERO(&s);CPU_SET(cpu,&s);sched_setaffinity(0,sizeof s,&s);}

typedef struct { int fmt, rows, cbytes; uint8_t *codes; uint8_t *sc; __fp16 *rs; int8_t cb[4096 * 8]; } M;
static int cbytes_of(int f){ return (f==0||f==2||f==4||f==6)?512: 384; }
static int sb_of(int f){ return f==6? SB : f>=4? SB/2 : SB; }
static const char* fname[]={"V2K4","V4K6","V4K8","V8K12","V2K4G64","V4K6G64","V2K4F16"};

// ---------- scalar reference decode of row r into w[K] (natural weight order) -------------
static void ref_row(const M*m,int r,int8_t*w,int*gs){
  const uint8_t*c=m->codes+(size_t)r*m->cbytes;
  for(int g=0;g<NG;g++){ uint8_t b=m->sc[(size_t)r*SB+g/2]; gs[g]=1+((g&1)?(b>>4):(b&15)); }
  if(m->fmt==0){ // per 64 weights: 16 bytes; lo nibble j -> pair j, hi nibble j -> pair 16+j
    for(int ch=0;ch<K/64;ch++) for(int j=0;j<16;j++){ uint8_t b=c[ch*16+j];
      int p0=j, p1=16+j; w[ch*64+2*p0]=m->cb[(b&15)*2]; w[ch*64+2*p0+1]=m->cb[(b&15)*2+1];
      w[ch*64+2*p1]=m->cb[(b>>4)*2]; w[ch*64+2*p1+1]=m->cb[(b>>4)*2+1]; }
  } else if(m->fmt==1){ // per 128 weights (32 codes): 16 B lo-nibble plane + 8 B 2-bit plane
    for(int ch=0;ch<K/128;ch++){ const uint8_t*lo=c+ch*24,*hi=lo+16;
      for(int k=0;k<32;k++){ int l = k<16 ? (lo[k]&15) : (lo[k-16]>>4);
        int sh = (k<16) ? ((k<8)?0:2) : ((k<24)?4:6); int hb=(hi[k&7]>>sh)&3; int code=l|(hb<<4);
        for(int d=0;d<4;d++) w[ch*128+4*k+d]=m->cb[code*4+d]; } }
  } else if(m->fmt==2){ for(int k=0;k<K/4;k++) for(int d=0;d<4;d++) w[4*k+d]=m->cb[c[k]*4+d]; }
  else { for(int k=0;k<K/8;k+=2){ const uint8_t*p=c+k/2*3; int c0=p[0]|((p[1]&15)<<8), c1=(p[1]>>4)|(p[2]<<4);
      for(int d=0;d<8;d++){ w[8*k+d]=m->cb[c0*8+d]; w[8*k+8+d]=m->cb[c1*8+d]; } } }
}

// activation permutation per format: xp is what the kernel reads
static void permute_x(int f,const int8_t*x,int8_t*xp){
  if(f==0){ for(int ch=0;ch<K/64;ch++){ const int8_t*s=x+ch*64; int8_t*d=xp+ch*64;
      for(int j=0;j<16;j++){ d[j]=s[2*j]; d[16+j]=s[2*j+1]; d[32+j]=s[32+2*j]; d[48+j]=s[32+2*j+1]; } } }
  else if(f==1){ for(int ch=0;ch<K/128;ch++){ const int8_t*s=x+ch*128; int8_t*d=xp+ch*128;
      // vector A = codes 0..15 (weights 0..63): coordinate planes, then B = codes 16..31
      for(int h=0;h<2;h++) for(int dd=0;dd<4;dd++) for(int j=0;j<16;j++) d[h*64+dd*16+j]=s[h*64+4*j+dd]; } }
  else memcpy(xp,x,K);
}

// ------------------------------- kernels --------------------------------------------------
static inline void row_scales(const uint8_t*s,int32_t*gs){ for(int i=0;i<SB;i++){ gs[2*i]=1+(s[i]&15); gs[2*i+1]=1+(s[i]>>4);} }

static void k_v2k4(const M*m,const int8_t*x,float*y,int r0,int r1){
  const int8x16_t t0=vld1q_s8(m->cb), t1=vld1q_s8(m->cb+16); // cb stored de-interleaved: coord0[16], coord1[16]
  const uint8x16_t m4=vdupq_n_u8(15);
  for(int r=r0;r<r1;r++){
    const uint8_t*c=m->codes+(size_t)r*512; int32_t gs[NG]; row_scales(m->sc+(size_t)r*SB,gs);
    int32x4_t acc=vdupq_n_s32(0);
    for(int ch=0;ch<K/64;ch++){
      uint8x16_t v=vld1q_u8(c+ch*16); const int8_t*xp=x+ch*64;
      uint8x16_t lo=vandq_u8(v,m4), hi=vshrq_n_u8(v,4);
      int32x4_t d0=vdotq_s32(vdotq_s32(vdupq_n_s32(0),vqtbl1q_s8(t0,lo),vld1q_s8(xp)),vqtbl1q_s8(t1,lo),vld1q_s8(xp+16));
      int32x4_t d1=vdotq_s32(vdotq_s32(vdupq_n_s32(0),vqtbl1q_s8(t0,hi),vld1q_s8(xp+32)),vqtbl1q_s8(t1,hi),vld1q_s8(xp+48));
      acc=vmlaq_n_s32(acc,d0,gs[2*ch]); acc=vmlaq_n_s32(acc,d1,gs[2*ch+1]);
    }
    y[r]=(float)vaddvq_s32(acc)*(float)m->rs[r];
  }
}

static void k_v4k6(const M*m,const int8_t*x,float*y,int r0,int r1){
  int8x16x4_t T[4]; for(int d=0;d<4;d++) for(int q=0;q<4;q++) T[d].val[q]=vld1q_s8(m->cb+d*64+q*16); // coord-planar 4x64
  const uint8x16_t m4=vdupq_n_u8(15), m3=vdupq_n_u8(3);
  const int8_t shA[16]={0,0,0,0,0,0,0,0,-2,-2,-2,-2,-2,-2,-2,-2}, shB[16]={-4,-4,-4,-4,-4,-4,-4,-4,-6,-6,-6,-6,-6,-6,-6,-6};
  const int8x16_t sA=vld1q_s8(shA), sB=vld1q_s8(shB);
  for(int r=r0;r<r1;r++){
    const uint8_t*c=m->codes+(size_t)r*384; int32_t gs[NG]; row_scales(m->sc+(size_t)r*SB,gs);
    int32x4_t acc=vdupq_n_s32(0);
    for(int ch=0;ch<K/128;ch++){
      const uint8_t*p=c+ch*24; uint8x16_t lo=vld1q_u8(p); uint8x8_t h=vld1_u8(p+16); uint8x16_t hh=vcombine_u8(h,h);
      uint8x16_t cA=vsliq_n_u8(vandq_u8(lo,m4),vandq_u8(vshlq_u8(hh,sA),m3),4);
      uint8x16_t cB=vsliq_n_u8(vshrq_n_u8(lo,4),vandq_u8(vshlq_u8(hh,sB),m3),4);
      const int8_t*xp=x+ch*128;
      int32x4_t a=vdupq_n_s32(0), b=vdupq_n_s32(0);
      for(int d=0;d<4;d++){ a=vdotq_s32(a,vqtbl4q_s8(T[d],cA),vld1q_s8(xp+d*16)); b=vdotq_s32(b,vqtbl4q_s8(T[d],cB),vld1q_s8(xp+64+d*16)); }
      // lanes of a: codes 0-3,4-7 -> group 4ch ; 8-11,12-15 -> group 4ch+1 ; b likewise groups 4ch+2, 4ch+3
      int32x4_t sa={gs[4*ch],gs[4*ch],gs[4*ch+1],gs[4*ch+1]}, sb={gs[4*ch+2],gs[4*ch+2],gs[4*ch+3],gs[4*ch+3]};
      acc=vmlaq_s32(acc,a,sa); acc=vmlaq_s32(acc,b,sb);
    }
    y[r]=(float)vaddvq_s32(acc)*(float)m->rs[r];
  }
}

static void k_v4k8(const M*m,const int8_t*x,float*y,int r0,int r1){
  const uint32_t*cb=(const uint32_t*)m->cb;
  for(int r=r0;r<r1;r++){
    const uint8_t*c=m->codes+(size_t)r*512; int32_t gs[NG]; row_scales(m->sc+(size_t)r*SB,gs);
    int32x4_t acc=vdupq_n_s32(0);
    for(int g=0;g<NG;g++){ // 32 weights = 8 codes
      const uint8_t*p=c+g*8; const int8_t*xp=x+g*32;
      uint32x4_t w0=vdupq_n_u32(cb[p[0]]); w0=vsetq_lane_u32(cb[p[1]],w0,1); w0=vsetq_lane_u32(cb[p[2]],w0,2); w0=vsetq_lane_u32(cb[p[3]],w0,3);
      uint32x4_t w1=vdupq_n_u32(cb[p[4]]); w1=vsetq_lane_u32(cb[p[5]],w1,1); w1=vsetq_lane_u32(cb[p[6]],w1,2); w1=vsetq_lane_u32(cb[p[7]],w1,3);
      int32x4_t d=vdotq_s32(vdotq_s32(vdupq_n_s32(0),vreinterpretq_s8_u32(w0),vld1q_s8(xp)),vreinterpretq_s8_u32(w1),vld1q_s8(xp+16));
      acc=vmlaq_n_s32(acc,d,gs[g]);
    }
    y[r]=(float)vaddvq_s32(acc)*(float)m->rs[r];
  }
}

static void k_v8k12(const M*m,const int8_t*x,float*y,int r0,int r1){
  const uint64_t*cb=(const uint64_t*)m->cb;
  for(int r=r0;r<r1;r++){
    const uint8_t*c=m->codes+(size_t)r*384; int32_t gs[NG]; row_scales(m->sc+(size_t)r*SB,gs);
    int32x4_t acc=vdupq_n_s32(0);
    for(int g=0;g<NG;g++){ // 32 weights = 4 codes = 6 bytes
      const uint8_t*p=c+g*6; uint32_t u0=p[0]|(p[1]<<8)|(p[2]<<16), u1=p[3]|(p[4]<<8)|(p[5]<<16);
      uint64x2_t w0=vcombine_u64(vcreate_u64(cb[u0&4095]),vcreate_u64(cb[u0>>12]));
      uint64x2_t w1=vcombine_u64(vcreate_u64(cb[u1&4095]),vcreate_u64(cb[u1>>12]));
      const int8_t*xp=x+g*32;
      int32x4_t d=vdotq_s32(vdotq_s32(vdupq_n_s32(0),vreinterpretq_s8_u64(w0),vld1q_s8(xp)),vreinterpretq_s8_u64(w1),vld1q_s8(xp+16));
      acc=vmlaq_n_s32(acc,d,gs[g]);
    }
    y[r]=(float)vaddvq_s32(acc)*(float)m->rs[r];
  }
}

static void k_v2k4g(const M*m,const int8_t*x,float*y,int r0,int r1){ // G64: one 4-bit scale per 64 weights
  const int8x16_t t0=vld1q_s8(m->cb), t1=vld1q_s8(m->cb+16); const uint8x16_t m4=vdupq_n_u8(15);
  for(int r=r0;r<r1;r++){
    const uint8_t*c=m->codes+(size_t)r*512; const uint8_t*sc=m->sc+(size_t)r*(SB/2);
    int32x4_t acc=vdupq_n_s32(0);
    for(int ch=0;ch<K/64;ch+=2){
      int s0=1+(sc[ch/2]&15), s1=1+(sc[ch/2]>>4);
      for(int u=0;u<2;u++){
        uint8x16_t v=vld1q_u8(c+(ch+u)*16); const int8_t*xp=x+(ch+u)*64;
        uint8x16_t lo=vandq_u8(v,m4), hi=vshrq_n_u8(v,4);
        int32x4_t d=vdotq_s32(vdotq_s32(vdotq_s32(vdotq_s32(vdupq_n_s32(0),vqtbl1q_s8(t0,lo),vld1q_s8(xp)),vqtbl1q_s8(t1,lo),vld1q_s8(xp+16)),
                     vqtbl1q_s8(t0,hi),vld1q_s8(xp+32)),vqtbl1q_s8(t1,hi),vld1q_s8(xp+48));
        acc=vmlaq_n_s32(acc,d,u?s1:s0);
      }
    }
    y[r]=(float)vaddvq_s32(acc)*(float)m->rs[r];
  }
}
static void k_v4k6g(const M*m,const int8_t*x,float*y,int r0,int r1){
  int8x16x4_t T[4]; for(int d=0;d<4;d++) for(int q=0;q<4;q++) T[d].val[q]=vld1q_s8(m->cb+d*64+q*16);
  const uint8x16_t m4=vdupq_n_u8(15), m3=vdupq_n_u8(3);
  const int8_t shA[16]={0,0,0,0,0,0,0,0,-2,-2,-2,-2,-2,-2,-2,-2}, shB[16]={-4,-4,-4,-4,-4,-4,-4,-4,-6,-6,-6,-6,-6,-6,-6,-6};
  const int8x16_t sA=vld1q_s8(shA), sB=vld1q_s8(shB);
  for(int r=r0;r<r1;r++){
    const uint8_t*c=m->codes+(size_t)r*384; const uint8_t*sc=m->sc+(size_t)r*(SB/2);
    int32x4_t acc=vdupq_n_s32(0);
    for(int ch=0;ch<K/128;ch++){
      const uint8_t*p=c+ch*24; uint8x16_t lo=vld1q_u8(p); uint8x8_t h=vld1_u8(p+16); uint8x16_t hh=vcombine_u8(h,h);
      uint8x16_t cA=vsliq_n_u8(vandq_u8(lo,m4),vandq_u8(vshlq_u8(hh,sA),m3),4);
      uint8x16_t cB=vsliq_n_u8(vshrq_n_u8(lo,4),vandq_u8(vshlq_u8(hh,sB),m3),4);
      const int8_t*xp=x+ch*128; int32x4_t a=vdupq_n_s32(0), b=vdupq_n_s32(0);
      for(int d=0;d<4;d++){ a=vdotq_s32(a,vqtbl4q_s8(T[d],cA),vld1q_s8(xp+d*16)); b=vdotq_s32(b,vqtbl4q_s8(T[d],cB),vld1q_s8(xp+64+d*16)); }
      acc=vmlaq_n_s32(acc,a,1+(sc[ch]&15)); acc=vmlaq_n_s32(acc,b,1+(sc[ch]>>4));
    }
    y[r]=(float)vaddvq_s32(acc)*(float)m->rs[r];
  }
}

static void k_v2k4f(const M*m,const int8_t*x,float*y,int r0,int r1){ // G64, per-group 4-bit scale + 4-bit codebook id (16 books x 32 B in L1)
  const uint8x16_t m4=vdupq_n_u8(15);
  for(int r=r0;r<r1;r++){
    const uint8_t*c=m->codes+(size_t)r*512; const uint8_t*sc=m->sc+(size_t)r*SB;
    int32x4_t acc=vdupq_n_s32(0);
    for(int ch=0;ch<K/64;ch++){
      uint8_t b=sc[ch]; const int8_t*cb=m->cb+(b>>4)*32;
      int8x16_t t0=vld1q_s8(cb), t1=vld1q_s8(cb+16);
      uint8x16_t v=vld1q_u8(c+ch*16); const int8_t*xp=x+ch*64;
      uint8x16_t lo=vandq_u8(v,m4), hi=vshrq_n_u8(v,4);
      int32x4_t d=vdotq_s32(vdotq_s32(vdotq_s32(vdotq_s32(vdupq_n_s32(0),vqtbl1q_s8(t0,lo),vld1q_s8(xp)),vqtbl1q_s8(t1,lo),vld1q_s8(xp+16)),
                   vqtbl1q_s8(t0,hi),vld1q_s8(xp+32)),vqtbl1q_s8(t1,hi),vld1q_s8(xp+48));
      acc=vmlaq_n_s32(acc,d,1+(b&15));
    }
    y[r]=(float)vaddvq_s32(acc)*(float)m->rs[r];
  }
}
typedef void (*KF)(const M*,const int8_t*,float*,int,int);
static KF kern[]={k_v2k4,k_v4k6,k_v4k8,k_v8k12,k_v2k4g,k_v4k6g,k_v2k4f};

static M* mk(int f,int rows){
  M*m=calloc(1,sizeof(M)); m->fmt=f; m->rows=rows; m->cbytes=cbytes_of(f);
  size_t n=(size_t)rows*m->cbytes; m->codes=aligned_alloc(64,(n+63)&~63ul);
  uint32_t s=12345; for(size_t i=0;i<n;i++){ s=s*1664525u+1013904223u; m->codes[i]=s>>24; }
  m->sc=aligned_alloc(64,(size_t)rows*SB); for(size_t i=0;i<(size_t)rows*SB;i++){ s=s*1664525u+1013904223u; m->sc[i]=s>>24; }
  m->rs=aligned_alloc(64,rows*2); for(int i=0;i<rows;i++) m->rs[i]=0.001f;
  for(int i=0;i<4096*8;i++){ s=s*1664525u+1013904223u; m->cb[i]=(int8_t)((s>>24)%61-30); }
  return m;
}
static size_t mbytes(const M*m){ return (size_t)m->rows*(m->cbytes+sb_of(m->fmt)+2); }

// reference check: kernel vs scalar decode (cb layout differs per kernel for v2k4/v4k6: planar)
static int check(int f){
  int rows=64; M*m=mk(f,rows); int8_t x[K],xp[K]; for(int i=0;i<K;i++) x[i]=rand()%41-20;
  permute_x(f,x,xp); float y[64]; kern[f](m,xp,y,0,rows);
  // build natural-layout codebook view for reference
  M ref=*m; memcpy(ref.cb,m->cb,sizeof m->cb);
  if(f==0) for(int c=0;c<16;c++){ ref.cb[c*2]=m->cb[c]; ref.cb[c*2+1]=m->cb[16+c]; }
  if(f==1) for(int c=0;c<64;c++) for(int d=0;d<4;d++) ref.cb[c*4+d]=m->cb[d*64+c];
  double maxe=0; for(int r=0;r<rows;r++){ int8_t w[K]; int gs[NG]; ref_row(&ref,r,w,gs); long s=0;
    for(int i=0;i<K;i++) s+=(long)w[i]*x[i]*gs[i/32]; double e=y[r]-(double)s*(float)m->rs[r]; if(e<0)e=-e; if(e>maxe)maxe=e; }
  printf("check %s max abs err %.3g\n",fname[f],maxe); return maxe>1e-2;
}

typedef struct { int cpu; const M*m; const int8_t*x; float*y; int iters; double dt; } T;
static volatile int ready, go; static int nxt, total; enum{CH=64};
static void* th(void*p){ T*t=p; pin(t->cpu); __atomic_add_fetch(&ready,1,__ATOMIC_SEQ_CST); while(!go){}
  double t0=now(); KF k=kern[t->m->fmt];
  for(;;){ int a=__atomic_fetch_add(&nxt,CH,__ATOMIC_RELAXED); if(a>=t->iters*total) break; int r=a%total; k(t->m,t->x,t->y,r,r+CH); }
  t->dt=now()-t0; return 0; }

int main(int argc,char**argv){
  if(argc>1&&!strcmp(argv[1],"check")){ int bad=0; for(int f=0;f<4;f++) bad|=check(f); return bad; }
  int f=-1; for(int i=0;i<7;i++) if(!strcasecmp(argv[1],fname[i])) f=i; if(f<0){fprintf(stderr,"fmt?\n");return 1;}
  int rows=argc>2?atoi(argv[2]):262144, set=argc>3?atoi(argv[3]):8, iters=argc>4?atoi(argv[4]):10;
  int c1[]={7},c2[]={6,7},c6[]={0,1,2,3,4,5},c8[]={6,7,0,1,2,3,4,5}; const int*cp=set==1?c1:set==2?c2:set==6?c6:c8;
  M*m=mk(f,rows); int8_t x[K],xp[K]; for(int i=0;i<K;i++) x[i]=rand()%41-20; permute_x(f,x,xp);
  float*y=aligned_alloc(64,rows*4); kern[f](m,xp,y,0,rows); // warm + page-in
  pthread_t h[8]; T ts[8]; total=rows; nxt=0; ready=0; go=0;
  for(int i=0;i<set;i++){ ts[i]=(T){cp[i],m,xp,y,iters,0}; pthread_create(&h[i],0,th,&ts[i]); }
  while(ready<set){} double t0=now(); go=1; for(int i=0;i<set;i++) pthread_join(h[i],0); double dt=(now()-t0)/iters;
  double gb=mbytes(m)/1e9, gw=(double)rows*K/1e9;
  printf("%-5s cpus=%d  %.3f bpw  %6.2f GB/s  %6.2f Gweights/s  (%.0f MB matrix)\n",fname[f],set,mbytes(m)*8.0/((double)rows*K),gb/dt,gw/dt,gb*1e3);
  return 0;
}
