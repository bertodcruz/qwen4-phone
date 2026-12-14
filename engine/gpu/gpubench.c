// Adreno OpenCL batched-GEMV microbenchmark for speculative verification.
// usage:
//   gpubench gemm <fmt:f16|i8|q4|q2> <dot:0|1> <Ns e.g. 1,4,8,16> [MB of weights=64] [K=2048] [secs per N=1.5] [wg=64]
//   gpubench launch            kernel launch overhead
//   gpubench seq <fmt> <dot> <N> <M> <K> <kernels per pass>   back-to-back small GEMMs (decode-pass shape)
//   gpubench cpuread [MB]      CPU read GB/s of a mapped ALLOC_HOST_PTR buffer vs malloc
#define _GNU_SOURCE
#include "clload.h"
#include <arm_neon.h>
#include <math.h>
#include <stdint.h>
#include <string.h>
#include <time.h>
static double now(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+t.tv_nsec*1e-9;}
static size_t WG=128; static int RR=1, GG=0; static int gper(int N){ int g=GG?GG:N; return g>N?N:g; }
static cl_context ctx; static cl_device_id dev; static cl_command_queue q; static char* src;
static uint32_t rs=12345; static uint32_t rnd(void){rs^=rs<<13;rs^=rs>>17;rs^=rs<<5;return rs;}

static void init(void){ cl_load(); cl_platform_id pl; CK(p_clGetPlatformIDs(1,&pl,0)); CK(p_clGetDeviceIDs(pl,CL_DEVICE_TYPE_GPU,1,&dev,0));
  cl_int e; ctx=p_clCreateContext(0,1,&dev,0,0,&e); CK(e); q=p_clCreateCommandQueue(ctx,dev,CL_QUEUE_PROFILING_ENABLE,&e); CK(e);
  const char*fn=getenv("CLSRC")?getenv("CLSRC"):"gemm.cl"; FILE*f=fopen(fn,"rb"); if(!f){perror(fn);exit(1);} src=malloc(1<<20); size_t n=fread(src,1,(1<<20)-1,f); src[n]=0; fclose(f); }
static char* loadsrc(const char*fn){ FILE*f=fopen(fn,"rb"); if(!f){perror(fn);exit(1);} char*b=malloc(1<<20); size_t n=fread(b,1,(1<<20)-1,f); b[n]=0; fclose(f); return b; }
static cl_program build_src(const char*s,const char*opts);
static cl_program build(const char*opts){ return build_src(src,opts); }
static cl_program build_src(const char*s,const char*opts){ cl_int e; cl_program p=p_clCreateProgramWithSource(ctx,1,&s,0,&e); CK(e);
  e=p_clBuildProgram(p,1,&dev,opts,0,0); if(e){ static char log[1<<16]; p_clGetProgramBuildInfo(p,dev,CL_PROGRAM_BUILD_LOG,sizeof log,log,0); fprintf(stderr,"build(%s): %s\n",opts,log); exit(1);} return p; }
// zero-copy buffer: driver allocates host-visible memory, CPU writes it through a map, GPU reads the same pages
static cl_mem zbuf(size_t bytes, void** host){ cl_int e; cl_mem m=p_clCreateBuffer(ctx,CL_MEM_READ_WRITE|CL_MEM_ALLOC_HOST_PTR,bytes,0,&e); CK(e);
  *host=p_clEnqueueMapBuffer(q,m,CL_TRUE,CL_MAP_READ|CL_MAP_WRITE,0,bytes,0,0,0,&e); CK(e); return m; }
static void unmap(cl_mem m, void*h){ CK(p_clEnqueueUnmapMemObject(q,m,h,0,0,0)); CK(p_clFinish(q)); }
static double evt_us(cl_event ev){ cl_ulong a,b; p_clGetEventProfilingInfo(ev,CL_PROFILING_COMMAND_START,sizeof a,&a,0); p_clGetEventProfilingInfo(ev,CL_PROFILING_COMMAND_END,sizeof b,&b,0); return (b-a)*1e-3; }

typedef struct { int fmt,dot,N,M,K; cl_mem W,X,S,Y,XS; void *w,*x,*s,*xs; size_t wbytes; cl_program p; cl_kernel k; } G;
static int fmtid(const char*s){ return !strcmp(s,"f16")?0:!strcmp(s,"i8")?1:!strcmp(s,"q4")?2:3; }
static double bpw(int fmt){ return fmt==0?16: fmt==1?8: fmt==2?4.5: 2.5; }   // incl. scales for q4/q2 (d,m per 64)
static void gsetup(G*g){
  int M=g->M,K=g->K,N=g->N; char o[256]; snprintf(o,sizeof o,"%s -cl-fast-relaxed-math -DWGS=%zu -DR=%d -DN=%d -DK=%d -DM=%d -DFMT=%d -DDOT=%d",getenv("CLOPT")?getenv("CLOPT"):"",WG,RR,N,K,M,g->fmt,g->dot);
  if(getenv("CLSRC")) g->p=build(o); else { char fn[128]; if(getenv("OLDK")) snprintf(fn,sizeof fn,"k/%sf%d_d%d_N%d_g%d_r%d.cl",getenv("V2")?"v2_":"",g->fmt,g->fmt==0?0:g->dot,N,gper(N),RR); else snprintf(fn,sizeof fn,"%s/f%d_g%d_r%d.cl",getenv("KDIR")?getenv("KDIR"):"kt",g->fmt,gper(N),RR); char*s2=loadsrc(fn); g->p=build_src(s2,o); free(s2); }
  cl_int e; g->k=p_clCreateKernel(g->p,"gemm",&e); CK(e);
  if(getenv("KINFO")){ size_t wgs; cl_ulong pm,lm; p_clGetKernelWorkGroupInfo(g->k,dev,CL_KERNEL_WORK_GROUP_SIZE,sizeof wgs,&wgs,0);
    p_clGetKernelWorkGroupInfo(g->k,dev,CL_KERNEL_PRIVATE_MEM_SIZE,sizeof pm,&pm,0); p_clGetKernelWorkGroupInfo(g->k,dev,CL_KERNEL_LOCAL_MEM_SIZE,sizeof lm,&lm,0);
    printf("kinfo fmt=%d dot=%d N=%d R=%d: max WG %zu, private %llu B, local %llu B\n",g->fmt,g->dot,N,RR,wgs,(unsigned long long)pm,(unsigned long long)lm); }
  size_t wb = g->fmt==0? (size_t)M*K*2 : g->fmt==1? (size_t)M*K : g->fmt==2? (size_t)M*K/2 : (size_t)M*K/4;
  size_t xb = (size_t)N*K*2, sb = g->fmt==1? (size_t)M*8 : (size_t)M*(K/64)*4, xsb=(size_t)N*(K/64+1)*8;
  g->W=zbuf(wb,&g->w); g->X=zbuf(xb,&g->x); g->S=zbuf(sb,&g->s); g->Y=zbuf((size_t)N*M*4,&g->xs); unmap(g->Y,g->xs); g->XS=zbuf(xsb,&g->xs);
  g->wbytes = wb + (g->fmt>=2? sb:0);
  if(g->fmt==0){ __fp16*w=g->w,*x=g->x; for(size_t i=0;i<wb/2;i++) w[i]=(__fp16)(((int)(rnd()%2001)-1000)*1e-3f); for(size_t i=0;i<xb/2;i++) x[i]=(__fp16)(((int)(rnd()%2001)-1000)*1e-3f); }
  else { uint8_t*w=g->w,*x=g->x; for(size_t i=0;i<wb;i++) w[i]=rnd(); for(size_t i=0;i<xb;i++) x[i]=rnd(); }
  if(g->fmt==1){ float*s=g->s; int8_t*w=g->w; for(int r=0;r<M;r++){ int sum=0; for(int c=0;c<K/16;c++) for(int j=0;j<16;j++) sum+=w[((size_t)c*M+r)*16+j]; s[2*r]=0.01f; s[2*r+1]=(float)sum; }
                 float*xs=g->xs; for(int n=0;n<N;n++) xs[n]=0.02f; }
  if(g->fmt>=2){ __fp16*s=g->s; for(size_t i=0;i<sb/2;i+=2){ s[i]=0.01f; s[i+1]=-0.02f; }
                 float*xd=g->xs; for(int i=0;i<N*(K/64);i++){ xd[2*i]=0.05f; xd[2*i+1]=1.5f; }
                 if(!g->dot){ __fp16*x=g->x; for(size_t i=0;i<xb/2;i++) x[i]=(__fp16)(((int)(rnd()%2001)-1000)*1e-3f); } }
  // keep host pointers for the reference check; unmap so the GPU owns them (no copy happens: same pages)
  unmap(g->W,g->w); unmap(g->X,g->x); unmap(g->S,g->s); unmap(g->XS,g->xs);
  int a=0; CK(p_clSetKernelArg(g->k,a++,sizeof(cl_mem),&g->W)); CK(p_clSetKernelArg(g->k,a++,sizeof(cl_mem),&g->X));
  if(g->fmt==0){ CK(p_clSetKernelArg(g->k,a++,sizeof(cl_mem),&g->Y)); }
  else { CK(p_clSetKernelArg(g->k,a++,sizeof(cl_mem),&g->S)); CK(p_clSetKernelArg(g->k,a++,sizeof(cl_mem),&g->Y)); CK(p_clSetKernelArg(g->k,a++,sizeof(cl_mem),&g->XS)); }
}
static void gfree(G*g){ p_clReleaseMemObject(g->W);p_clReleaseMemObject(g->X);p_clReleaseMemObject(g->S);p_clReleaseMemObject(g->Y);p_clReleaseMemObject(g->XS);p_clReleaseKernel(g->k);p_clReleaseProgram(g->p); }

static void enq(G*g, cl_event*ev){ size_t gs=(size_t)g->M/RR*(g->N/gper(g->N)), ls=WG; CK(p_clEnqueueNDRangeKernel(q,g->k,1,0,&gs,&ls,0,0,ev)); }

// CPU reference for a sampled set of rows; returns max relative error
static double gcheck(G*g){
  int M=g->M,K=g->K,N=g->N; cl_int e; double maxerr=0;
  void*w=p_clEnqueueMapBuffer(q,g->W,1,CL_MAP_READ,0,g->wbytes-(g->fmt>=2?(size_t)M*(K/64)*4:0),0,0,0,&e);CK(e);
  void*x=p_clEnqueueMapBuffer(q,g->X,1,CL_MAP_READ,0,(size_t)N*K*2,0,0,0,&e);CK(e);
  void*s=p_clEnqueueMapBuffer(q,g->S,1,CL_MAP_READ,0,g->fmt==1?(size_t)M*8:(size_t)M*(K/64)*4,0,0,0,&e);CK(e);
  void*xs=p_clEnqueueMapBuffer(q,g->XS,1,CL_MAP_READ,0,(size_t)N*(K/64+1)*8,0,0,0,&e);CK(e);
  float*y=p_clEnqueueMapBuffer(q,g->Y,1,CL_MAP_READ,0,(size_t)N*M*4,0,0,0,&e);CK(e);
  for(int si=0;si<64;si++){ int r=(int)((long)si*(M-1)/63);
    for(int n=0;n<N;n++){ double ref=0, mag=0;
      if(g->fmt==0){ __fp16*W=w,*X=x; for(int c=0;c<K/8;c++) for(int j=0;j<8;j++){ double p=(double)W[((size_t)c*M+r)*8+j]*(double)X[(size_t)n*K+c*8+j]; ref+=p; mag+=fabs(p);} }
      else if(g->fmt==1){ int8_t*W=w; int8_t*X=x; float*S=s,*XS=xs; long t=0; for(int c=0;c<K/16;c++) for(int j=0;j<16;j++) t+=(long)W[((size_t)c*M+r)*16+j]*(int8_t)(X[(size_t)n*K+c*16+j]^0x80);
        ref=S[2*r]*XS[n]*(double)t; mag=fabs(S[2*r]*XS[n])*K*128*64; }
      else { uint8_t*W=w; __fp16*DM=s; float*XD=xs; int wpb=g->fmt==2?32:16;
        for(int b=0;b<K/64;b++){ uint8_t*v=W+((size_t)b*M+r)*wpb; double d=DM[((size_t)b*M+r)*2], m=DM[((size_t)b*M+r)*2+1]; double t=0;
          if(g->dot){ int8_t*X=(int8_t*)x+((size_t)n*(K/64)+b)*64;
            if(g->fmt==2) for(int i=0;i<16;i++) t+=(v[i]&15)*X[i]+(v[i]>>4)*X[16+i]+(v[16+i]&15)*X[32+i]+(v[16+i]>>4)*X[48+i];
            else for(int i=0;i<16;i++) for(int s2=0;s2<4;s2++) t+=((v[i]>>(2*s2))&3)*X[16*s2+i];
            ref+=d*XD[2*(n*(K/64)+b)]*t+m*XD[2*(n*(K/64)+b)+1]; mag+=fabs(d*XD[2*(n*(K/64)+b)])*64*15*128;
          } else { __fp16*X=(__fp16*)x+((size_t)n*(K/64)+b)*64; uint16_t*u=(uint16_t*)v;
            for(int j=0;j<8;j++) for(int l=0;l<8;l++){ int qv = g->fmt==2? ((u[(j/4)*8+l]>>(4*(j%4)))&15) : ((u[l]>>(2*j))&3); t+=qv*(double)X[j*8+l]; mag+=fabs(qv*(double)X[j*8+l]); }
            ref+=d*t+m*XD[2*(n*(K/64)+b)+1]; } }
        mag=fabs(mag*0.01)+1e-3; }
      double err=fabs(y[(size_t)n*M+r]-ref)/(mag+1e-9); if(err>maxerr) maxerr=err; } }
  p_clEnqueueUnmapMemObject(q,g->W,w,0,0,0);p_clEnqueueUnmapMemObject(q,g->X,x,0,0,0);p_clEnqueueUnmapMemObject(q,g->S,s,0,0,0);
  p_clEnqueueUnmapMemObject(q,g->XS,xs,0,0,0);p_clEnqueueUnmapMemObject(q,g->Y,y,0,0,0);p_clFinish(q); return maxerr; }

static void run_gemm(int fmt,int dot,const char*Ns,double MB,int K,double secs){
  const char* fn[]={"f16","i8","q4","q2"};
  for(const char*p=Ns;*p;){ int N=atoi(p); while(*p&&*p!=',')p++; if(*p)p++;
    G g={0}; g.fmt=fmt; g.dot=dot; g.N=N; g.K=K; g.M=((int)(MB*1e6*8/bpw(fmt)/K)+255)&~255; gsetup(&g);
    for(int i=0;i<3;i++) enq(&g,0); CK(p_clFinish(q));
    double err=gcheck(&g);
    // timed: batches of 8 kernels, events on each; stop after secs
    enum{B=8}; double gpu=0; long cnt=0; double t0=now(); cl_event ev[B];
    int tser=getenv("TSER")!=0; double tw=now(), gw=0; long cw=0;
    while(now()-t0<secs){ for(int i=0;i<B;i++) enq(&g,&ev[i]); CK(p_clFinish(q)); double gb=0; for(int i=0;i<B;i++){ gb+=evt_us(ev[i]); p_clReleaseEvent(ev[i]); } gpu+=gb; cnt+=B;
      if(tser){ gw+=gb; cw+=B; double tn=now(); if(tn-tw>0.1){ printf("T %.3f %.2f GB/s %.0f us/pass\n",tn,g.wbytes*cw/gw*1e-3,gw/cw); tw=tn; gw=0; cw=0; } } }
    double wall=(now()-t0)/cnt*1e6, us=gpu/cnt; double ops=2.0*g.M*(double)K*N;
    printf("R=%d G=%2d WG=%zu %-3s dot=%d N=%2d M=%6d K=%d  %6.0f us/pass (wall %6.0f)  weights %5.2f GB/s  %6.1f G%s/s  per-token %6.1f us  relerr %.1e\n",
      RR,gper(N),WG,fn[fmt],dot,N,g.M,K,us,wall,g.wbytes/us*1e-3,ops/us*1e-3,fmt==0||!dot?"FLOP":"OP",us/N,err);
    fflush(stdout); gfree(&g); }
}

static void run_launch(void){
  cl_program p=build("-DFMT=9 -DN=1 -DK=64 -DM=64 -DDOT=0"); cl_int e; cl_kernel k=p_clCreateKernel(p,"empty",&e); CK(e);
  void*h; cl_mem y=zbuf(4096,&h); unmap(y,h); CK(p_clSetKernelArg(k,0,sizeof y,&y)); size_t gs=64,ls=64;
  for(int i=0;i<50;i++) CK(p_clEnqueueNDRangeKernel(q,k,1,0,&gs,&ls,0,0,0)); CK(p_clFinish(q));
  // 1) single round trip: enqueue + finish
  double t0=now(); for(int i=0;i<500;i++){ CK(p_clEnqueueNDRangeKernel(q,k,1,0,&gs,&ls,0,0,0)); CK(p_clFinish(q)); } double rt=(now()-t0)/500*1e6;
  // 2) pipelined: 2000 enqueues, one finish
  t0=now(); for(int i=0;i<2000;i++) CK(p_clEnqueueNDRangeKernel(q,k,1,0,&gs,&ls,0,0,0)); double enq_only=(now()-t0)/2000*1e6; CK(p_clFinish(q)); double pipe=(now()-t0)/2000*1e6;
  // 3) pipelined with flush every 16
  t0=now(); for(int i=0;i<2000;i++){ CK(p_clEnqueueNDRangeKernel(q,k,1,0,&gs,&ls,0,0,0)); if(i%16==15) p_clFlush(q);} CK(p_clFinish(q)); double pipef=(now()-t0)/2000*1e6;
  // 4) GPU-side time of an empty kernel and gap between consecutive kernels (profiling)
  cl_event ev[200]; for(int i=0;i<200;i++) CK(p_clEnqueueNDRangeKernel(q,k,1,0,&gs,&ls,0,0,&ev[i])); CK(p_clFinish(q));
  double dur=0,gap=0; for(int i=0;i<200;i++){ cl_ulong s,en,pe; p_clGetEventProfilingInfo(ev[i],CL_PROFILING_COMMAND_START,8,&s,0); p_clGetEventProfilingInfo(ev[i],CL_PROFILING_COMMAND_END,8,&en,0);
    dur+=(en-s)*1e-3; if(i){ p_clGetEventProfilingInfo(ev[i-1],CL_PROFILING_COMMAND_END,8,&pe,0); gap+=(s-pe)*1e-3; } }
  printf("launch: enqueue+finish round trip %.1f us | pipelined: enqueue cost %.1f us, total %.1f us/kernel | flush/16 %.1f us/kernel | empty kernel GPU time %.1f us, start-to-prev-end gap %.1f us\n",
    rt,enq_only,pipe,pipef,dur/200,gap/199);
}

static void run_seq(int fmt,int dot,int N,int M,int K,int nk){
  G g={0}; g.fmt=fmt; g.dot=dot; g.N=N; g.K=K; g.M=M; gsetup(&g);
  for(int i=0;i<10;i++) enq(&g,0); CK(p_clFinish(q));
  cl_event*ev=malloc(sizeof(cl_event)*nk); double best=1e9,gs=0; 
  for(int rep=0;rep<10;rep++){ double t0=now(); for(int i=0;i<nk;i++) enq(&g,&ev[i]); CK(p_clFinish(q)); double w=(now()-t0)*1e6;
    double s=0; for(int i=0;i<nk;i++){ s+=evt_us(ev[i]); p_clReleaseEvent(ev[i]); } if(w<best){best=w;gs=s;} }
  printf("seq fmt=%d dot=%d N=%d M=%d K=%d x%d kernels: wall %.0f us/pass, sum GPU %.0f us, overhead %.1f us/kernel, weights %.2f GB/s wall\n",
    fmt,dot,N,M,K,nk,best,gs,(best-gs)/nk,(double)g.wbytes*nk/best*1e-3);
  gfree(&g);
}

static void run_cpuread(double MB){
  size_t n=(size_t)(MB*1e6)&~4095ul; void*h; cl_mem m=zbuf(n,&h); memset(h,1,n); uint8_t*a=aligned_alloc(4096,n); memset(a,1,n);
  for(int which=0;which<2;which++){ uint8_t*p=which?a:(uint8_t*)h; double best=0;
    for(int rep=0;rep<5;rep++){ double t0=now(); uint64x2_t s=vdupq_n_u64(0); for(size_t i=0;i<n;i+=64){ uint8x16x4_t v=vld1q_u8_x4(p+i); s=vaddq_u64(s,vreinterpretq_u64_u8(veorq_u8(veorq_u8(v.val[0],v.val[1]),veorq_u8(v.val[2],v.val[3])))); }
      double gb=n/(now()-t0)*1e-9; if(gb>best)best=gb; if(vgetq_lane_u64(s,0)==42) printf("."); }
    printf("cpu 1-thread read %s: %.2f GB/s\n", which?"malloc":"mapped CL ALLOC_HOST_PTR", best); }
}

static void run_stream(double MB){
  cl_program p=build("-DFMT=9 -DN=1 -DK=64 -DM=64 -DDOT=0"); cl_int e; cl_kernel k=p_clCreateKernel(p,"stream",&e); CK(e);
  size_t bytes=(size_t)(MB*1e6)&~((size_t)(1<<20)-1); void*h; cl_mem w=zbuf(bytes,&h); memset(h,3,bytes); unmap(w,h);
  cl_mem y=zbuf(1<<22,&h); unmap(y,h);
  size_t Ts[]={4096,8192,16384,32768,65536};
  for(int i=0;i<5;i++){ size_t T=Ts[i]; int C=(int)(bytes/16/T); CK(p_clSetKernelArg(k,0,sizeof w,&w)); CK(p_clSetKernelArg(k,1,sizeof y,&y)); CK(p_clSetKernelArg(k,2,4,&C));
    size_t ls=WG; double best=1e9; for(int r=0;r<8;r++){ cl_event ev; CK(p_clEnqueueNDRangeKernel(q,k,1,0,&T,&ls,0,0,&ev)); CK(p_clFinish(q)); double us=evt_us(ev); if(us<best)best=us; p_clReleaseEvent(ev);}
    printf("stream %zu threads x %d uint4: %.2f GB/s (%.0f us for %.0f MB)\n",T,C,(double)T*C*16/best*1e-3,best,(double)T*C*16/1e6); }
}

int main(int c,char**v){
  init(); if(getenv("WG")) WG=atoi(getenv("WG")); if(getenv("R")) RR=atoi(getenv("R")); if(getenv("G")) GG=atoi(getenv("G"));
  if(c>1&&!strcmp(v[1],"gemm")) run_gemm(fmtid(v[2]),atoi(v[3]),v[4],c>5?atof(v[5]):64,c>6?atoi(v[6]):2048,c>7?atof(v[7]):1.5);
  else if(c>1&&!strcmp(v[1],"launch")) run_launch();
  else if(c>1&&!strcmp(v[1],"seq")) run_seq(fmtid(v[2]),atoi(v[3]),atoi(v[4]),atoi(v[5]),atoi(v[6]),atoi(v[7]));
  else if(c>1&&!strcmp(v[1],"stream")) run_stream(c>2?atof(v[2]):64);
  else if(c>1&&!strcmp(v[1],"cpuread")) run_cpuread(c>2?atof(v[2]):256);
  else fprintf(stderr,"see header\n");
}
