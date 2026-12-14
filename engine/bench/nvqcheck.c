// phone check: nvq2_rows on a real converted expert vs numpy reference (quant/nvq_ref.py)
#include "../../quant/nvq_kernel.c"
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
int main(int c,char**v){ FILE*f=fopen(v[1],"rb"); unsigned M,K; fread(&M,4,1,f); fread(&K,4,1,f);
  size_t bpe=512+(size_t)M*(2+K/64+K/4); uint8_t*b=malloc(bpe); fread(b,1,bpe,f);
  int8_t*xq=malloc(K); fread(xq,1,K,f); float*xd=malloc(K/256*4); fread(xd,4,K/256,f); float*yr=malloc(M*4); fread(yr,4,M,f);
  float*y=malloc(M*4); nvq2_rows(b,K,xq,xd,y,0,1.f,0,M);
  double e=0,n=0; for(unsigned r=0;r<M;r++){ e+=(y[r]-yr[r])*(y[r]-yr[r]); n+=yr[r]*yr[r]; }
  printf("M=%u K=%u rel L2 err %.2e  y0 %f vs %f\n",M,K,sqrt(e/n),y[0],yr[0]); return 0; }
