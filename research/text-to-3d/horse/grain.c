// lays tiling painted-wood grain over a UV atlas by 3D position (triplanar), so it runs across seams
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
typedef float f;
static inline void samp(const f*T,int n,int c,f u,f v,f*o){u=(u-floorf(u))*n;v=(v-floorf(v))*n;int x=(int)u%n,y=(int)v%n,X=(x+1)%n,Y=(y+1)%n;f a=u-floorf(u),b=v-floorf(v);for(int k=0;k<c;k++)o[k]=(T[(y*n+x)*c+k]*(1-a)+T[(y*n+X)*c+k]*a)*(1-b)+(T[(Y*n+x)*c+k]*(1-a)+T[(Y*n+X)*c+k]*a)*b;}
// out: S*S*5 = tangent slope x, slope y, shade, two masks carried from the vertices (X); cov marks covered texels
void grain(int nv,int nf,const f*P,const f*N,const f*st,const int*F,int S,const f*W,int wn,f tile,const f*X,f*out,unsigned char*cov){
 #pragma omp parallel for schedule(dynamic,512)
 for(int t=0;t<nf;t++){const int*q=F+3*t;f x[3],y[3];for(int k=0;k<3;k++){x[k]=st[2*q[k]]*S-.5f;y[k]=(1-st[2*q[k]+1])*S-.5f;}
  f D=(x[1]-x[0])*(y[2]-y[0])-(x[2]-x[0])*(y[1]-y[0]);if(fabsf(D)<1e-9f)continue;
  f s1=st[2*q[1]]-st[2*q[0]],s2=st[2*q[2]]-st[2*q[0]],t1=st[2*q[1]+1]-st[2*q[0]+1],t2=st[2*q[2]+1]-st[2*q[0]+1],dd=s1*t2-s2*t1;if(fabsf(dd)<1e-14f)continue;f Tn[3],Bn[3];
  for(int c=0;c<3;c++){f e1=P[3*q[1]+c]-P[3*q[0]+c],e2=P[3*q[2]+c]-P[3*q[0]+c];Tn[c]=(e1*t2-e2*t1)/dd;Bn[c]=(e2*s1-e1*s2)/dd;}
  f m=fminf(x[0],fminf(x[1],x[2]))-2,M=fmaxf(x[0],fmaxf(x[1],x[2]))+2,l=fminf(y[0],fminf(y[1],y[2]))-2,L=fmaxf(y[0],fmaxf(y[1],y[2]))+2;
  for(int j=(int)fmaxf(0,l);j<=L&&j<S;j++)for(int i=(int)fmaxf(0,m);i<=M&&i<S;i++){
   f b=((i-x[0])*(y[2]-y[0])-(x[2]-x[0])*(j-y[0]))/D,c=((x[1]-x[0])*(j-y[0])-(i-x[0])*(y[1]-y[0]))/D,a=1-b-c;int in=a>=-1e-4f&&b>=-1e-4f&&c>=-1e-4f;size_t o=(size_t)j*S+i;if(!in)continue;
   f p[3],n[3];for(int k=0;k<3;k++){p[k]=a*P[3*q[0]+k]+b*P[3*q[1]+k]+c*P[3*q[2]+k];n[k]=a*N[3*q[0]+k]+b*N[3*q[1]+k]+c*N[3*q[2]+k];}
   f r=sqrtf(n[0]*n[0]+n[1]*n[1]+n[2]*n[2])+1e-9f,w[3],ws=0;for(int k=0;k<3;k++){n[k]/=r;w[k]=powf(fabsf(n[k]),4);ws+=w[k];}
   f g[3]={0,0,0},sh=0;for(int k=0;k<3;k++){if(w[k]<.01f*ws)continue;int U=k==0?1:0,V=k==2?1:2;f s[3];samp(W,wn,3,p[V]/tile+k*.37f,p[U]/tile+k*.61f,s);g[V]+=s[0]*w[k]/ws;g[U]+=s[1]*w[k]/ws;sh+=s[2]*w[k]/ws;}
   f T[3],B[3],d=0,e=0,tl=0,bl=0;for(int k=0;k<3;k++){d+=Tn[k]*n[k];e+=Bn[k]*n[k];}for(int k=0;k<3;k++){T[k]=Tn[k]-d*n[k];B[k]=Bn[k]-e*n[k];tl+=T[k]*T[k];bl+=B[k]*B[k];}tl=sqrtf(tl)+1e-12f;bl=sqrtf(bl)+1e-12f;
   f gt=0,gb=0;for(int k=0;k<3;k++){gt+=g[k]*T[k]/tl;gb+=g[k]*B[k]/bl;}out[5*o]=gt;out[5*o+1]=gb;out[5*o+2]=sh;for(int k=0;k<2;k++)out[5*o+3+k]=a*X[2*q[0]+k]+b*X[2*q[1]+k]+c*X[2*q[2]+k];cov[o]=1;}}
}
