#include <math.h>
void draw(unsigned char *img,float *z,float *p,int *faces,int N,unsigned char *colors,int W,int H){
 for(int i=0;i<N;i++){
 float *a=p+3*faces[3*i],*b=p+3*faces[3*i+1],*c=p+3*faces[3*i+2];
 float u=b[0]-a[0],v=b[1]-a[1],s=c[0]-a[0],t=c[1]-a[1],det=u*t-v*s;
 if(fabs(det)<1e-6)continue;
 int x0=fmax(0,floor(fmin(a[0],fmin(b[0],c[0])))),x1=fmin(W-1,ceil(fmax(a[0],fmax(b[0],c[0]))));
 int y0=fmax(0,floor(fmin(a[1],fmin(b[1],c[1])))),y1=fmin(H-1,ceil(fmax(a[1],fmax(b[1],c[1]))));
 for(int y=y0;y<=y1;y++)for(int x=x0;x<=x1;x++){
 float l=((x-a[0])*t-(y-a[1])*s)/det,m=((y-a[1])*u-(x-a[0])*v)/det;
 if(l<0||m<0||l+m>1)continue;
 int j=y*W+x; float d=a[2]+l*(b[2]-a[2])+m*(c[2]-a[2]);
 if(d<z[j]){z[j]=d;for(int k=0;k<3;k++)img[3*j+k]=colors[3*i+k];}
 }
 }
}
