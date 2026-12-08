#include "trit.h"
#include <math.h>
#include <stdint.h>
#include <stdlib.h>

int vn_trit_validate(const uint8_t *p, size_t bytes, const float *scale,
                     size_t scales, size_t m, size_t k) {
    size_t i,n,need;
    unsigned tail;
    if (!p || !scale || !m || !k || m>SIZE_MAX/k || scales!=m) return 1;
    n=m*k; need=n/5+(n%5!=0);
    if (bytes!=need) return 1;
    for(i=0;i<bytes;i++) if(p[i]>242) return 2;
    if(n%5) {
        tail=p[bytes-1];
        for(i=0;i<n%5;i++) tail/=3;
        for(i=n%5;i<5;i++,tail/=3) if(tail%3!=1) return 2;
    }
    for(i=0;i<m;i++) if(!isfinite(scale[i]) || scale[i]<=0.0f) return 3;
    return 0;
}

static int scalar_matmul(const float *x, size_t nx, const uint8_t *p, size_t bytes,
                   const float *scale, size_t scales, float *y, size_t ny,
                   size_t batch, size_t m, size_t k) {
    size_t b,r,j,idx,offset;
    int8_t lut[256][5];
    unsigned v,d;
    int rc;
    if(!x || !y || !batch || !k || !m || batch>SIZE_MAX/k || batch>SIZE_MAX/m
       || nx!=batch*k || ny!=batch*m) return 1;
    rc=vn_trit_validate(p,bytes,scale,scales,m,k);
    if(rc) return rc;
    for(v=0;v<256;v++) {
        unsigned t=v;
        for(d=0;d<5;d++,t/=3) lut[v][d]=(int8_t)((int)(t%3)-1);
    }
    for(b=0;b<batch;b++) {
        const float *a=x+b*k;
        for(r=0;r<m;r++) {
            double sum=0.0;
            idx=r*k; j=0; offset=idx%5;
            /* Boundary trits, then five contiguous trits per byte, then tail. */
            while(j<k && offset) {
                int q=lut[p[idx/5]][offset];
                if(q>0) sum+=a[j]; else if(q<0) sum-=a[j];
                ++j; ++idx; offset=idx%5;
            }
            while(k-j>=5) {
                const int8_t *q=lut[p[idx/5]];
                for(d=0;d<5;d++) {
                    if(q[d]>0) sum+=a[j+d]; else if(q[d]<0) sum-=a[j+d];
                }
                j+=5; idx+=5;
            }
            while(j<k) {
                int q=lut[p[idx/5]][idx%5];
                if(q>0) sum+=a[j]; else if(q<0) sum-=a[j];
                ++j; ++idx;
            }
            y[b*m+r]=(float)(sum*(double)scale[r]);
        }
    }
    return 0;
}


/* Two small tables replace unpredictable add/sub branches per group of five.
 * Scratch: 36 doubles per input position, for at most 8 vectors at a time.
 * No dense weight matrix, original format/ABI unchanged; bounded optional scratch. */
#define VN_TILE 8
#define VN_K_LIMIT 4096
int vn_trit_matmul(const float *x, size_t nx, const uint8_t *p, size_t bytes,
                   const float *scale, size_t scales, float *y, size_t ny,
                   size_t batch, size_t m, size_t k) {
    size_t b,r,j,t,nb,idx,offset,d,i;
    int rc;
    if(!x || !y || !batch || !k || !m || batch>SIZE_MAX/k || batch>SIZE_MAX/m || nx!=batch*k || ny!=batch*m) return 1;
    rc=vn_trit_validate(p,bytes,scale,scales,m,k);
    if(rc) return rc;
    if(k<32 || k>VN_K_LIMIT || m<32)
        return scalar_matmul(x,nx,p,bytes,scale,scales,y,ny,batch,m,k);
    size_t width=batch<VN_TILE?batch:VN_TILE;
    double *table=(double*)malloc(k*36*width*sizeof(double));
    if(!table) return scalar_matmul(x,nx,p,bytes,scale,scales,y,ny,batch,m,k);
    unsigned char low[243],high[243];
    for(i=0;i<243;i++){low[i]=(unsigned char)(i%9);high[i]=(unsigned char)(i/9);}
    for(b=0;b<batch;b+=width) {
        nb=batch-b<width?batch-b:width;
        for(j=0;j+4<k;j++) {
            double *z=table+j*36*width;
            for(t=0;t<nb;t++){
                const float *a=x+(b+t)*k+j;
                double a0=a[0],a1=a[1],a2=a[2],a3=a[3],a4=a[4];
                for(i=0;i<9;i++) z[i*width+t]=((int)(i%3)-1)*a0+((int)(i/3)-1)*a1;
                for(i=0;i<27;i++) z[(9+i)*width+t]=((int)(i%3)-1)*a2+((int)((i/3)%3)-1)*a3+((int)(i/9)-1)*a4;
            }
        }
        for(r=0;r<m;r++) {
            double sum[VN_TILE]={0};
            idx=r*k; j=0; offset=idx%5;
            while(j<k && offset) {
                unsigned q=p[idx/5];
                for(d=0;d<offset;d++)q/=3;
                int v=(int)(q%3)-1;
                for(t=0;t<nb;t++)sum[t]+=(double)v*x[(b+t)*k+j];
                ++j;++idx;offset=idx%5;
            }
            while(k-j>=5) {
                unsigned q=p[idx/5];
                const double *z=table+j*36*width;
                const double *a=z+low[q]*width,*c=z+(9+high[q])*width;
                for(t=0;t<nb;t++)sum[t]+=a[t]+c[t];
                j+=5;idx+=5;
            }
            while(j<k) {
                unsigned q=p[idx/5];
                for(d=0;d<idx%5;d++)q/=3;
                int v=(int)(q%3)-1;
                for(t=0;t<nb;t++)sum[t]+=(double)v*x[(b+t)*k+j];
                ++j;++idx;
            }
            for(t=0;t<nb;t++)y[(b+t)*m+r]=(float)(sum[t]*(double)scale[r]);
        }
    }
    free(table);
    return 0;
}
