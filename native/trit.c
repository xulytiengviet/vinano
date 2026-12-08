#include "trit.h"
#include <math.h>
#include <stdint.h>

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

int vn_trit_matmul(const float *x, size_t nx, const uint8_t *p, size_t bytes,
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
