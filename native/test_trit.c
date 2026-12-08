#include "trit.h"
#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
int main(void) {
    float x[5]={1,3,9,27,81},s=1,y=0;
    uint8_t p;
    unsigned b;
    for(b=0;b<256;b++) {
        p=(uint8_t)b;
        int rc=vn_trit_matmul(x,5,&p,1,&s,1,&y,1,1,1,5);
        if(b<=242) { assert(rc==0); assert(y==(float)((int)b-121)); }
        else assert(rc==2);
    }
    p=121;
    assert(vn_trit_matmul(x,5,&p,1,&s,1,&y,1,1,1,SIZE_MAX)==1);
    assert(vn_trit_matmul(x,5,&p,1,&s,1,&y,1,1,0,5)==1);
    /* Exercise LUT path, unaligned rows and batch tile remainder under sanitizers. */
    {
        enum { M=37,K=33,B=9,N=M*K,PACK=(N+4)/5 };
        uint8_t packed[PACK]; float a[B*K],scale[M],out[B*M];
        for(unsigned i=0;i<PACK;i++) packed[i]=121;
        for(unsigned i=0;i<N;i++) {
            int q=(int)(i%3)-1;
            unsigned power=1; for(unsigned d=0;d<i%5;d++) power*=3;
            packed[i/5]=(uint8_t)((int)packed[i/5]+q*(int)power);
        }
        for(unsigned i=0;i<B*K;i++) a[i]=(float)((int)(i%11)-5);
        for(unsigned i=0;i<M;i++) scale[i]=0.5f;
        assert(vn_trit_matmul(a,B*K,packed,PACK,scale,M,out,B*M,B,M,K)==0);
        for(unsigned b=0;b<B;b++) for(unsigned r=0;r<M;r++) {
            float expected=0;
            for(unsigned j=0;j<K;j++) expected+=(float)((int)((r*K+j)%3)-1)*a[b*K+j];
            assert(out[b*M+r]==expected*0.5f);
        }
    }
    puts("C ABI exhaustive byte and LUT tile test PASS");
    return 0;
}
