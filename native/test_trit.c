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
    puts("C ABI exhaustive byte test PASS");
    return 0;
}
