#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <stdint.h>
#include <string.h>
#include "trit.h"

static int buffer(PyObject *obj, Py_buffer *v, int floating, int writable) {
    if(PyObject_GetBuffer(obj,v,PyBUF_C_CONTIGUOUS|PyBUF_FORMAT|(writable?PyBUF_WRITABLE:0))<0) return 0;
    if(!v->format || strcmp(v->format,floating?"f":"B") || v->itemsize!=(floating?sizeof(float):1)
       || v->len<0 || v->len%v->itemsize || (floating && (uintptr_t)v->buf%sizeof(float))) {
        PyBuffer_Release(v);
        v->obj=NULL;
        PyErr_SetString(PyExc_ValueError,"Expected aligned C-contiguous native float32 or uint8 buffer");
        return 0;
    }
    return 1;
}
static int overlaps(const Py_buffer *a,const Py_buffer *b) {
    uintptr_t x=(uintptr_t)a->buf,y=(uintptr_t)b->buf;
    return x<=y ? y-x<(uintptr_t)a->len : x-y<(uintptr_t)b->len;
}
static PyObject *matmul(PyObject *self, PyObject *args) {
    PyObject *objects[4];
    Py_buffer v[4]={{0}};
    Py_ssize_t batch,m,k;
    int i,rc=0;
    (void)self;
    if(!PyArg_ParseTuple(args,"OOOOnnn",&objects[0],&objects[1],&objects[2],&objects[3],&batch,&m,&k)) return NULL;
    if(batch<=0 || m<=0 || k<=0) { PyErr_SetString(PyExc_ValueError,"Invalid dimensions"); return NULL; }
    for(i=0;i<4;i++) if(!buffer(objects[i],&v[i],i!=1,i==3)) goto cleanup;
    for(i=0;i<3;i++) if(overlaps(&v[i],&v[3])) {
        PyErr_SetString(PyExc_ValueError,"Output overlaps input"); goto cleanup;
    }
    Py_BEGIN_ALLOW_THREADS
    rc=vn_trit_matmul(v[0].buf,(size_t)v[0].len/sizeof(float),
                     v[1].buf,(size_t)v[1].len,v[2].buf,(size_t)v[2].len/sizeof(float),
                     v[3].buf,(size_t)v[3].len/sizeof(float),(size_t)batch,(size_t)m,(size_t)k);
    Py_END_ALLOW_THREADS
    if(rc) PyErr_Format(PyExc_ValueError,"Native trit matmul rejected input (status %d)",rc);
cleanup:
    for(i=0;i<4;i++) if(v[i].obj) PyBuffer_Release(&v[i]);
    if(PyErr_Occurred()) return NULL;
    Py_RETURN_NONE;
}
static PyMethodDef methods[]={{"matmul",matmul,METH_VARARGS,"Packed trit CPU matmul into caller-owned float32 output."},{NULL,NULL,0,NULL}};
static struct PyModuleDef module={PyModuleDef_HEAD_INIT,"_trit_native",NULL,-1,methods};
PyMODINIT_FUNC PyInit__trit_native(void) {
    PyObject *m=PyModule_Create(&module);
    if(m && PyModule_AddIntConstant(m,"ABI_VERSION",VN_TRIT_ABI)<0) { Py_DECREF(m); return NULL; }
    return m;
}
