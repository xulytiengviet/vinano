import os
from setuptools import Extension, setup
setup(ext_modules=[Extension("vinano._trit_native",
    sources=["native/trit.c","native/python.c"], include_dirs=["native"],
    depends=["native/trit.h"], extra_compile_args=["/O2"] if os.name=="nt" else ["-O3","-std=c99"])])
