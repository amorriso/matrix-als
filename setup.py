from Cython.Build import cythonize
from setuptools import setup

setup(ext_modules=cythonize("matrix_als/_solver.pyx", language_level=3))
