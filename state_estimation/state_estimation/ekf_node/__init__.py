"""filterpy-based EKF driven by a CasADi symbolic vehicle model."""
import os

# One thread for numpy's BLAS / LAPACK, before numpy is first imported. The filter's matrices are at most 7x7, where
# threads only cost: on the car the OpenBLAS pool (one thread per core) busy-waited between the ~300 small inversions
# per second while driving (the NIS check runs only then) and held three cores at 100 % (2026-12-14).
for _name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_name] = '1'
