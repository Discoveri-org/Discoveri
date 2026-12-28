# use only one CPU for each simulation
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

# $1 is the path of Python. With the final &, the simulation runs in the background
nohup "$1" namelist_electron_beam.py > simulation.log 2>&1 &
