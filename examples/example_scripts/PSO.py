# Particle Swarm Optimization: the particles of a swarm move towards the best positions
# found by themselves and by the swarm. The hyperparameters have their default values
#
# The results are written in the folder run_PSO. To plot them,
# launch from that folder the script postprocessing_scripts/readAndPlotOptimizationHistory.py

import numpy as np
from discoveri import createOptimizationRun


###########################################################################
########################### Function to optimize ##########################
###########################################################################

def function_to_optimize(X): # many local maxima, the global maximum is equal to 2 in (5.2,5.2)
    return np.sinc(X[0]-5.2)+np.sinc(X[1]-5.2)


###########################################################################
###################### Parameters of the optimization #####################
###########################################################################

optimization_run = createOptimizationRun(
    # general parameters
    starting_directory              = "run_PSO",
    test_function                   = function_to_optimize,
    input_parameters_names          = ["x","y"],
    search_interval                 = [[0.,10.],[0.,10.]],
    number_of_samples_per_iteration = 10,
    number_of_iterations            = 20,
    # without a seed, each run explores different positions
    random_seed                     = 1,

    # method and its hyperparameters
    optimization_method = "Particle Swarm Optimization",
    # inertia weight, smaller than 1. To change it linearly during the run, use w1 (initial value)
    # and w2 (final value) instead of w
    w                   = 0.8,
    # attraction towards the best position found by the particle
    c1                  = 2.,
    # attraction towards the best position found by the swarm. c1+c2 must not be larger than 4
    c2                  = 2.,
    # maximum speed for each parameter, here 0.4 times the size of its search interval
    max_speed           = [4.,4.],
    # relocating: a coordinate outside the search interval is drawn again at random inside it.
    # damping: it is moved to the boundary, and the velocity is inverted and reduced
    boundary_conditions = "relocating"
)


###########################################################################
########################### Run the optimization ##########################
###########################################################################

optimization_run.execute()
