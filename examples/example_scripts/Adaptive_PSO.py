# Adaptive Particle Swarm Optimization: the inertia weight, the acceleration coefficients and the
# maximum speed change during the run, depending on the distribution of the particles.
# The hyperparameters have their default values
#
# The results are written in the folder run_Adaptive_PSO. To plot them,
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
    starting_directory              = "run_Adaptive_PSO",
    test_function                   = function_to_optimize,
    input_parameters_names          = ["x","y"],
    search_interval                 = [[0.,10.],[0.,10.]],
    number_of_samples_per_iteration = 10,
    number_of_iterations            = 20,
    # without a seed, each run explores different positions
    random_seed                     = 1,

    # method and its hyperparameters
    optimization_method               = "Adaptive Particle Swarm Optimization",
    # initial inertia weight
    w                                 = 0.9,
    # initial acceleration coefficients. c1+c2 must not be larger than 4
    c1                                = 2.,
    c2                                = 2.,
    # limits of the ratio between the maximum speed and the size of the search interval
    mu_min                            = 0.4,
    mu_max                            = 0.7,
    # perturb the best position when the swarm converges, to exit from a local maximum
    perturbation_global_best_particle = True,
    # relocating: a coordinate outside the search interval is drawn again at random inside it.
    # damping: it is moved to the boundary, and the velocity is inverted and reduced
    boundary_conditions               = "relocating"
)


###########################################################################
########################### Run the optimization ##########################
###########################################################################

optimization_run.execute()
