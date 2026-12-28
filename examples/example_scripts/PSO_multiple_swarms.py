# Multiple swarms: the particles are divided in swarms that search the maximum independently.
# This is available for the methods "Particle Swarm Optimization" and "FST-PSO"
#
# The results are written in the folder run_PSO_multiple_swarms. To plot them,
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
    starting_directory              = "run_PSO_multiple_swarms",
    test_function                   = function_to_optimize,
    input_parameters_names          = ["x","y"],
    search_interval                 = [[0.,10.],[0.,10.]],
    # total number of particles
    number_of_samples_per_iteration = 20,
    number_of_iterations            = 20,
    random_seed                     = 1,
    optimization_method             = "Particle Swarm Optimization",

    # hyperparameters of the particles, smaller than the default values to have a faster convergence.
    # They must be removed if FST-PSO is used
    w                                     = 0.7,
    c1                                    = 1.5,
    c2                                    = 1.5,

    # division of the particles in swarms
    use_multiple_swarms                   = True,
    # number of particles of each swarm: here there are 20/5 = 4 swarms
    subswarm_size                         = 5,
    # all_the_search_space: at the start, each swarm is distributed in the whole search space.
    # search_space_subdomains: each swarm starts in a different part of it
    subswarms_distribution                = "all_the_search_space",
    # periodically reassign the particles at random to the swarms
    subswarm_regrouping                   = True,
    iterations_beween_subswarm_regrouping = 5
)


###########################################################################
########################### Run the optimization ##########################
###########################################################################

optimization_run.execute()
