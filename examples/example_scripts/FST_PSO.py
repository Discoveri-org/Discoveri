# FST-PSO (Fuzzy Self-Tuning Particle Swarm Optimization): the inertia weight, the acceleration
# coefficients and the limits of the speed are adapted automatically for each particle
#
# The results are written in the folder run_FST_PSO. To plot them,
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
    starting_directory              = "run_FST_PSO",
    test_function                   = function_to_optimize,
    input_parameters_names          = ["x","y"],
    search_interval                 = [[0.,10.],[0.,10.]],
    number_of_samples_per_iteration = 10,
    number_of_iterations            = 20,
    # without a seed, each run explores different positions
    random_seed                     = 1,

    # method and its hyperparameters
    optimization_method = "FST-PSO",
    # relocating: a coordinate outside the search interval is drawn again at random inside it.
    # damping: it is moved to the boundary, and the velocity is inverted and reduced
    boundary_conditions = "relocating"
)


###########################################################################
########################### Run the optimization ##########################
###########################################################################

optimization_run.execute()
