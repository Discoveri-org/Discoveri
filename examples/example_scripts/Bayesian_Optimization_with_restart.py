# Restart from an iteration of a previous optimization run, changing some of its parameters.
# This example uses Bayesian Optimization, but the restart is available for all the methods
#
# Before this script, launch Bayesian_Optimization.py from the same folder: this run restarts from its results,
# in the folder run_Bayesian_Optimization, without modifying them.
# The new results are written in the folder run_Bayesian_Optimization_with_restart. To plot them,
# launch from that folder the script postprocessing_scripts/readAndPlotOptimizationHistory.py

import numpy as np
from discoveri import createOptimizationRun


###########################################################################
########################### Function to optimize ##########################
###########################################################################

# it must be the same function of the previous run
def function_to_optimize(X): # many local maxima, the global maximum is equal to 2 in (5.2,5.2)
    return np.sinc(X[0]-5.2)+np.sinc(X[1]-5.2)


###########################################################################
###################### Parameters of the optimization #####################
###########################################################################

optimization_run = createOptimizationRun(
    # restart: iterations 1-30 are read from the previous run.
    # Without restart_iteration, the run restarts from the last completed iteration
    restart_from                     = "run_Bayesian_Optimization",
    restart_iteration                = 30,

    # parameters equal to those of the previous run
    test_function                    = function_to_optimize,
    input_parameters_names           = ["x","y"],
    search_interval                  = [[0.,10.],[0.,10.]],
    optimization_method              = "Bayesian Optimization",
    number_of_initial_random_samples = 5,
    number_of_samples_per_iteration  = 1,
    length_scale                     = 0.1,
    random_seed                      = 1,

    # parameters that change
    starting_directory               = "run_Bayesian_Optimization_with_restart",
    # total number, including the iterations of the previous run: iterations 31-60 are new
    number_of_iterations             = 60,
    # a larger xi explores more the regions with few samples
    xi                               = 0.1
)


###########################################################################
########################### Run the optimization ##########################
###########################################################################

optimization_run.execute()
