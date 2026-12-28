# Grid Search: the function is evaluated on a regular grid
#
# The results are written in the folder run_Grid_Search. To plot them,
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
    starting_directory              = "run_Grid_Search",
    test_function                   = function_to_optimize,
    input_parameters_names          = ["x","y"],
    search_interval                 = [[0.,10.],[0.,10.]],
    number_of_samples_per_iteration = 7,
    number_of_iterations            = 7,

    # method and its hyperparameters
    optimization_method   = "Grid Search",
    # number of points of the grid for each parameter. Their product must be equal to
    # number_of_samples_per_iteration multiplied by number_of_iterations
    samples_per_dimension = [7,7]
)


###########################################################################
########################### Run the optimization ##########################
###########################################################################

optimization_run.execute()
