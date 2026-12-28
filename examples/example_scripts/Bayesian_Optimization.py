# Bayesian Optimization: the next position is chosen with a model of the function (surrogate model),
# built with all the previous results. Only length_scale and number_of_initial_random_samples
# are different from their default values
#
# The results are written in the folder run_Bayesian_Optimization. To plot them,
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
    starting_directory              = "run_Bayesian_Optimization",
    test_function                   = function_to_optimize,
    input_parameters_names          = ["x","y"],
    search_interval                 = [[0.,10.],[0.,10.]],
    number_of_samples_per_iteration = 1,
    number_of_iterations            = 40,
    # without a seed, each run explores different positions
    random_seed                     = 1,

    # method and its hyperparameters
    optimization_method              = "Bayesian Optimization",
    # number of samples of the first iteration, used to build the first model
    number_of_initial_random_samples = 5,
    use_Halton_sequence              = True,
    # initial scale of variation of the function, normalized by the size of the search interval.
    # It is optimized between the two bounds each time that the model is updated. The default value is 1.
    length_scale                     = 0.1,
    length_scale_bounds              = (1e-5,1e5),
    # parameter of the Matern kernel, related to its differentiability
    nu                               = 1.5,
    # larger values privilege the exploration of the search space
    xi                               = 0.,
    # number of random positions where the model is evaluated to choose the next sample,
    # here 2000*number_of_dimensions
    number_of_tests                  = 4000
)


###########################################################################
########################### Run the optimization ##########################
###########################################################################

optimization_run.execute()
