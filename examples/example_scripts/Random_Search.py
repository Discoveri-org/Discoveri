# Random Search: the function is evaluated at random positions
#
# The results are written in the folder run_Random_Search. To plot them,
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
    starting_directory              = "run_Random_Search",
    test_function                   = function_to_optimize,
    input_parameters_names          = ["x","y"],
    search_interval                 = [[0.,10.],[0.,10.]],
    number_of_samples_per_iteration = 10,
    number_of_iterations            = 20,
    # without a seed, each run explores different positions
    random_seed                     = 1,

    # method and its hyperparameters
    optimization_method = "Random Search",
    # True: Halton sequence, which distributes the positions more uniformly.
    # False: uniform distribution
    use_Halton_sequence = True
)


###########################################################################
########################### Run the optimization ##########################
###########################################################################

optimization_run.execute()
