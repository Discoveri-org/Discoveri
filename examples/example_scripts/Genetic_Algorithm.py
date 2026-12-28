# Genetic Algorithm: the best positions found (population) are combined to obtain the new ones (children).
# The hyperparameters have their default values
#
# The results are written in the folder run_Genetic_Algorithm. To plot them,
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
    starting_directory              = "run_Genetic_Algorithm",
    test_function                   = function_to_optimize,
    input_parameters_names          = ["x","y"],
    search_interval                 = [[0.,10.],[0.,10.]],
    number_of_samples_per_iteration = 10,
    number_of_iterations            = 20,
    # without a seed, each run explores different positions
    random_seed                     = 1,

    # method and its hyperparameters
    optimization_method         = "Genetic Algorithm",
    # larger values generate children farther from their parents
    crossover_extension         = 0.5,
    # for each coordinate of a child, here 1/number_of_dimensions
    probability_of_mutation     = 0.5,
    # larger values give smaller mutations
    mutation_distribution_index = 20.
)


###########################################################################
########################### Run the optimization ##########################
###########################################################################

optimization_run.execute()
