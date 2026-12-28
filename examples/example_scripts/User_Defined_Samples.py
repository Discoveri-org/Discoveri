# User-Defined Samples: the function is evaluated at a list of positions, without optimizing it.
# If the function is the result of simulations, this is a way to launch selected simulations
#
# The results are written in the folder run_User_Defined_Samples

import numpy as np
import pandas as pd
from discoveri import createOptimizationRun


###########################################################################
########################### Function to evaluate ##########################
###########################################################################

def function_to_optimize(X): # many local maxima, the global maximum is equal to 2 in (5.2,5.2)
    return np.sinc(X[0]-5.2)+np.sinc(X[1]-5.2)


###########################################################################
################ Positions where the function is evaluated ################
###########################################################################

# one row for each sample, with a value for each parameter.
# The positions can also be read from a file, e.g. with numpy.loadtxt
positions = np.array([[2.,3.],
                      [5.,3.],
                      [5.,5.],
                      [6.,5.],
                      [8.,7.]])


###########################################################################
########################## Evaluate the function ##########################
###########################################################################

optimization_run = createOptimizationRun(
    starting_directory              = "run_User_Defined_Samples",
    test_function                   = function_to_optimize,
    input_parameters_names          = ["x","y"],
    optimization_method             = "User-Defined Samples",
    positions                       = positions,
    # the positions are evaluated in groups of this size, and the last group can be smaller.
    # If it is not provided, all the positions are evaluated together
    number_of_samples_per_iteration = 2
)
optimization_run.execute()


###########################################################################
############################# Read the results ############################
###########################################################################

history = pd.read_csv("run_User_Defined_Samples/optimization_history.csv")
print(history[["x","y","function_value"]])
