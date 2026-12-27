# This example shows how to evaluate a function at a list of positions defined by the user, without optimizing it.
# If the function is the result of simulations, this is a way to launch selected simulations

import numpy as np
import pandas as pd
import os,sys

path_discoveri = "/Users/francescomassimo/Codes/Optimization_on_cluster/Discoveri"
sys.path.insert(0, path_discoveri)

# import Discoveri class
from discoveriMain import createOptimizationRun


###########################################################################
################### Positions where to evaluate the function ##############
###########################################################################

input_parameters_names             = ["dim0","dim1"]

# one row for each sample, with a value for each parameter.
# The positions can also be read from a file, e.g. with numpy.loadtxt
positions                          = np.array([[0.,0.],
                                               [1.,0.],
                                               [0.,1.],
                                               [1.,1.],
                                               [2.,1.]])

# The positions are evaluated in groups of number_of_samples_per_iteration, and the last group can be smaller.
# If this parameter is not provided, all the positions are evaluated together
number_of_samples_per_iteration    = 2


###########################################################################
########################## Function to evaluate ###########################
###########################################################################

def my_test_function(X): # maximum equal to 0 in (1,1)
    return -(X[0]-1.)**2-(X[1]-1.)**2


###########################################################################
################## Evaluate the function, read the results ################
###########################################################################

if __name__ == '__main__':

    starting_directory = os.getcwd()
    optimization_run   = createOptimizationRun(starting_directory              = starting_directory,               \
                                               optimization_method             = "User-Defined Samples",           \
                                               positions                       = positions,                        \
                                               number_of_samples_per_iteration = number_of_samples_per_iteration,  \
                                               test_function                   = my_test_function,                 \
                                               input_parameters_names          = input_parameters_names            \
                                               )
    # evaluate the function at all the positions
    optimization_run.execute()

    # read the results
    history            = pd.read_csv("optimization_history.csv")
    print(history[input_parameters_names+["function_value"]])
