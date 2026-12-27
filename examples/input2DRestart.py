# This example shows how to restart from an iteration of a previous optimization run, changing some of its parameters.
# The previous optimization run is not modified, the new one is written in a different folder

import numpy as np
import os,sys

path_discoveri = "/Users/francescomassimo/Codes/Optimization_on_cluster/Discoveri"
sys.path.insert(0, path_discoveri)

# import Discoveri class
from discoveriMain import createOptimizationRun


###########################################################################
########################## Function to optimize ###########################
###########################################################################

input_parameters_names             = ["dim0","dim1"]

def my_test_function(X): # many local maxima, the global maximum is equal to 0 in (3,4)
    return -(X[0]-3.)**2-(X[1]-4.)**2-2.*np.sin(3.*(X[0]-3.))**2-2.*np.sin(3.*(X[1]-4.))**2


if __name__ == '__main__':

    ###########################################################################
    ################## First optimization run, in the folder run_1 ############
    ###########################################################################

    optimization_run_1 = createOptimizationRun(starting_directory              = "run_1",                          \
                                               optimization_method             = "Particle Swarm Optimization",    \
                                               number_of_samples_per_iteration = 10,                               \
                                               number_of_iterations            = 20,                               \
                                               search_interval                 = [[-10.,10.],[-10.,10.]],          \
                                               w                               = 0.8,                              \
                                               random_seed                     = 1,                                \
                                               test_function                   = my_test_function,                 \
                                               input_parameters_names          = input_parameters_names            \
                                               )
    optimization_run_1.execute()

    ###########################################################################
    ######## Second run, starting from the results of iteration 12 ############
    ###########################################################################

    # Continue around the best position found until iteration 12, with a smaller inertia weight.
    # Normally, restart_iteration and the new parameters are chosen after looking at the results of run_1,
    # and this second run is launched with another input file
    history_run_1      = optimization_run_1.optimizer.history_samples_positions_and_function_values[0:12].reshape(-1,3)
    best_position      = history_run_1[np.argmax(history_run_1[:,2]),0:2]

    optimization_run_2 = createOptimizationRun(starting_directory              = "run_2",                          \
                                               restart_from                    = "run_1",                          \
                                               restart_iteration               = 12,                               \
                                               optimization_method             = "Particle Swarm Optimization",    \
                                               number_of_samples_per_iteration = 10,                               \
                                               number_of_iterations            = 20,                               \
                                               search_interval                 = [[best_position[0]-2.,best_position[0]+2.],[best_position[1]-2.,best_position[1]+2.]], \
                                               w                               = 0.4,                              \
                                               random_seed                     = 1,                                \
                                               test_function                   = my_test_function,                 \
                                               input_parameters_names          = input_parameters_names            \
                                               )
    optimization_run_2.execute()

    print("\nBest function value in run_1 = ",optimization_run_1.optimizer.optimum_function_value)
    print("Best function value in run_2 = ",optimization_run_2.optimizer.optimum_function_value)
