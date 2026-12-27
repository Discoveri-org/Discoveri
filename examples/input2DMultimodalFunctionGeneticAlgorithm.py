# This example shows the use of a Genetic Algorithm with a function which has multiple peaks.
# At each iteration, the new samples (children) are generated from the best positions found
# since the start of the run (population), through a crossover and a mutation

import numpy as np
import os,sys

path_discoveri = "/Users/francescomassimo/Codes/Optimization_on_cluster/Discoveri"
sys.path.insert(0, path_discoveri)

# import Discoveri class
from discoveriMain import createOptimizationRun


###########################################################################
############# Parameters for a generic optimization method ################
###########################################################################

#### Parameter space to explore
number_of_dimensions               = 2
search_interval                    = [[-5.12,5.12],[-5.12,5.12]]
input_parameters_names             = ["dim0","dim1"]

number_of_samples_per_iteration    = 10

#### Optimization parameters
number_of_iterations               = 50

#### Diagnostic and output dump periodicity
iterations_between_outputs         = 1

#### Flag used to set if a numpy function or simulation results are optimized:
#### if True it optimizes (i.e. maximizes) a numpy function defined in test_function
use_test_function                  = True

test_function                      = None
simulation_postprocessing_function = None

def my_test_function(X): # minus the Rastrigin function, maximum at 0
    A = 10.0
    delta = [x ** 2 - A * np.cos(2 * np.pi * x) for x in X]
    y = A*np.size(X) + np.sum(delta)
    return -y

test_function                      = my_test_function


starting_directory = ""


###########################################################################
##################  Set the optimization method ###########################
###########################################################################

optimization_method                = "Genetic Algorithm"

# Hyperparameters of the Genetic Algorithm, here equal to their default values.
# Check how the optimization results change with other values:
# - larger values of crossover_extension generate children farther from their parents
crossover_extension                = 0.5
# - on average, one coordinate of each child is mutated
probability_of_mutation            = 1./number_of_dimensions
# - larger values of mutation_distribution_index give smaller displacements
mutation_distribution_index        = 20.

###########################################################################
######################## Run the optimization #############################
###########################################################################

if __name__ == '__main__':

    starting_directory = os.getcwd()
    # initialize an optimization run
    optimization_run   = createOptimizationRun(starting_directory              = starting_directory,               \
                                               optimization_method             = optimization_method,              \
                                               number_of_samples_per_iteration = number_of_samples_per_iteration,  \
                                               number_of_dimensions            = number_of_dimensions,             \
                                               search_interval                 = search_interval,                  \
                                               number_of_iterations            = number_of_iterations,             \
                                               use_test_function               = use_test_function,                \
                                               test_function                   = test_function,                    \
                                               iterations_between_outputs      = iterations_between_outputs,       \
                                               input_parameters_names          = input_parameters_names,           \
                                               crossover_extension             = crossover_extension,              \
                                               probability_of_mutation         = probability_of_mutation,          \
                                               mutation_distribution_index     = mutation_distribution_index       \
                                               )
    # execute optimization run
    optimization_run.execute()
