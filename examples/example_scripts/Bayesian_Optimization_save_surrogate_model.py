# Save the surrogate model built by a Bayesian Optimization, then use it to predict the values of the function
# without evaluating it
#
# The results are written in the folder run_Bayesian_Optimization_save_surrogate_model

import pickle
import numpy as np
from discoveri import createOptimizationRun


###########################################################################
########################### Function to optimize ##########################
###########################################################################

def function_to_optimize(X): # many local maxima, the global maximum is equal to 2 in (5.2,5.2)
    return np.sinc(X[0]-5.2)+np.sinc(X[1]-5.2)


###########################################################################
########################### Run the optimization ##########################
###########################################################################

search_interval  = [[0.,10.],[0.,10.]]

optimization_run = createOptimizationRun(
    starting_directory               = "run_Bayesian_Optimization_save_surrogate_model",
    test_function                    = function_to_optimize,
    input_parameters_names           = ["x","y"],
    search_interval                  = search_interval,
    optimization_method              = "Bayesian Optimization",
    number_of_initial_random_samples = 5,
    number_of_samples_per_iteration  = 1,
    number_of_iterations             = 40,
    length_scale                     = 0.1,
    random_seed                      = 1
)
optimization_run.execute()


###########################################################################
############################## Save the model #############################
###########################################################################

path_model = "run_Bayesian_Optimization_save_surrogate_model/surrogate_model.pkl"

with open(path_model,"wb") as file:
    pickle.dump(optimization_run.optimizer.model,file)


###########################################################################
######################## Load the model and use it ########################
###########################################################################

# this part can be used in another script
with open(path_model,"rb") as file:
    surrogate_model  = pickle.load(file)

# one row for each position where the function is predicted
positions            = np.array([[5.,5.],
                                 [5.,8.],
                                 [2.,3.]])

# the coordinates used by the model are divided by the size of the search interval
size_search_interval = np.array([interval[1]-interval[0] for interval in search_interval])
predicted_values,standard_deviations = surrogate_model.predict(positions/size_search_interval,return_std=True)

print("")
for position,predicted_value,standard_deviation in zip(positions,predicted_values,standard_deviations):
    print("position =",position,
          " predicted value = %.3f +/- %.3f"%(predicted_value,standard_deviation),
          " function value = %.3f"%function_to_optimize(position))
