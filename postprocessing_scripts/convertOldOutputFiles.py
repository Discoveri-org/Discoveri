##### Purpose     : convert the .npy output files of an optimization run performed with an old version of Discoveri
#####               to the files optimization_history.csv and optimizer_history.npz.
#####               This script must be used in the folder of the optimization run. The .npy files are not modified.

import numpy as np
import pandas as pd
import os,re

def findHistoryFile(name_complete_history,start_name_partial_history):
    # return the file with the complete history or, if it does not exist, the most recent partial history
    if os.path.isfile(name_complete_history):
        return name_complete_history
    partial_histories = sorted([file for file in os.listdir() if (file.startswith(start_name_partial_history) and file.endswith(".npy"))])
    if (len(partial_histories)==0):
        return None
    return partial_histories[-1]

if os.path.isfile("optimization_history.csv"):
    raise FileExistsError("optimization_history.csv already exists in this folder.")

########## Positions and function values
filename_history = findHistoryFile("history_particles_positions_and_function_values.npy","history_particles_positions_and_function_values_iteration_")
if (filename_history is None):
    raise FileNotFoundError("no optimization history was found in this folder.")
history          = np.load(filename_history)
number_of_iterations,number_of_samples_per_iteration,number_of_columns = np.shape(history)
number_of_dimensions   = number_of_columns-1

# read the names of the parameters from the first configuration
input_parameters_names = ["dimension_"+str(idim) for idim in range(0,number_of_dimensions)]
if os.path.isfile("list_configurations.csv"):
    with open("list_configurations.csv","r") as file:
        names_in_file  = re.findall("'([^']+)':",file.readline())
    if (len(names_in_file)==number_of_dimensions):
        input_parameters_names = names_in_file

########## Time needed to complete the iterations, not known for each sample
time_s           = np.full(number_of_iterations,np.nan)
filename_time    = findHistoryFile("time_to_complete_iterations.npy","time_to_complete_iterations_up_to_iteration_")
if (filename_time is not None):
    time_to_complete_iterations = np.load(filename_time)[0:number_of_iterations]
    time_s[0:np.size(time_to_complete_iterations)] = time_to_complete_iterations

########## Write optimization_history.csv
number_of_evaluations       = number_of_iterations*number_of_samples_per_iteration
data                        = pd.DataFrame()
data["configuration"]       = np.arange(0,number_of_evaluations)
data["iteration"]           = np.repeat(np.arange(1,number_of_iterations+1),number_of_samples_per_iteration)
data["sample"]              = np.tile(np.arange(0,number_of_samples_per_iteration),number_of_iterations)
for idim in range(0,number_of_dimensions):
    data[input_parameters_names[idim]] = history[:,:,idim].flatten()
data["function_value"]      = history[:,:,number_of_dimensions].flatten()
data["status"]              = "finished"
data["time_s"]              = np.repeat(time_s,number_of_samples_per_iteration)
data.to_csv("optimization_history.csv",index=False)
print("optimization_history.csv written from "+filename_history)

########## Write optimizer_history.npz, if the hyperparameters were adapted during the optimization run
quantities                  = {}
for name,name_old_file in [("evolutionary_factor_f","history_evolutionary_factor_f"),("w","history_w"),("c1","history_c1"),("c2","history_c2"),("mu","history_mu")]:
    filename                = findHistoryFile(name_old_file+".npy",name_old_file+"_up_to_iteration_")
    if (filename is not None):
        quantities[name]    = np.load(filename)
for name in ["Phi","delta","w","c1","c2","L","U"]:
    filename                = findHistoryFile("history_FSTPSO_"+name+".npy","history_FSTPSO_"+name+"_up_to_iteration_")
    if (filename is not None):
        # first dimension: iteration, second dimension: particle
        quantities[name]    = np.load(filename).T
if (len(quantities)>0):
    np.savez("optimizer_history.npz",**quantities)
    print("optimizer_history.npz written with the quantities: "+", ".join(quantities))
