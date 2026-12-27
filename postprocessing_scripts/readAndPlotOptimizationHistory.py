##### Author      : Francesco Massimo (Laboratoire de Physique des Gaz et des Plasmas, CNRS)
##### Purpose     : read and visualize the optimization history of only one optimization run

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import os

plt.rcParams.update({"font.size":16,"legend.fontsize":11,"figure.autolayout":True})

# the colors repeat after 10 curves, then change also the line style
line_styles = ["-","--","-.",":"]

########## Read data of positions and function values
# this script must be used in the folder of the optimization run, which can be still in progress

history                         = pd.read_csv("optimization_history.csv").sort_values("configuration")

# the columns with the coordinates are between the column "sample" and the column "function_value"
columns                         = list(history.columns)
input_parameters_names          = columns[columns.index("sample")+1:columns.index("function_value")]
number_of_dimensions            = len(input_parameters_names)
samples                         = np.unique(history["sample"])
iterations                      = np.unique(history["iteration"])
# the number of samples can be different for each iteration
number_of_evaluations           = history.groupby("iteration").size().cumsum().to_numpy()

########## Print optimum over all optimization history
best_case                       = history.loc[history["function_value"].idxmax()]

print("\n Optimum function value = ",best_case["function_value"],", found in configuration ",int(best_case["configuration"])," (iteration ",int(best_case["iteration"]),") at position:" )
for name in input_parameters_names:
    print(" ",name," = ",best_case[name])

########## Plot data from optimization history of the samples
plt.ion()

###  plot the value of the function to optimize of all samples over the iterations
plt.figure()
for isample in samples:
    history_sample = history[history["sample"]==isample]
    plt.plot(history_sample["iteration"],history_sample["function_value"],marker='.',linestyle=line_styles[(isample//10)%4],label="Sample "+str(isample))
plt.ylabel("Function value")
plt.xlabel("Iteration number")
plt.legend()

### plot the convergence plot, i.e. the maximum value of the function to optimize (for the current iteration and for all the optimization history)
optimizer_maximum_for_this_iteration = history.groupby("iteration")["function_value"].max().to_numpy()
optimizer_maximum_until_now          = np.fmax.accumulate(optimizer_maximum_for_this_iteration)

plt.figure()
plt.scatter(iterations,optimizer_maximum_for_this_iteration,label="Optimizer maximum at this iteration")
plt.plot(iterations,optimizer_maximum_until_now,label="Optimizer maximum until now",marker='.')
plt.xlabel("Iteration number")
plt.ylabel("Objective function value")
plt.legend()

# plot the best function value evolution as function of the number of function evaluations
plt.figure()
plt.scatter(number_of_evaluations,optimizer_maximum_for_this_iteration,label="Optimizer maximum at this iteration")
plt.plot(number_of_evaluations,optimizer_maximum_until_now,label="Optimizer maximum until now",marker='.')
plt.xlabel("Number of function evaluations")
plt.ylabel("Objective function value")
plt.legend()

### plots used only in some special cases for the number of dimensions

# optimization in a 1-dimensional parameter space
if (number_of_dimensions==1):

    # visualize how the samples move in the 1-dimensional space in the whole optimization history
    plt.figure()
    for isample in samples:
        history_sample = history[history["sample"]==isample]
        plt.plot(history_sample["iteration"],history_sample[input_parameters_names[0]],label="Sample "+str(isample),marker='.',linestyle=line_styles[(isample//10)%4])
    plt.xlabel("Iteration number")
    plt.ylabel(input_parameters_names[0])
    plt.legend()

    # visualize the sampling of the function
    plt.figure()
    plt.scatter(history[input_parameters_names[0]],history["function_value"])
    plt.xlabel(input_parameters_names[0])
    plt.ylabel("Function value")

elif (number_of_dimensions==2):

    # visualize how the samples move in the 2-dimensional space in the whole optimization history
    plt.figure()
    for isample in samples:
        history_sample = history[history["sample"]==isample]
        plt.plot(history_sample[input_parameters_names[0]],history_sample[input_parameters_names[1]],label="Sample "+str(isample),marker='.',linestyle=line_styles[(isample//10)%4])
    plt.xlabel(input_parameters_names[0])
    plt.ylabel(input_parameters_names[1])
    plt.legend()

    # visualize the sampling of the function, the colorbar tells the function value
    plt.figure()
    im = plt.scatter(history[input_parameters_names[0]],history[input_parameters_names[1]],c=history["function_value"])
    plt.xlabel(input_parameters_names[0])
    plt.ylabel(input_parameters_names[1])
    plt.colorbar(im,label="Function value")

########## Plot the time needed to complete the iterations
time_to_complete_iterations_s = history.groupby("iteration")["time_s"].max().to_numpy()

plt.figure()
plt.plot(iterations,time_to_complete_iterations_s/3600.,marker=".")
plt.xlabel("Number of iterations")
plt.ylabel("Time lapsed [h]")

########## Plot the optimization history of subswarms
if os.path.isfile("optimizer_history.npz"):
    optimizer_history = np.load("optimizer_history.npz")

    if ("subswarm_index" in optimizer_history):
        # first dimension: iteration, second dimension: particle
        subswarm_index                       = optimizer_history["subswarm_index"]
        number_of_subswarms                  = np.amax(subswarm_index)+1

        # use only the iterations present in both files
        number_of_iterations_with_index      = np.shape(subswarm_index)[0]
        history_subswarms                    = history[history["iteration"]<=number_of_iterations_with_index].copy()
        history_subswarms["subswarm"]        = subswarm_index[history_subswarms["iteration"]-1,history_subswarms["sample"]]

        plt.figure()
        for iswarm in range(0,number_of_subswarms):
            subswarm_maximum_for_this_iteration = history_subswarms[history_subswarms["subswarm"]==iswarm].groupby("iteration")["function_value"].max()
            line, = plt.plot(subswarm_maximum_for_this_iteration.index,np.fmax.accumulate(subswarm_maximum_for_this_iteration.to_numpy()),label="maximum until now of subswarm "+str(iswarm),marker='.')
            plt.scatter(subswarm_maximum_for_this_iteration.index,subswarm_maximum_for_this_iteration,color=line.get_color(),label="maximum at this iteration of subswarm "+str(iswarm))
        plt.xlabel("Iteration number")
        plt.ylabel("Function value")
        plt.legend()
