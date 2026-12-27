##### Author      : Francesco Massimo (Laboratoire de Physique des Gaz et des Plasmas, CNRS)
##### Purpose     : compare optimization histories from multiple optimization runs in the same directory


import numpy as np
import matplotlib.pyplot as plt
import os
import pandas as pd


##### Find the optimization runs to read
##### assuming that all the directories in the present path have one optimization run for each directory

plt.rcParams.update({"font.size":16,"legend.fontsize":11,"figure.autolayout":True})

history_filename                    = "optimization_history.csv"
runs_to_read                        = sorted([directory for directory in os.listdir() if os.path.isfile(os.path.join(directory,history_filename))])

#### Read all data from each run
histories                           = [pd.read_csv(os.path.join(run,history_filename)) for run in runs_to_read]

##### assuming that all runs have the same number of samples at each iteration,
##### use only the iterations present in all the runs
number_of_iterations                = min([history["iteration"].max() for history in histories])
iterations                          = np.arange(1,number_of_iterations+1)
# the number of samples can be different for each iteration
number_of_evaluations               = histories[0].groupby("iteration").size().cumsum().to_numpy()[0:number_of_iterations]

history_optimization_runs           = np.zeros(shape=(number_of_iterations,len(runs_to_read)))
history_time_runs                   = np.zeros(shape=(number_of_iterations,len(runs_to_read)))

for index_run,history in enumerate(histories):
    maximum_for_each_iteration      = history.groupby("iteration")["function_value"].max().to_numpy()
    time_to_complete_iterations_s   = history.groupby("iteration")["time_s"].max().to_numpy()

    # maximum value found until each iteration
    history_optimization_runs[:,index_run] = np.fmax.accumulate(maximum_for_each_iteration)[0:number_of_iterations]
    history_time_runs[:,index_run]         = time_to_complete_iterations_s[0:number_of_iterations]

##### Plot averages of optimization history, individual optimization histories and error bars

color               = "b"
optimization_method = "PSO" #"Bayesian Optimization"#"Random Search with Halton Sequence"#"Bayesian Optimization"
plt.ion()



# as function of iteration number
plt.figure(1)
label = ""
for irun in range(0,len(runs_to_read)):
    if irun == 0:
        label="individual, "+optimization_method
    else:
        label=""
    plt.plot(iterations,history_optimization_runs[:,irun],color=color,label=label,alpha=0.3,linewidth=0.8)
plt.plot(iterations,np.average(history_optimization_runs,axis=1 ),label="average, "+optimization_method ,color=color)
plt.fill_between(iterations,np.average(history_optimization_runs,axis=1)-np.std(history_optimization_runs,axis=1 ),np.average(history_optimization_runs,axis=1 )+np.std(history_optimization_runs,axis=1 ),color=color,alpha=0.1)

plt.xlabel("Iteration number")
plt.ylabel("Maximum objective function value found")
plt.legend()

# as function of time
plt.figure(2)
label = ""
for irun in range(0,len(runs_to_read)):
    if irun == 0:
        label="individual, "+optimization_method
    else:
        label=""
    plt.plot(history_time_runs[:,irun]/3600.,history_optimization_runs[:,irun],color=color,label=label,alpha=0.3,linewidth=0.8)

average_time_for_iterations = np.average(history_time_runs,axis=1)
plt.plot(average_time_for_iterations/3600.,np.average(history_optimization_runs,axis=1 ),label="average, "+optimization_method ,color=color)
plt.fill_between(average_time_for_iterations/3600.,np.average(history_optimization_runs,axis=1 )-np.std(history_optimization_runs,axis=1 ),np.average(history_optimization_runs,axis=1 )+np.std(history_optimization_runs,axis=1 ),color=color,alpha=0.1)

plt.xlabel("Time lapsed [h]")
plt.ylabel("Maximum objective function value found")
plt.legend()

# as function of number of function evaluations
plt.figure(3)
label = ""
for irun in range(0,len(runs_to_read)):
    if irun == 0:
        label="individual, "+optimization_method
    else:
        label=""
    plt.plot(number_of_evaluations,history_optimization_runs[:,irun],color=color,label=label,alpha=0.3,linewidth=0.8)
plt.plot(number_of_evaluations,np.average(history_optimization_runs,axis=1 ),label="average, "+optimization_method ,color=color)
plt.fill_between(number_of_evaluations,np.average(history_optimization_runs,axis=1)-np.std(history_optimization_runs,axis=1 ),np.average(history_optimization_runs,axis=1 )+np.std(history_optimization_runs,axis=1 ),color=color,alpha=0.1)

plt.xlabel("Number of function evaluations")
plt.ylabel("Maximum objective function value found")
plt.legend()
