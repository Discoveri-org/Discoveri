# This example shows the use of CMA-ES (Covariance Matrix Adaptation Evolution Strategy)
# with a function which has a narrow and oblique peak, i.e. where the effects of the two parameters are correlated.
# The samples are drawn from a Gaussian distribution, whose positions with the same probability form an ellipse.
# The figure shows how this ellipse adapts to the shape of the peak during the optimization

import numpy as np
import pandas as pd
import os,sys
import matplotlib.pyplot as plt

path_discoveri = "/Users/francescomassimo/Codes/Optimization_on_cluster/Discoveri"
sys.path.insert(0, path_discoveri)

# import Discoveri class
from discoveriMain import createOptimizationRun


###########################################################################
############# Parameters for a generic optimization method ################
###########################################################################

#### Parameter space to explore
number_of_dimensions               = 2
search_interval                    = [[0.,10.],[0.,10.]]
input_parameters_names             = ["dim0","dim1"]

number_of_samples_per_iteration    = 10

#### Optimization parameters
number_of_iterations               = 20

#### Diagnostic and output dump periodicity
iterations_between_outputs         = 1

#### Flag used to set if a numpy function or simulation results are optimized:
#### if True it optimizes (i.e. maximizes) a numpy function defined in test_function
use_test_function                  = True

test_function                      = None
simulation_postprocessing_function = None

position_of_the_peak               = [7.,6.5]
angle_of_the_peak                  = 40.*np.pi/180.

def my_test_function(X): # maximum equal to 0 in position_of_the_peak
    # distances from the maximum along the two axes of the peak
    distance_along_major_axis =  (X[0]-position_of_the_peak[0])*np.cos(angle_of_the_peak)+(X[1]-position_of_the_peak[1])*np.sin(angle_of_the_peak)
    distance_along_minor_axis = -(X[0]-position_of_the_peak[0])*np.sin(angle_of_the_peak)+(X[1]-position_of_the_peak[1])*np.cos(angle_of_the_peak)
    return -(distance_along_major_axis/3.)**2-(distance_along_minor_axis/0.5)**2

test_function                      = my_test_function


starting_directory = ""


###########################################################################
##################  Set the optimization method ###########################
###########################################################################

optimization_method                = "CMA-ES"

# standard deviation of the initial Gaussian distribution, normalized by the size of the search interval.
# Check how the ellipses change if you choose 0.1 or 0.5
initial_step_size                  = 0.15

# the same seed always gives the same results, change it to start from a different position
random_seed                        = 1

###########################################################################
############## Run the optimization, plot the ellipses ####################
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
                                               initial_step_size               = initial_step_size,                \
                                               random_seed                     = random_seed                       \
                                               )
    # execute optimization run
    optimization_run.execute()

    # load the optimization history
    history            = pd.read_csv("optimization_history.csv")

    # load the Gaussian distribution used to draw the samples of each iteration
    optimizer_history  = np.load("optimizer_history.npz")
    mean               = optimizer_history["mean"]
    covariance_matrix  = optimizer_history["covariance_matrix"]

    # values of the function, to plot them in the background
    x_mesh             = np.linspace(search_interval[0][0],search_interval[0][1],num=200)
    y_mesh             = np.linspace(search_interval[1][0],search_interval[1][1],num=200)
    function_mesh      = my_test_function(np.meshgrid(x_mesh,y_mesh))

    # plot the samples and the ellipse at some iterations
    iterations_to_plot = [1,4,8,14]
    plt.ion()
    plt.rcParams.update({"font.size":16})
    figure,axes        = plt.subplots(1,len(iterations_to_plot),figsize=(20,6),sharey=True)

    for axis,iteration in zip(axes,iterations_to_plot):
        # the logarithm makes the shape of the peak visible also far from the maximum
        axis.contourf(x_mesh,y_mesh,-np.log10(0.03-function_mesh),levels=25,cmap="Greys_r",alpha=0.75)

        # ellipse at two standard deviations from the mean: its axes are the eigenvectors of the covariance matrix,
        # and their half-lengths are proportional to the square root of the eigenvalues.
        # The iterations start from 1 in optimization_history.csv, while the array indices start from 0
        eigenvalues,eigenvectors = np.linalg.eigh(covariance_matrix[iteration-1])
        angle          = np.linspace(0.,2.*np.pi,num=200)
        unit_circle    = np.array([np.cos(angle),np.sin(angle)])
        ellipse        = mean[iteration-1][:,None]+2.*np.dot(eigenvectors*np.sqrt(eigenvalues),unit_circle)
        axis.plot(ellipse[0],ellipse[1],color="red",linewidth=3,label="ellipse")
        axis.plot(mean[iteration-1][0],mean[iteration-1][1],"+",color="red",markersize=16,markeredgewidth=3,label="mean")

        # the best half of the samples is used to adapt the distribution
        samples        = history[history["iteration"]==iteration].sort_values("function_value",ascending=False)
        best_samples   = samples.iloc[:number_of_samples_per_iteration//2]
        other_samples  = samples.iloc[number_of_samples_per_iteration//2:]
        axis.scatter(best_samples["dim0"] ,best_samples["dim1"] ,s=80,color="dodgerblue",edgecolor="white",zorder=3,label="best half of the samples")
        axis.scatter(other_samples["dim0"],other_samples["dim1"],s=80,color="white",edgecolor="dodgerblue",zorder=3,label="other samples")
        axis.plot(position_of_the_peak[0],position_of_the_peak[1],"*",color="gold",markeredgecolor="black",markersize=18,label="maximum")

        axis.set_title("Iteration "+str(iteration))
        axis.set_xlabel("dim0")
        axis.set_xlim(search_interval[0])
        axis.set_ylim(search_interval[1])
        axis.set_aspect("equal")

    axes[0].set_ylabel("dim1")
    handles,labels     = axes[0].get_legend_handles_labels()
    figure.legend(handles,labels,loc="lower center",ncol=5,frameon=False)
    figure.tight_layout(rect=(0.,0.1,1.,1.))

    plt.show()
