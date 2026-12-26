##### Author      : Francesco Massimo (Laboratoire de Physique des Gaz et des Plasmas, CNRS)
##### Purpose     : read and visualize the history of the hyperparameters of the FST-PSO
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size":16,"legend.fontsize":11,"figure.autolayout":True})

# the colors repeat after 10 curves, then change also the line style
line_styles = ["-","--","-.",":"]

########## Read the history of the hyperparameters
# for each array, first dimension: iteration, second dimension: particle
optimizer_history              = np.load("optimizer_history.npz")
number_of_iterations           = np.shape(optimizer_history["w"])[0]
number_of_particles            = np.shape(optimizer_history["w"])[1]
iterations                     = np.arange(1,number_of_iterations+1)

quantities_to_plot             = {"delta" : "delta",
                                  "Phi"   : "Phi",
                                  "w"     : "Inertia weight w",
                                  "c1"    : "Acceleration coefficient c1",
                                  "c2"    : "Acceleration coefficient c2",
                                  "L"     : "Minimum absolute value of velocity L",
                                  "U"     : "Maximum absolute value of velocity U"}

########## Plot
plt.ion()
for quantity,label in quantities_to_plot.items():
    plt.figure()
    for iparticle in range(0,number_of_particles):
        plt.plot(iterations,optimizer_history[quantity][:,iparticle],marker=".",linestyle=line_styles[(iparticle//10)%4],label="Sample "+str(iparticle))
    plt.xlabel("Iteration number")
    plt.ylabel(label)
    plt.legend()
