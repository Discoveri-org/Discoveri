##### Author      : Francesco Massimo (Laboratoire de Physique des Gaz et des Plasmas, CNRS)
##### Purpose     : read and visualize the history of the hyperparameters of the Adaptive Particle Swarm Optimization
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size":16,"legend.fontsize":11,"figure.autolayout":True})

########## Read the history of the hyperparameters, each array has one element per iteration
optimizer_history = np.load("optimizer_history.npz")
iterations        = np.arange(1,np.size(optimizer_history["w"])+1)

########## Plot
plt.ion()
plt.figure()
plt.plot(iterations,optimizer_history["c1"],label="c1",marker="o")
plt.plot(iterations,optimizer_history["c2"],label="c2",marker="s",linestyle="--")
plt.plot(iterations,optimizer_history["evolutionary_factor_f"],label="f",marker="^",linestyle="-.")
plt.plot(iterations,optimizer_history["w"],label="w",marker="v",linestyle=":")
plt.plot(iterations,optimizer_history["mu"],label="mu",marker="d")
plt.xlabel("Iteration number")
plt.legend()
