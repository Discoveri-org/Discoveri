# Tutorials

These Jupyter notebooks explain step by step how to use ``:Discoveri``. If it is your first optimization, start from Tutorials 1 and 2. Each notebook can be launched without launching the others, but it must be launched from this folder.

In the next figure, an arrow from a tutorial to another one means that we suggest to complete the first one before:

![Map of the tutorials, where the arrows show which ones to complete first](images/tutorials_map.png)

## Start here: the optimization methods
After Tutorial 1, choose the methods that interest you. They are also described in the [main README](../../README.md#optimization-methods).

| Tutorial | What you will learn |
|---|---|
| **1.** [Grid Search and Random Search](01_grid_search_and_random_search.ipynb) | Launch an optimization, read its results and measure the convergence |
| **2.** [Particle Swarm Optimization, Adaptive PSO and FST-PSO](02_particle_swarm_optimization.ipynb) | Explore the search space with a swarm of particles |
| **3.** [Genetic Algorithm](03_genetic_algorithm.ipynb) | Make a population of solutions evolve, to fit a spectrum |
| **4.** [Covariance Matrix Adaptation Evolution Strategy (CMA-ES)](04_cma_es.ipynb) | Adapt the region where to search, to find the phase of a laser beam from two images |
| **5.** [Bayesian Optimization](05_bayesian_optimization.ipynb) | Use a model of the function to choose each evaluation, when only a few of them are possible |

## Choose an optimization method

| Tutorial | What you will learn |
|---|---|
| **6.** [Compare the optimization methods](06_compare_the_methods.ipynb) | Compare the methods in a fair way, and choose one for your problem |

## Simulations and more complex workflows

| Tutorial | What you will learn |
|---|---|
| **7.** [Launch simulations on your computer](07_launch_simulations.ipynb) | Launch several simulations at the same time, to focus an electron beam with three magnets |
| **8.** [Several simulations for each sample](08_several_simulations_for_each_sample.ipynb) | Evaluate each sample in several conditions, to find the defects of a space telescope |
| **Advanced.** [Optimization of Particle in Cell simulations](advanced_optimization_of_PIC_simulations/README.md) | Optimize a laser wakefield accelerator with the code Smilei, on a workstation or on a cluster. It is not a notebook, and it needs more time |

## Useful features

| Tutorial | What you will learn |
|---|---|
| **9.** [Restart an optimization](09_restart.ipynb) | Continue an optimization that was interrupted, or restart from a chosen iteration with different parameters |
| **10.** [Integers and real numbers together](10_discrete_parameters.ipynb) | Optimize discrete and real parameters together, to describe a laser beam that is not Gaussian |
