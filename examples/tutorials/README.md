# Tutorials

These Jupyter notebooks introduce the optimization methods available in ``:Discoveri``. If it is your first optimization, start from Tutorials 1 and 2. Tutorials 3, 4 and 5 are more independent from each other: you can choose the methods that interest you. Before Tutorials 6 and 7, we suggest to complete Tutorials 1 and 2. Before Tutorial 8, on the comparison of the methods, we suggest to complete Tutorials 1, 2, 3 and 5. Before Tutorial 9, on samples that need several simulations, we suggest to complete Tutorials 1 and 3. Before Tutorial 10, on discrete parameters, we suggest to complete Tutorials 1 and 4. Each notebook can be launched without launching the others, but it must be launched from this folder.

| | Tutorial | What you will learn |
|---|---|---|
| 1 | [Grid Search and Random Search](01_grid_search_and_random_search.ipynb) | how to launch an optimization and read its results, when to use each of these two methods, and how to measure the convergence |
| 2 | [Particle Swarm Optimization, Adaptive PSO and FST-PSO](02_particle_swarm_optimization.ipynb) | how a swarm of particles explores the search space, the effect of its hyperparameters, and two variants that change them automatically |
| 3 | [Genetic Algorithm](03_genetic_algorithm.ipynb) | how a population of solutions evolves, how to fit data, and how to combine an optimizer with a classic fit |
| 4 | [Covariance Matrix Adaptation Evolution Strategy (CMA-ES)](04_cma_es.ipynb) | how CMA-ES adapts the region where to search, how to find the phase of a laser beam from two images, and a comparison with the Gerchberg-Saxton algorithm |
| 5 | [Bayesian Optimization](05_bayesian_optimization.ipynb) | how a model of the function is used to choose each evaluation, how to visualize the model in one and two dimensions, and when this method is the best choice |
| 6 | [Restart an optimization](06_restart.ipynb) | how to continue an optimization that was interrupted, how to go back to a chosen iteration and continue with different parameters, and what can be changed |
| 7 | [Launch simulations on your computer](07_launch_simulations.ipynb) | how to optimize the result of a simulation, how to launch several simulations at the same time without overloading your computer, how to focus an electron beam with three magnets, and what to change to use a cluster |
| 8 | [Compare the optimization methods](08_compare_the_methods.ipynb) | why no method is the best for every problem, why one run of each method is not enough to compare them, how the best method changes with the number of evaluations and of simulations in parallel, and how to choose a method for your problem |
| 9 | [Several simulations for each sample](09_several_simulations_for_each_sample.ipynb) | how to find the defects of a space telescope from the images of a star, how to use several cases for each sample, and how to choose them |
| 10 | [Integers and real numbers together](10_discrete_parameters.ipynb) | how to optimize discrete and real parameters together, how to find the formula of a laser beam that is not Gaussian, how to use the uncertainty of the measurements, and how to check if a discrete parameter is well determined |

## Advanced tutorials
These tutorials need other programs, and more time or a cluster. They are not notebooks: each one has its own page with the instructions.

| Tutorial | What you will learn |
|---|---|
| [Optimization of Particle in Cell simulations](advanced_optimization_of_PIC_simulations/README.md) | how to optimize the charge and the energy spectrum of an electron beam accelerated by a laser wakefield, with the code Smilei, on a workstation or on a cluster. We suggest to complete Tutorials 5 and 7 first |
