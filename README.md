[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.10139399.svg)](https://doi.org/10.5281/zenodo.10139399)

# ``:Discoveri``
**Data-driven Investigation through Simulations on Clusters for the Optimization of the physical Variables' Effects in Regimes of Interest**

``:Discoveri`` is a Python library to find the maximum of a function `f(X)` with derivative-free methods. The function can be:
- a **Python function**;
- the **result of a simulation**: ``:Discoveri`` prepares the simulations, launches them on your computer or on a cluster, waits for their end and reads their results.

<p align="center"><img src="doc/images/workflow.png" width="620" alt="The optimizer chooses the positions X, the function is evaluated, and the results are used for the next iteration"></p>

This is a complete optimization, with a function of two parameters:
```python
from discoveri import createOptimizationRun

# the maximum is in (3,4)
def my_function(X):
    return -(X[0]-3.)**2-(X[1]-4.)**2

optimization_run = createOptimizationRun(
    optimization_method             = "FST-PSO",
    test_function                   = my_function,
    search_interval                 = [[0.,10.],[0.,10.]],
    number_of_samples_per_iteration = 10,
    number_of_iterations            = 20)
optimization_run.execute()
```

## Contents
- [Installation](#installation)
- [Tutorials and examples](#tutorials-and-examples)
- [Basic concepts](#basic-concepts)
- [Optimization methods](#optimization-methods): [Grid Search](#grid-search), [Random Search](#random-search), [User-Defined Samples](#user-defined-samples), [Particle Swarm Optimization](#particle-swarm-optimization), [Adaptive Particle Swarm Optimization](#adaptive-particle-swarm-optimization), [FST-PSO](#fst-pso), [Genetic Algorithm](#genetic-algorithm), [CMA-ES](#cma-es), [Bayesian Optimization](#bayesian-optimization)
- [Parameters of the input file](#parameters-of-the-input-file): [general](#general-parameters), [function to optimize](#function-to-optimize), [simulations](#simulations), [deleting the large files](#deleting-the-large-files), [several simulations for each sample](#several-simulations-for-each-sample), [discrete inputs](#discrete-inputs), [identical samples](#identical-samples), [failed simulations](#failed-simulations), [output](#output-on-the-screen-and-in-the-files)
- [Output files](#output-files)
- [Restart from a previous optimization run](#restart-from-a-previous-optimization-run)
- [Postprocessing scripts](#postprocessing-scripts)
- [Developer guide](#developer-guide)
- [Automatic tests](#automatic-tests)
- [Contributors](#contributors)
- [Releases](releases.md): the main changes of each version

## Installation
``:Discoveri`` needs Python 3.10 or a more recent version. To download it, with its examples and tutorials, and install it:
```
git clone https://github.com/Discoveri-org/Discoveri.git
cd Discoveri
python3 -m pip install -e .
```
The required libraries (`numpy`, `scipy`, `scikit-learn`, `matplotlib`, `pandas`) are installed automatically.
With the option `-e`, the changes to the files in this folder, e.g. after a `git pull`, are used without installing ``:Discoveri`` again.

If you do not need the examples, the tutorials and the scripts in the folder `postprocessing_scripts`, only this command is necessary:
```
python3 -m pip install git+https://github.com/Discoveri-org/Discoveri.git
```

To open the tutorials, which are Jupyter notebooks, from the ``Discoveri`` folder:
```
python3 -m pip install -e ".[tutorials]"
cd examples/tutorials
python3 -m notebook
```

The script `postprocessing_scripts/extractAllData.py` also needs the library `seaborn`.
The input files that import the library from its folder, with `sys.path.insert(0,path_discoveri)` and `from discoveriMain import createOptimizationRun`, can still be used.

If ``Discoveri`` is used to optimize the result of ``Smilei`` simulations, then also the postprocessing library `happi` will be necessary.

## Tutorials and examples
If you are new to ``:Discoveri``, start from the **[tutorials](examples/tutorials/README.md)**. They are Jupyter notebooks which introduce the optimization methods step by step, with figures and examples from physics. They also explain how to launch simulations, how to restart an optimization and how to compare the methods.

To prepare your own optimization, the folder **[examples](examples/README.md)** contains a Python script for each method and for other features, e.g. the restart. They can be copied and adapted.

## Basic concepts
- **Position `X`:** an array with the values of the `number_of_dimensions` parameters to optimize. They can vary continuously between the limits given by `search_interval`.
- **Function `f(X)`:** it returns a real number. ``:Discoveri`` always searches for its **maximum**: to find a minimum, change the sign of the function.
- **Sample:** an evaluation of `f(X)` at a position `X`. If simulations are used, each sample is a simulation.
- **Iteration:** a group of `number_of_samples_per_iteration` samples. When all their results are available, the optimizer chooses the positions of the next iteration.

Derivative-free (also called black-box) methods are used when the function is unknown or costly to evaluate. If the gradients of the function are known, probably there are more efficient methods to optimize it.

## Optimization methods
**There is no method that is the best for every problem.** The following list is a starting point. In the images, the blue points are the positions evaluated by each method, the red star is the maximum of the function, and the grey background is the function (the brighter, the larger).

<table>
<tr><td width="120"><img src="doc/images/grid_search.png" width="120" alt="grid search"></td><td><b><a href="#grid-search">Grid Search</a></b><br><b>Positions:</b> on a regular grid.<br><b>When to try it:</b> one or two parameters, to see the function everywhere.<br><a href="examples/tutorials/01_grid_search_and_random_search.ipynb">Tutorial 1</a>, <a href="examples/example_scripts/Grid_Search.py">script</a></td></tr>
<tr><td width="120"><img src="doc/images/random_search.png" width="120" alt="random search"></td><td><b><a href="#random-search">Random Search</a></b><br><b>Positions:</b> at random, in the whole search space.<br><b>When to try it:</b> a first idea of the function, and a reference for the other methods.<br><a href="examples/tutorials/01_grid_search_and_random_search.ipynb">Tutorial 1</a>, <a href="examples/example_scripts/Random_Search.py">script</a></td></tr>
<tr><td width="120"><img src="doc/images/user_defined_samples.png" width="120" alt="user defined samples"></td><td><b><a href="#user-defined-samples">User-Defined Samples</a></b><br><b>Positions:</b> they are given by the user.<br><b>When to try it:</b> to launch selected simulations, without optimizing.<br><a href="examples/example_scripts/User_Defined_Samples.py">Script</a></td></tr>
<tr><td width="120"><img src="doc/images/particle_swarm_optimization.png" width="120" alt="particle swarm optimization"></td><td><b><a href="#particle-swarm-optimization">Particle Swarm Optimization</a>, <a href="#adaptive-particle-swarm-optimization">Adaptive PSO</a>, <a href="#fst-pso">FST-PSO</a></b><br><b>Positions:</b> particles move towards the best positions found by themselves and by the swarm (arrows).<br><b>When to try it:</b> many evaluations, also in parallel. FST-PSO does not need to choose the hyperparameters of the particles.<br><a href="examples/tutorials/02_particle_swarm_optimization.ipynb">Tutorial 2</a>, scripts: <a href="examples/example_scripts/PSO.py">PSO</a>, <a href="examples/example_scripts/Adaptive_PSO.py">Adaptive PSO</a>, <a href="examples/example_scripts/FST_PSO.py">FST-PSO</a></td></tr>
<tr><td width="120"><img src="doc/images/genetic_algorithm.png" width="120" alt="genetic algorithm"></td><td><b><a href="#genetic-algorithm">Genetic Algorithm</a></b><br><b>Positions:</b> the best positions are combined to obtain the new ones. In the image, a new position (green) is drawn in the green area around two "parents" (orange).<br><b>When to try it:</b> many evaluations, also in parallel.<br><a href="examples/tutorials/03_genetic_algorithm.ipynb">Tutorial 3</a>, <a href="examples/example_scripts/Genetic_Algorithm.py">script</a></td></tr>
<tr><td width="120"><img src="doc/images/cma_es.png" width="120" alt="cma es"></td><td><b><a href="#cma-es">CMA-ES</a></b><br><b>Positions:</b> drawn from a Gaussian distribution, which adapts to the function (ellipses, from light to dark red).<br><b>When to try it:</b> one main peak, with parameters that must be changed together.<br><a href="examples/tutorials/04_cma_es.ipynb">Tutorial 4</a>, <a href="examples/example_scripts/CMA_ES.py">script</a></td></tr>
<tr><td width="120"><img src="doc/images/bayesian_optimization.png" width="120" alt="bayesian optimization"></td><td><b><a href="#bayesian-optimization">Bayesian Optimization</a></b><br><b>Positions:</b> with a model of the function, built with all the previous results (grey background of the image).<br><b>When to try it:</b> few parameters, expensive evaluations, only one or a few of them in parallel.<br><a href="examples/tutorials/05_bayesian_optimization.ipynb">Tutorial 5</a>, <a href="examples/example_scripts/Bayesian_Optimization.py">script</a></td></tr>
</table>

The methods can be divided in groups:
- **sampling without optimization:** User-Defined Samples;
- **baselines:** Grid Search and Random Search. The previous results are not used to choose the next positions;
- **evolutionary computation:** Particle Swarm Optimization and its variants (also called swarm intelligence methods), Genetic Algorithm and CMA-ES. At each iteration a group of positions is evaluated, and the best results are used to choose the next ones. They are often called evolutionary algorithms;
- **methods with a surrogate model:** Bayesian Optimization.

The hyperparameters of each method are described below. They are given to `createOptimizationRun` like the other parameters. An error is raised if a hyperparameter is not used by the chosen method.

### Grid Search
`optimization_method = "Grid Search"`

The samples are evenly distributed between the limits of `search_interval` in each dimension.

**Hyperparameters:**
- `samples_per_dimension` (required): list of `number_of_dimensions` integers: number of samples in each dimension. Their product must be equal to `number_of_samples_per_iteration` multiplied by `number_of_iterations`.

### Random Search
`optimization_method = "Random Search"`

The samples are distributed at random in the whole `search_interval`.

**Hyperparameters:**
- `use_Halton_sequence` (default: `True`): if `True`, the samples are drawn with a scrambled [Halton sequence](https://en.wikipedia.org/wiki/Halton_sequence), which distributes them more uniformly. Otherwise, they are drawn from a uniform distribution.

### User-Defined Samples
`optimization_method = "User-Defined Samples"`

The function is evaluated at the positions provided by the user, without optimizing it. This is useful to launch selected simulations, or to repeat the same position several times to measure the noise of the results.

**Hyperparameters:**
- `positions` (required): list or `numpy` array with one row for each sample, containing the values of its parameters. For example, `positions = [[2.,13.],[2.5,14.],[3.,12.5]]` defines three samples of two parameters.

`search_interval` and `number_of_iterations` can be omitted. By default, all the positions are evaluated in one iteration, i.e. all the simulations are launched together. If `number_of_samples_per_iteration` is provided, the positions are evaluated in groups of that size, in the given order; the last group can be smaller.

### Particle Swarm Optimization
`optimization_method = "Particle Swarm Optimization"`

The samples are the particles of a swarm. Each particle has a position and a velocity, and remembers the best position that it has visited. At each iteration, three terms determine its new velocity: its present velocity, the attraction towards its own best position, and the attraction towards the best position found by the swarm.

**Hyperparameters:**
- `w` (default: `0.8`): inertia weight: with high values, the velocity of the particle changes more slowly. It must be smaller than 1, otherwise the velocity diverges.
- `c1` (default: `2.`): cognitive acceleration coefficient: high values attract each particle towards the best position found by itself.
- `c2` (default: `2.`): social acceleration coefficient: high values attract each particle towards the best position found by the swarm. `c1+c2` must not be larger than 4.
- `w1`, `w2` (default: `w`): initial and final inertia weight. If they are provided, the inertia weight changes linearly from `w1` to `w2`.
- `max_speed` (default: `0.4` times the size of `search_interval`): array with the maximum speed in each dimension. It is also the maximum initial speed of the particles.
- `boundary_conditions` (default: `"relocating"`): what happens to a coordinate of a particle that exits the `search_interval`. With `"relocating"`, it is drawn again at random inside the interval, and the velocity does not change. With `"damping"`, it is moved to the boundary, and the velocity in that dimension is inverted and multiplied by a random number between 0 and 1.

**Multiple swarms.** The particles can be divided in independent swarms:
- `use_multiple_swarms` (default: `False`): if `True`, the particles are divided in swarms of `subswarm_size` particles.
- `subswarm_size` (required): number of particles of each swarm. The total number of particles must be a multiple of it.
- `subswarms_distribution` (default: whole space): initial distribution of each swarm: in the whole space with `"all_the_search_space"`, or in a different part of it with `"search_space_subdomains"`.
- `subswarm_regrouping` (default: `False`): if `True`, the particles are periodically reassigned at random to a different swarm.
- `iterations_beween_subswarm_regrouping` (default: `5`): number of iterations between two regroupings.

**Details.** This is the version with an inertia weight, described in Y. Shi and R. C. Eberhart (1998) https://ieeexplore.ieee.org/document/699146 . For each particle `i` and each dimension `k`, the velocity `V` and the position `X` are updated with
```
V_i_k(t+1) = w*V_i_k(t)
           + c1*rand1*[Best_X_i_k-X_i_k(t)]
           + c2*rand2*[Best_X_swarm_k-X_i_k(t)]
X_i_k(t+1) = X_i_k(t) + V_i_k(t+1)
```
where `rand1` and `rand2` are random numbers between 0 and 1, `Best_X_i` is the best position found by the particle, and `Best_X_swarm` the best one found by the swarm. The initial positions are drawn with a scrambled Halton sequence. The regrouping of the swarms is similar to the one of J. J. Liang and P. N. Suganthan, Proceedings 2005 IEEE Swarm Intelligence Symposium (2005) https://doi.org/10.1109/SIS.2005.1501611 .

### Adaptive Particle Swarm Optimization
`optimization_method = "Adaptive Particle Swarm Optimization"`

In this variant, `c1`, `c2`, `w` and the maximum speed change automatically during the optimization, depending on how the particles are distributed (evolutionary state of the swarm).

**Hyperparameters:**
- `w` (default: `0.9`): initial inertia weight.
- `c1`, `c2` (default: `2.`): initial acceleration coefficients. `c1+c2` must not be larger than 4.
- `mu_min`, `mu_max` (default: `0.4`, `0.7`): minimum and maximum value of `mu`, i.e. the ratio between the maximum speed and the size of `search_interval` in each dimension. The initial value is `mu_max`.
- `perturbation_global_best_particle` (default: `True`): if `True`, when the swarm converges, a coordinate of the best position is perturbed at random, and the result is assigned to the worst particle. This allows the swarm to exit from a local maximum more easily.
- `boundary_conditions` (default: `"relocating"`): as in [Particle Swarm Optimization](#particle-swarm-optimization).

**Details.** The adaptation of `c1`, `c2` and `w` is based on Z.-H. Zhan et al., IEEE Transactions on Systems, Man, and Cybernetics, Part B (Cybernetics) 39, 6 (2009) https://ieeexplore.ieee.org/document/4812104 , without the fuzzy classification of the evolutionary state. The perturbation of the best position is described in the same article. The adaptation of the maximum speed follows X. Li et al., Neurocomputing 447, 64 (2021) https://doi.org/10.1016/j.neucom.2021.03.077 . Multiple swarms are not available.

### FST-PSO
`optimization_method = "FST-PSO"`

In Fuzzy Self-Tuning PSO, each particle has its own values of `w`, `c1`, `c2` and of the minimum and maximum speed. They change automatically at each iteration, following a set of fuzzy rules. Thus, the user does not have to choose them.

**Hyperparameters:**
- `boundary_conditions` (default: `"relocating"`): as in [Particle Swarm Optimization](#particle-swarm-optimization). The article cited below uses `"damping"`.
- `use_multiple_swarms`, `subswarm_size`, `subswarms_distribution`, `subswarm_regrouping`, `iterations_beween_subswarm_regrouping`: as in [Particle Swarm Optimization](#particle-swarm-optimization).

**Details.** The method is described in M. Nobile et al., Swarm and Evolutionary Computation 39, 70 (2018).

### Genetic Algorithm
`optimization_method = "Genetic Algorithm"`

The best `number_of_samples_per_iteration` positions found since the start of the run are the population. At each iteration, each new sample ("child") is generated from the population in three steps:
1. two "parents" are chosen: the best positions have a higher probability to be chosen;
2. the coordinates of the parents are combined (crossover);
3. some coordinates of the child are displaced at random (mutation).

`number_of_samples_per_iteration` must be at least 3.

**Hyperparameters:**
- `crossover_extension` (default: `0.5`): each coordinate of the child is drawn in an interval that extends beyond the coordinates of the parents, on each side, by `crossover_extension` times their distance. With `0.`, the children are always between their parents.
- `probability_of_mutation` (default: `1/number_of_dimensions`): probability of mutation of each coordinate of a child. With the default value, on average one coordinate of each child is mutated.
- `mutation_distribution_index` (default: `20.`): the larger it is, the smaller are the displacements due to the mutation. With the default value, their rms value is approximately 6% of the size of the search interval.

**Details.** The combination of these operators, for real parameters, is not described in a single article:
- each parent is the best of two random elements of the population (binary tournament). The selection of the parents and of the new population is the one of K. Deb et al., IEEE Transactions on Evolutionary Computation 6, 182 (2002) https://doi.org/10.1109/4235.996017 , here with only one function to optimize;
- the blend crossover (BLX-alpha, where alpha is `crossover_extension`) is described in L. J. Eshelman and J. D. Schaffer, Foundations of Genetic Algorithms 2, 187 (1993) https://doi.org/10.1016/B978-0-08-094832-4.50018-0 ;
- the polynomial mutation is described in K. Deb and D. Deb, International Journal of Artificial Intelligence and Soft Computing 4, 1 (2014) https://doi.org/10.1504/IJAISC.2014.059280 .

### CMA-ES
`optimization_method = "CMA-ES"`

In the Covariance Matrix Adaptation Evolution Strategy, the samples of each iteration are drawn from a Gaussian distribution. In 2D, the positions with the same probability form an ellipse. After each iteration, the best half of the samples is used to adapt the distribution:
1. the new mean is the weighted average of these samples, where the best ones have the largest weights;
2. the covariance matrix, i.e. the shape and the orientation of the ellipse, is stretched along the directions of the successful displacements;
3. the step size, i.e. the overall size of the distribution, increases if the mean keeps moving in similar directions, and decreases otherwise.

This method is suited to functions where the effects of the parameters are correlated. If the function has many separate local maxima, it can converge to one of them.

**Hyperparameters:**
- `initial_step_size` (default: `0.3`): standard deviation of the initial Gaussian distribution, normalized by the size of the search interval in each dimension.

**Details.** The method was introduced in N. Hansen and A. Ostermeier, Evolutionary Computation 9, 159 (2001) https://doi.org/10.1162/106365601750190398 . The implementation follows the formulas and the default coefficients of N. Hansen, The CMA Evolution Strategy: A Tutorial (2016) https://arxiv.org/abs/1604.00772 , without the optional negative weights.
- `number_of_samples_per_iteration` must be at least 4. The value recommended in the second reference is `4+int(3*log(number_of_dimensions))`; larger values make the search more global.
- The initial mean is random: in each dimension, it is between 20% and 80% of the search interval.
- The samples outside the search interval are drawn again.

### Bayesian Optimization
`optimization_method = "Bayesian Optimization"`

All the previous results are used to build a model of the function (surrogate model), which gives a predicted value and its uncertainty at each position. The next sample is the position with the largest expected improvement: near the best values found, or where the uncertainty is large.

**Hyperparameters:**
- `number_of_initial_random_samples` (default: `number_of_samples_per_iteration`): number of samples of the first iteration, whose positions are random. For example, with `number_of_initial_random_samples = 5`, `number_of_samples_per_iteration = 1` and `number_of_iterations = 30`, the function is evaluated 5+29 = 34 times. With more than one dimension, at least 5 are recommended.
- `use_Halton_sequence` (default: `True`): if `True`, the initial random samples are drawn with a scrambled Halton sequence. Otherwise, they are drawn from a uniform distribution.
- `length_scale` (default: `1.`): ideally, it should be of the order of the scale of variation of the function, normalized by the size of `search_interval`. It can be a number, or an array with a value for each dimension. It is the initial value: it is optimized each time that the model is updated.
- `length_scale_bounds` (default: `(1e-05,1e5)`): limits of `length_scale` during its optimization.
- `nu` (default: `1.5`): parameter of the Matérn kernel, related to its differentiability.
- `xi` (default: `0.`): with `0.`, the positions near the best values found are privileged. High values privilege the exploration of the search space.
- `number_of_tests` (default: `2000*number_of_dimensions`): number of random positions where the expected improvement is computed, before the local search described below.

**Details.**
- The model is a [Gaussian Process Regression](https://scikit-learn.org/stable/modules/generated/sklearn.gaussian_process.GaussianProcessRegressor.html) of `scikit-learn`, with a [Matérn kernel](https://scikit-learn.org/stable/modules/generated/sklearn.gaussian_process.kernels.Matern.html). `length_scale` is optimized by maximizing the log-marginal-likelihood. See [the documentation of the kernels](https://scikit-learn.org/stable/modules/gaussian_process.html#gp-kernels) (Example 1.7.2.1) to understand how a good choice of `length_scale` can improve the predictions.
- To find the maximum of the expected improvement, a gradient-based local search (L-BFGS-B) starts from the best of the `number_of_tests` random positions. For the maximization of acquisition functions, see J. Wilson et al., Advances in Neural Information Processing Systems 31 (2018) https://arxiv.org/abs/1805.10196 .
- When `number_of_samples_per_iteration` is larger than 1, the samples of an iteration are chosen one after the other with the Kriging Believer method, described in D. Ginsbourger et al., Computational Intelligence in Expensive Optimization Problems, 131 (2010) https://doi.org/10.1007/978-3-642-10701-6_6 : after choosing a sample, its function value is temporarily assumed equal to the prediction of the model. This avoids choosing samples too close to each other.
- With [discrete inputs](#discrete-inputs), the model uses the allowed values of the discrete parameters, as described in E. C. Garrido-Merchán and D. Hernández-Lobato, Neurocomputing 380, 20 (2020) https://doi.org/10.1016/j.neucom.2019.11.004 . The distance between two samples is computed with these values: for example, 100 is closer to 75 than to 200. If the allowed values have very different orders of magnitude, e.g. 1, 10, 100 and 1000, it can be better to use their exponents 0, 1, 2 and 3 as parameter, and compute the power of 10 in the function to optimize or in the namelist.
- With discrete inputs, after the initial random samples, the same sample is not chosen again until there are no other samples to choose. If [`reuse_results_of_identical_samples`](#identical-samples) is `False`, it can be chosen again, and the model uses the average of its function values. If the number of combinations is not larger than `number_of_tests`, the expected improvement is computed for all of them.

## Parameters of the input file
An input file imports the library with `from discoveri import createOptimizationRun`, creates an optimization run with the parameters described below, and launches it with `optimization_run.execute()`. Many parameters have a default value, thus they do not always have to be provided. At the end, the optimization run can also be saved in a `pickle` file.

### General parameters
- `optimization_method` (string, required): one of the [optimization methods](#optimization-methods).
- `search_interval` (list of `[minimum,maximum]`, required): limits of the search space, with one interval for each dimension.
- `number_of_samples_per_iteration` (integer, required): number of samples of each iteration, i.e. evaluations of `f(X)` at different positions.
- `number_of_iterations` (integer, required): number of iterations. For Grid Search it can be omitted.
- `discrete_inputs_and_allowed_values` (dictionary, default: `None`): parameters that are not real numbers. See [Discrete inputs](#discrete-inputs).
- `input_parameters_names` (list of strings, default: `[]`): names of the parameters, used in the output files. They are necessary to launch simulations.
- `number_of_dimensions` (integer, default: length of `search_interval`): number of parameters to optimize.
- `random_seed` (integer, default: `None`): seed of the random number generators: two runs with the same parameters and the same `random_seed` explore the same positions. By default, each run is different.
- `starting_directory` (string, default: present folder): folder where the results are written. It is created if it does not exist.
- `restart_from`, `restart_iteration` (string, integer, default: `None`): see [Restart from a previous optimization run](#restart-from-a-previous-optimization-run).

### Function to optimize
Provide one of these two functions. The result must be a real number. If it is `nan`, `inf` or `-inf`, the evaluation is considered [failed](#failed-simulations).

- `test_function`: Python function of the position `X`.
- `simulation_postprocessing_function`: function without arguments, called inside the folder of each simulation when it ends. It reads the results and returns the value to maximize, e.g. the average energy of the particles.
- `cases_for_each_sample`: optional, if more than one simulation is necessary to compute `f(X)`. See [Several simulations for each sample](#several-simulations-for-each-sample).
- `reuse_results_of_identical_samples`: optional, to avoid evaluating the function twice at the same position. See [Identical samples](#identical-samples).
- `use_test_function`: optional: `True` to use `test_function`, `False` to use `simulation_postprocessing_function`. By default, it is deduced from the function that is provided.

### Simulations
These parameters are necessary only to launch simulations. A step-by-step example is in the [tutorial on the simulations](examples/tutorials/07_launch_simulations.ipynb), which does not need a cluster. For a cluster, see the [tutorial with Particle in Cell simulations](examples/tutorials/advanced_optimization_of_PIC_simulations/README.md).

For each sample, ``:Discoveri`` creates a folder `Config_id_...`, and copies the files of the simulation there. In the copy of the namelist, after the line that contains `# Configuration to simulate`, it adds a dictionary with the names of the parameters and their values:
```python
configuration = { 'x':3.2, 'y':14.5 }
```
The namelist must be a Python file that uses this dictionary. If your simulation code does not use a Python input file, the tutorial explains how to do it.

- `path_input_namelist`: path of the namelist, or template, to copy.
- `name_input_namelist`: name of its copy in the folders of the simulations.
- `path_submission_script`: path of the script that launches a simulation, or submits it to the job scheduler.
- `path_second_submission_script`: path of a second script to copy, if needed.
- `path_executable`: path of the executable to copy, if needed.
- `command_to_launch_jobs`: command that launches a simulation, from inside its folder, e.g. `sbatch submission_script.sh` with SLURM. The script must load all the required libraries, and have the permission to be executed.
- `name_log_file_simulations`: name of the log file written by a simulation. It must be the same used in the submission script.
- `word_marking_end_of_simulation_in_log_file`: text that appears in the log file only when the simulation has ended.
- `time_to_wait_for_iteration_results` (default: `1.`): time in seconds between two checks of the running simulations. Each simulation that has ended is postprocessed. The next iteration starts when all of them have ended.
- `maximum_number_of_simulations_in_parallel` (default: `None` (no limit)): maximum number of simulations running, or waiting in the queue, at the same time. The others are launched one by one, each time a simulation ends. For example, with a limit of 4 and a submission script that asks for 24 CPUs, at most 96 CPUs are used. The positions explored do not depend on this limit.
- `home_directory`: not used, kept for the old input files.

The folder of the best simulation found until now is written in the file `best_sample.csv` (see [Output files](#output-files)). For example, if ``Smilei`` is used, this simulation can be opened from the folder of the optimization run with:
```python
best_sample = pandas.read_csv("best_sample.csv").iloc[0]
S           = happi.Open(best_sample["folder"])
```

### Deleting the large files
The simulations of an optimization can occupy much space on the disk, although often only the best ones are needed at the end. The large files of the others can be deleted while the optimization runs:
```python
files_to_delete_after_postprocessing        = ["*.h5"]
number_of_best_samples_kept_with_all_files  = 3
number_of_worst_samples_kept_with_all_files = 2
```
After the postprocessing of each sample, only the 3 best and the 2 worst samples found until then keep their `.h5` files. **The deleted files cannot be recovered**: ensure that the postprocessing function already computes all the quantities that you need.

- `files_to_delete_after_postprocessing` (default: `None`, i.e. no file is deleted): list of the names of the files to delete in the folders of the simulations. `*` replaces any text. For the files in a subfolder, write e.g. `"checkpoints/*.h5"`.
- `number_of_best_samples_kept_with_all_files` (default: `1`): number of samples with the highest function values that keep all their files.
- `number_of_worst_samples_kept_with_all_files` (default: `0`): number of samples with the lowest function values that keep all their files, e.g. to compare them with the best ones.

The namelist, the log file and the file with the errors are never deleted. The failed simulations keep all their files, to look for the reason of the failure, and are not counted among the worst ones. After a restart, the samples of the previous run are considered too, but their files are never deleted. With [several simulations for each sample](#several-simulations-for-each-sample), all the simulations of a sample keep, or lose, their files together.

### Several simulations for each sample
Sometimes one simulation is not enough to compute `f(X)`. For example, to find the plasma density and the laser energy that reproduce an experiment, a sample can be a scan of the laser focal position, to compare with the measured trend. In this case, each sample has several **cases**, i.e. simulations with the same `X`, but with different values of other parameters. A step-by-step example, with a Python function, is in the [tutorial on several simulations for each sample](examples/tutorials/08_several_simulations_for_each_sample.ipynb). The parameters to use are:

- `cases_for_each_sample`: list of dictionaries, one for each case, with the same parameters. For example, `[{"focus_position":-1.},{"focus_position":0.},{"focus_position":1.}]`.
- `case_postprocessing_function`: function without arguments, called inside the folder of each case when its simulation ends. It returns the result of the case: a number, or a list, array etc. with several numbers.
- `postprocessing_function_combining_multiple_cases`: function that receives the list of the results, in the order of `cases_for_each_sample`, and returns the value of `f(X)` to maximize. It is called inside the folder of the sample.

`simulation_postprocessing_function` is not used. For example, to reproduce a trend measured in an experiment:
```python
def case_postprocessing_function():
    return np.loadtxt("beam_energy.txt")

def compare_with_experiment(results):
    difference = np.array(results)-measured_energies
    return -np.mean(difference**2)
```
The minus sign is necessary because ``:Discoveri`` searches for a maximum.

In the namelist, the dictionary `configuration` contains the parameters of `X` and those of the case:
```python
configuration = { 'density':3.2, 'focus_position':-1.0 }
```

The folder of a sample, e.g. `Config_id_0000012`, contains a folder for each case: `case_1`, `case_2` etc. In `optimization_history.csv` there is one row for each sample. `maximum_number_of_simulations_in_parallel` is the number of cases that run at the same time.

If a case fails, only its simulation can be launched again, in a new folder, e.g. `case_2_attempt_2`. If it still fails, the entire sample is considered failed, and its cases that are not launched yet are skipped.

The cases can also be used with a `test_function`. It is called once for each case, with two arguments: the position `X` and the dictionary of the case. In this case, `case_postprocessing_function` is not necessary.

### Discrete inputs
By default, the parameters are real numbers. Some of them can instead be discrete, i.e. have only some allowed values: for example, the number of laser pulses, or the focal length of a lens chosen from a catalogue. The other parameters remain real numbers. A step-by-step example is in the [tutorial on discrete parameters](examples/tutorials/10_discrete_parameters.ipynb). The parameters to use are, for example:
```python
input_parameters_names             = ["number_of_pulses","focal_length_mm","plasma_density"]
search_interval                    = [[1,8],[50,200],[1.e18,5.e18]]
discrete_inputs_and_allowed_values = {"number_of_pulses":range(1,9),
                                      "focal_length_mm" :[50,75,100,200]}
```
Note that `range(1,9)` contains the integers from 1 to 8.

- `discrete_inputs_and_allowed_values` (default: `None`): dictionary with the names of the discrete parameters and the list of their allowed values. The values must be numbers inside the `search_interval`, also negative, in any order.

In `f(X)`, in the namelists and in the output files, a discrete parameter always has one of its allowed values. If they are written as integers, they are integers in the namelists, thus they can be used e.g. in `range`. For a `test_function`, instead, `X` is an array of real numbers: if necessary, convert them with `int`.

**How it works.** The optimizers work with real numbers. The `search_interval` of a discrete parameter is divided in equal parts, one for each allowed value, and all the numbers of a part give the same value. For example, with the four focal lengths above, the numbers from 50 to 87.5 give 50 mm, those from 87.5 to 125 give 75 mm. In this way, all the values have the same probability in a random search, also if their distances are different. This method needs an order between the values: it is not suited to categories, e.g. the type of a gas.

If all the parameters are discrete, the same sample is often chosen several times: its result is [reused](#identical-samples). If all the combinations of the parameters have been evaluated, the optimization stops, also before `number_of_iterations`. If the number of combinations is small, evaluate all of them with [Grid Search](#grid-search), using the number of allowed values in `samples_per_dimension`.

The arrays in `optimizer_history.npz`, e.g. `velocity` or `mean`, and `max_speed` refer to the real numbers used by the optimizer.

### Identical samples
Sometimes an optimizer chooses a position where the function was already evaluated, e.g. at the boundary of the search interval. By default, ``:Discoveri`` does not evaluate the function again, and no simulation is launched: the sample receives the result of the previous one. The positions must be exactly the same. After a restart, the results of the previous run are reused too.

In `optimization_history.csv`, the sample has its own row. Its `status` is `reused` and, if simulations are used, `folder` is the folder of the original simulation. If two samples of the same iteration are identical, only one simulation is launched. The result of a failed simulation is not reused: the simulation is launched again.

- `reuse_results_of_identical_samples` (default: `True`, but `False` for `"User-Defined Samples"`): if `False`, all the samples are evaluated. Use `False` if the result can be different when the same position is evaluated again, e.g. because of random numbers, and you want to measure these fluctuations. With `"User-Defined Samples"`, a position repeated by the user is evaluated each time, unless this parameter is `True`.

### Failed simulations
A simulation is considered failed if:
- the command to launch it returns an error;
- a text that marks an error appears in its log file, or in a separate file;
- the postprocessing function stops with an error, or its result is `nan` or infinite;
- it lasts longer than a given time.

By default, a warning is printed and the optimization run continues. The folder of the failed simulation is kept. In `optimization_history.csv`, its `status` is `failed` and its function value is `nan`.

**Effect on the optimizer.** At the end of the iteration, a failed simulation has the worst function value found until then, so that the optimizer moves away from its position. In Bayesian Optimization, it has instead the average of the function values found until then: a very low value would distort the surrogate model. A failed simulation is never the best one. Grid Search, Random Search and User-Defined Samples are not affected.

- `word_marking_error_in_log_file` (default: `None`): text that appears only when a simulation fails. It is searched in the log file of the simulation.
- `name_error_file_simulations` (default: `None`): name of the file where `word_marking_error_in_log_file` is searched, if the errors are not written in the log file, e.g. with `#SBATCH --error=...` in SLURM.
- `maximum_duration_of_simulation_before_failed_label` (default: `None` (no limit)): maximum duration of a simulation, in seconds. It is measured from the creation of the log file, thus the time spent in the queue of a cluster is not included. The job is not killed by ``:Discoveri``. Without this limit, if a simulation stops without writing any message, the optimization run waits forever.
- `number_of_new_attempts_for_failed_simulation` (default: `0`): number of times that a failed simulation is launched again, each time in a new folder, e.g. `Config_id_0000012_attempt_2`. It is useful if the failures are due to the computer or the cluster, and not to the values of the parameters, especially with Bayesian Optimization.
- `stop_if_a_simulation_fails` (default: `False`): if `True`, the optimization run stops at the first failed simulation, after the new attempts.

The optimization run always stops if all the simulations of an iteration fail, because there is probably an error in the input files. If an iteration has less than 5 simulations, it stops after 5 consecutive failures. It also stops if all the simulations of the first iteration fail and the method needs their results.

These rules are also used with `test_function`, if its result is `nan` or infinite. If `test_function` stops with an error, the optimization run stops too.

### Output on the screen and in the files
- `print_output` (default: `True`): if `False`, only the warnings and the errors are printed. The files with the results are always written. It is useful when a script launches many optimization runs, e.g. to compute an average.
- `iterations_between_prints` (default: `1`): number of iterations between two prints. In a printed iteration, each function value is printed as soon as it is available, and the best sample at the end. The last iteration is always printed.
- `print_samples_coordinates` (default: `False`): if `True`, the position of each sample is printed too.
- `iterations_between_outputs` (default: `1`): number of iterations between two dumps of `optimizer_history.npz`, which is necessary to restart from a given iteration. The results in `optimization_history.csv` are always written as soon as they are available.

## Output files

The results of an optimization run are written in `starting_directory`:
- `optimization_history.csv`: a row for each evaluation of `f(X)`, added as soon as its result is available. The columns are:
  - `configuration`: identification number of the evaluation. If simulations are used, their folder has the same number, e.g. `Config_id_0000012`. The folder of a new attempt has also its number, e.g. `Config_id_0000012_attempt_2`;
  - `iteration`: iteration number, starting from 1;
  - `sample`: index of the sample in the iteration, starting from 0;
  - a column for each element of `X`, with the names in `input_parameters_names`;
  - `function_value`: the value of `f(X)`;
  - `status`: `finished`, `reused` (see [Identical samples](#identical-samples)) or `failed` (see [Failed simulations](#failed-simulations));
  - `time_s`: time in seconds from the start of the optimization run;
  - `folder`: only if simulations are used, folder with the results of the sample, e.g. `Config_id_0000012`. If the result is reused, it is the folder of the original simulation. If a failed simulation was launched again, it is the folder of the last attempt. The path is relative to the folder of the optimization run, thus it remains valid if this folder is copied to another computer.
- `best_sample.csv`: the row of `optimization_history.csv` with the best sample found until now, updated each time that a better one is found.
- `optimizer_history.npz`: it contains arrays, whose first dimension is the iteration. The arrays whose name begins with `restart_` are used only to [restart](#restart-from-a-previous-optimization-run) from this optimization run. The others are saved only by the variants of Particle Swarm Optimization and by `"CMA-ES"`. For the variants of Particle Swarm Optimization, the second dimension (if present) is the particle, and the arrays are: `velocity`, `subswarm_index` (with multiple swarms), and the hyperparameters adapted by `"Adaptive Particle Swarm Optimization"` (`evolutionary_factor_f`, `w`, `c1`, `c2`, `mu`) and `"FST-PSO"` (`Phi`, `delta`, `w`, `c1`, `c2`, `L`, `U`). For `"CMA-ES"`, the arrays describe the Gaussian distribution used to draw the samples of each iteration: `mean`, `step_size` (normalized by the size of the search interval) and `covariance_matrix` (which already includes the step size). The mean and the covariance matrix have the units of the elements of `X`.

These files can be read respectively with `pandas.read_csv` and `numpy.load`. The numbers in the `.csv` file have all their digits.
An optimization run with simulations cannot be started in a folder that already contains an `optimization_history.csv`.

## Restart from a previous optimization run

An optimization run can restart from any completed iteration of a previous one, e.g. because it was interrupted, or to change some parameters. The restart is a new optimization run in a new folder: the previous one is not modified. A step-by-step example is in the [tutorial on the restart](examples/tutorials/09_restart.ipynb).

In the input file of the new run, use the same parameters of the previous one, except those to change, and add:
- `restart_from`(string): folder of the previous optimization run.
- `restart_iteration`(integer, optional): the last iteration of the previous run to use. By default, it is the last one that was completed. The results of an iteration that was not completed are never used.

For example, the following run uses the first 12 iterations of `run_1`, then continues in `run_2` from iteration 13 to iteration 30, with a smaller search interval and a smaller inertia weight:
```python
optimization_run = createOptimizationRun(
    starting_directory   = "run_2",
    restart_from         = "run_1",
    restart_iteration    = 12,
    number_of_iterations = 30,
    search_interval      = [[2.,6.],[3.,8.]],
    w                    = 0.4,
    ... # the other parameters do not change
    )
```
If no parameter changes, the results are the same of an optimization run without interruption (for a function `f(X)` that always returns the same value at the same position).

The parameters that can change are:
- `number_of_iterations`: it includes the iterations of the previous run.
- `search_interval`: the previous samples outside the new search interval are not used to find the best sample. In the variants of Particle Swarm Optimization, the particles outside the new search interval are moved to its boundary. The surrogate model of `"Bayesian Optimization"` still uses all the samples.
- `discrete_inputs_and_allowed_values`: new allowed values can be added, but the values already explored cannot be removed. The names of the discrete parameters cannot change.
- the hyperparameters of the optimizer, except `use_multiple_swarms` and `subswarm_size`. A warning is printed if a hyperparameter has an effect only at the start of an optimization.
- `random_seed`: a different value gives a different continuation. If it is omitted or unchanged, the sequence of random numbers of the previous run continues.
- `number_of_samples_per_iteration`: only for `"Random Search"`, `"Bayesian Optimization"`, `"Genetic Algorithm"` and `"CMA-ES"`.

The `optimization_method` and the `input_parameters_names` cannot change. For `"Grid Search"` and `"User-Defined Samples"`, the positions cannot change: the restart only evaluates the remaining ones.

**Important**: also the function `f(X)` must be the same. If simulations are used, this includes the parameters of the namelist that are not optimized, e.g. the resolution: ``:Discoveri`` cannot check it, and the new results would not be comparable with the previous ones.

The new folder contains the results of all the iterations, including the previous ones. If simulations are used, the folders of the previous ones are not copied: the column `folder` of `optimization_history.csv` contains their path in the previous run, e.g. `../run_1/Config_id_0000012`. Thus, do not delete the previous run. To copy the results to another computer, copy both runs, keeping their relative position.

## Postprocessing scripts
In the folder `postprocessing_scripts` several scripts are available to have an insight on the optimization run(s) made with ``:Discoveri``:
- `readAndPlotOptimizationHistory.py`: Probably the first script that should be used to have an overview of an optimization run. This script must be used inside the folder of the optimization run to analyse. The script tells the best position `X` found by the run, the corresponding value of the function `f(X)` and the corresponding id of the function evaluation. This is particularly useful if you want to postprocess in detail the outputs in the simulation folder with this id.
  The script also plots the evolution of the best function value found during the optimization run, by all the optimizer, by each sample, as function the time needed to perform the iterations, or of the number of iterations, all in different figures. In case the `number_of_dimensions` is equal to 1 or 2, additional visualizations will be plotted.
- `extractAllData.py`: to be used in a folder containing the folders of one or more optimization runs. The script extracts all the data (positions `X` and function values `f(X)`) explored during the optimization, stores them in a unique `pandas.DataFrame`, saves it in the file `data_optimizations.csv` and plots the `seaborn.pairplot` of these data. Having all the data in a single `DataFrame` is particularly useful if one wants to use machine learning techniques to create a surrogate model of `f(X)`.
- `compareOptimizationHistories.py`: to be used in a folder containing the folders of two or more optimization runs. The script will plot the convergence plot of the optimization runs in the folder where it was called. The average best function value and the standard deviation of the best function values found by the runs will be plotted. This is useful to compare different sets of runs, e.g. performed with a different optimizer, because multiple runs are necessary to study the statistical behavior of the different optimizers for a given problem.
- `readAndPlotAdaptiveParticleSwarmOptimizationHistoryHyperparameters.py`: to be used inside the folder of an optimization run performed with `"Adaptive Particle Swarm Optimization"`. The script plots the evolution of the hyperparameters (inertia weight, evolutionary factor, acceleration coefficients) that are computed and tuned automatically by this optimizer at each iteration.
- `readAndPlotFSTPSOHistoryHyperparameters.py`: to be used inside the folder of an optimization run performed with `"FST-PSO"`. The script plots the evolution of the hyperparameters (inertia weight, acceleration coefficients, minimum and maximum absolute value for velocity) as well as the parameters delta and Phi that are computed by this optimizer at each iteration.
- `convertOldOutputFiles.py`: to be used inside the folder of an optimization run performed with an old version of ``:Discoveri``, which used `.npy` output files. The script writes the same data in `optimization_history.csv` and `optimizer_history.npz`, to use the other scripts.

## Developer guide
The [developer guide](doc/developer_guide.md) explains the main classes of the code, and how to add a new optimizer.

## Automatic tests
The tests in the folder `tests` are launched automatically by GitHub at each push and for each pull request, as defined in `.github/workflows/tests.yml`.
They can also be launched with the command `python3 -m pytest tests` from the ``Discoveri`` folder. They need the library `pytest`, which is installed with `python3 -m pip install -e ".[tests]"`, and do not need ``Smilei``.

## Contributors
Francesco Massimo (LPGP, CNRS, Université Paris Saclay) started the repository,
which benefitted from contributions from Paul Kigaya (University of Michigan).
