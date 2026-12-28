[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.10139399.svg)](https://doi.org/10.5281/zenodo.10139399)

## ``:Discoveri``: Data-driven Investigation through Simulations on Clusters for the Optimization of the physical Variables' Effects in Regimes of Interest

### About ``:Discoveri``

``:Discoveri`` is a Python code to optimize/maximize a function with derivative-free methods. This function can be a `numpy` function or the result of a postprocessing function of simulations on a cluster. In both cases the user can define the function to optimize. In the latter case, ``:Discoveri`` prepares and launches automatically the simulations that sample the function to optimize. At the moment, the following optimization methods are implemented: `"Grid Search"`, `"Random Search"`,`"Bayesian Optimization"`, `"Particle Swarm Optimization"` (and its variants called `"Adaptive Particle Swarm Optimization"`, `"FST-PSO"`), `"Genetic Algorithm"`, `"CMA-ES"`.

### Installation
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

### Automatic tests
The tests in the folder `tests` are launched automatically by GitHub at each push and for each pull request, as defined in `.github/workflows/tests.yml`.
They can also be launched with the command `python3 -m pytest tests` from the ``Discoveri`` folder. They need the library `pytest`, which is installed with `python3 -m pip install -e ".[tests]"`, and do not need ``Smilei``.

### Contributors
Francesco Massimo (LPGP, CNRS, Université Paris Saclay) started the repository, 
which benefitted from contributions from Paul Kigaya (University of Michigan).

### Basic concepts and terminology used in ``:Discoveri``

``Discoveri`` optimizes/maximizes the result of `f(X)`, where `f` is a real-valued function of an array `X` called position, with `number_of_dimensions` dimensions. The elements of `X` can vary continuously in the real numbers space. The whole search space from which `X` is drawn is called `search_interval`.

``Discoveri`` uses derivative-free (also called black-box) optimization methods, used to optimize a function `f` that is costly to evaluate and/or unknown. 
If the gradients of this function are known, probably there are more efficient methods to optimize it.

Once an optimization run of ``Discoveri`` is launched, at each of the `number_of_iterations` iterations the code will perform `number_of_samples_per_iteration` evaluations of the function specified by the user, where each sample is characterized by a different array `X`. If the function is a `numpy` function `f`, these evaluations will simply compute the value of `f(X)`. If the function is a function `f` that computes the result of postprocessing of a simulation, the code will automatically launch the required simulations, wait for their results and postprocess them. Each simulation will have `num_dimension` varying physical quantities stored in its own array `X`.

### Input file for ``:Discoveri``

An input file for ``:Discoveri`` needs to import the library with `from discoveri import createOptimizationRun`, and set the general optimization parameters, e.g. `number_of_iterations`, the `search_interval`, etc. If you use ``:Discoveri`` to optimize the result of simulations, you will need to provide the paths of your executable, the command to launch jobs on your cluster etc., i.e. all the information needed to prepare, launch and postprocess the simulation jobs.

Afterwards, an `optimizationRun` object is initialized. The method `execute()` of this object will perform the optimization. Optionally, at the end of the run you can easily dump all the optimization run data in a `pickle` file.

If you are new to ``:Discoveri``, start from the tutorials (Jupyter notebooks) in the folder `examples/tutorials`. See the [index of the tutorials](examples/tutorials/README.md).
See the `examples` folder for other examples of optimizations using ``:Discoveri``.

The next two subsections will detail the parameters that can be provided to the initializer of the `optimizationRun`. Many of these parameters, e.g. the hyperparameters of the various optimization methods, have also default values, thus they don't always have to be provided.


#### General optimization parameters

- `optimization_method`(string): the derivative-free optimization techniques that will try to maximise `f(X)`.
At the moment the available options are:
  - `"Grid Search"`
  - `"Random Search"`
  - `"User-Defined Samples"`
  - `"Bayesian Optimization"`
  - `"Particle Swarm Optimization"`
  - `"Adaptive Particle Swarm Optimization"`
  - `"FST-PSO"`
  - `"Genetic Algorithm"`
  - `"CMA-ES"`
- `number_of_iterations`(integer): the number of iterations of the optimization process. For a `"Grid Search"` it can be omitted, since it is fixed by `samples_per_dimension` and `number_of_samples_per_iteration`.
- `number_of_samples_per_iteration`(integer): the number of samples chosen/drawn at each iteration, each evaluating `f(X)` at a different sample `X`.
- `number_of_dimensions` (integer, optional): number of dimensions of the parameter space where the maximum of `f(X)` is searched. By default it is the number of intervals in `search_interval`.
- `search_interval`(list of `number_of_dimensions` lists of 2 elements): in this list, the inferior and superior boundaries of the parameter space to explore (where the different `X` will always belong). The boundaries for each dimension of the explored parameter space must be provided. 
- `iterations_between_outputs`(integer, default 1): number of iterations between the dumps of the file `optimizer_history.npz`, which is necessary to restart from a given iteration. The results in `optimization_history.csv` are always written as soon as they are available.
- `iterations_between_prints`(integer, default 1): number of iterations between the messages printed at screen. In a printed iteration, the function value of each sample is printed as soon as it is available. At the end of the iteration, the best case found since the start of the run is printed. The last iteration is always printed.
- `print_samples_coordinates`(default `False`): if `True`, also the position `X` of each sample is printed in the printed iterations.
- `print_output`(default `True`): if `False`, no message is printed at screen, except the warnings and the errors. The files with the results are always written. It is useful when many optimization runs are launched by the same script, e.g. to compute an average.

- `random_seed`(integer, optional): seed of the random number generators. Two optimization runs with the same parameters and the same `random_seed` explore the same positions. By default, each run is different.

#### Function to optimize

- `use_test_function` (optional, by default deduced from the function that is provided): if `True`, the function `f(X)` to optimize, i.e. maximize, will be `test_function`. Otherwise, it will be `simulation_postprocessing_function`.
In both cases, the users must ensure that the function does not return `nan`,`-inf`,`inf`, and that a real result is always obtained.
- `test_function`: a real-valued `numpy` function of the position `X`.
- `simulation_postprocessing_function`: a real-valued function that returns the result of a postprocessing (defined by the users) of a simulation, e.g. the average energy of tracked particles of a Smilei simulation. ``:Discoveri`` will prepare the simulation directories, launch the simulations corresponding to the sampled `X` positions and postprocess the results. The users must ensure that the namelist of the used code can be modified to use the parameters in `X` as inputs. For more details, see the next section and the examples folder. 

#### Job preparation and management  in a cluster 
A step-by-step example that does not need a cluster is in the [tutorial on the simulations](examples/tutorials/07_launch_simulations.ipynb).

The users must ensure that these parameters are coherent. e.g. the template job submission script must set the correct name for the simulation log files, etc.
- `input_parameters_names` (list of `number_of_dimensions` strings): important to modify the namelist to launch simulations. Currently, ``:Discoveri`` assumes that a Python namelist is used by the code, where after a line containing `# Configuration to simulate` a line defining a dictionary `configuration` will be added by ``:Discoveri``, containing the names of the parameters to explore and their values. The namelist of the code must be prepared in order to use this dictionary.
- `starting_directory`(string):                    
- `home_directory`(string):
- `path_executable`(string): the path of the executable.
- `path_input_namelist`(string): the name of the namelist template to launch simulations. This template will be copied and modified by ``:Discoveri`` in each simulation folder to include the dictionary with the `input_parameters_names` and the elements of `X`.
- `path_submission_script`(string): path of the submission script for the job manager system where the simulations will be launched. 
- `path_second_submission_script`(string): path of the second submission script for the job manager system where the simulations will be launched (f needed).
- `name_input_namelist`(string): name of the file for the input namelist.
- `command_to_launch_jobs` (string): the command used to launch jobs in the job managing system where the simulations will be launched, e.g. `sbatch submission_scipt.sh` for SLURM. The users must ensure that all the required libraries are charged in the submission script and that this file has all the permissions to be used.
- `name_log_file_simulations` (string): name of the log file produced by the simulations.
- `word_marking_end_of_simulation_in_log_file`(string): a word that if present in the `name_log_file_simulations` of a simulation will tell ``:Discoveri`` that the simulation has ended and can be postprocessed.
- `time_to_wait_for_iteration_results` (float): after launching `number_of_samples_per_iteration` simulations at each iteration, ``:Discoveri`` will wait this time in seconds to check if at least one simulation has ended. The simulations that have ended are postprocessed, evaluating the corresponding `f(X)`. If some simulations are still running, ``:Discoveri`` will wait again the same amount of time and check again. This process continues until all the `number_of_samples_per_iteration` simulations have ended and the next iteration can start after all of them are postprocessed. 
- `maximum_number_of_simulations_in_parallel` (integer, default value: `None`, i.e. no limit): maximum number of simulations running (or waiting in the queue of the cluster) at the same time. If it is smaller than `number_of_samples_per_iteration`, the other simulations of the iteration are launched one by one, each time a simulation ends. This is useful to leave a part of a cluster free: for example, with a limit of 4 and a submission script that asks for 24 CPUs, at most 96 CPUs are used. The positions explored by the optimizer do not depend on this limit. It has no effect with a test function, which is evaluated for one sample at a time.


The best simulation found until now can always be found through the symbolic link `best_configuration`, in the folder of the optimization run. For example, if ``Smilei`` is used, it can be opened with `happi.Open("best_configuration")`.

### Output files

The results of an optimization run are written in `starting_directory`:
- `optimization_history.csv`: a row for each evaluation of `f(X)`, added as soon as its result is available. The columns are:
  - `configuration`: identification number of the evaluation. If simulations are used, their folder has the same number, e.g. `Config_id_0000012`;
  - `iteration`: iteration number, starting from 1;
  - `sample`: index of the sample in the iteration, starting from 0;
  - a column for each element of `X`, with the names in `input_parameters_names`;
  - `function_value`: the value of `f(X)`;
  - `status`: `finished` if the evaluation is completed;
  - `time_s`: time in seconds from the start of the optimization run.
- `optimizer_history.npz`: it contains arrays, whose first dimension is the iteration. The arrays whose name begins with `restart_` are used only to [restart](#restart-from-a-previous-optimization-run) from this optimization run. The others are saved only by the variants of Particle Swarm Optimization and by `"CMA-ES"`. For the variants of Particle Swarm Optimization, the second dimension (if present) is the particle, and the arrays are: `velocity`, `subswarm_index` (with multiple swarms), and the hyperparameters adapted by `"Adaptive Particle Swarm Optimization"` (`evolutionary_factor_f`, `w`, `c1`, `c2`, `mu`) and `"FST-PSO"` (`Phi`, `delta`, `w`, `c1`, `c2`, `L`, `U`). For `"CMA-ES"`, the arrays describe the Gaussian distribution used to draw the samples of each iteration: `mean`, `step_size` (normalized by the size of the search interval) and `covariance_matrix` (which already includes the step size). The mean and the covariance matrix have the units of the elements of `X`.

These files can be read respectively with `pandas.read_csv` and `numpy.load`. The numbers in the `.csv` file have all their digits.
An optimization run with simulations cannot be started in a folder that already contains an `optimization_history.csv`.

### Restart from a previous optimization run

An optimization run can restart from any completed iteration of a previous one, e.g. because it was interrupted, or to change some parameters. The restart is a new optimization run in a new folder: the previous one is not modified. A step-by-step example is in the [tutorial on the restart](examples/tutorials/06_restart.ipynb).

In the input file of the new run, use the same parameters of the previous one, except those to change, and add:
- `restart_from`(string): folder of the previous optimization run.
- `restart_iteration`(integer, optional): the last iteration of the previous run to use. By default, it is the last one that was completed. The results of an iteration that was not completed are never used.

For example, the following run uses the first 12 iterations of `run_1`, then continues in `run_2` from iteration 13 to iteration 30, with a smaller search interval and a smaller inertia weight:
```python
optimization_run = createOptimizationRun(starting_directory   = "run_2",
                                         restart_from         = "run_1",
                                         restart_iteration    = 12,
                                         number_of_iterations = 30,
                                         search_interval      = [[2.,6.],[3.,8.]],
                                         w                    = 0.4,
                                         ... ) # the other parameters are the same of run_1
```
If no parameter changes, the results are the same of an optimization run without interruption (for a function `f(X)` that always returns the same value at the same position).

The parameters that can change are:
- `number_of_iterations`: it includes the iterations of the previous run.
- `search_interval`: the previous samples outside the new search interval are not used to find the best case. In the variants of Particle Swarm Optimization, the particles outside the new search interval are moved to its boundary. The surrogate model of `"Bayesian Optimization"` still uses all the samples.
- the hyperparameters of the optimizer, except `use_multiple_swarms` and `subswarm_size`. A warning is printed if a hyperparameter has an effect only at the start of an optimization.
- `random_seed`: a different value gives a different continuation. If it is omitted or unchanged, the sequence of random numbers of the previous run continues.
- `number_of_samples_per_iteration`: only for `"Random Search"`, `"Bayesian Optimization"`, `"Genetic Algorithm"` and `"CMA-ES"`.

The `optimization_method` and the `input_parameters_names` cannot change. For `"Grid Search"` and `"User-Defined Samples"`, the positions cannot change: the restart only evaluates the remaining ones.

**Important**: also the function `f(X)` must be the same. If simulations are used, this includes the parameters of the namelist that are not optimized, e.g. the resolution: ``:Discoveri`` cannot check it, and the new results would not be comparable with the previous ones.

The new folder contains the results of all the iterations, including the previous ones. If simulations are used, the folders of the previous ones are symbolic links to the original folders, which must not be deleted.

### Available optimization methods and their hyperparameters
Following are the optimization techniques currently supported by ``:Discoveri``, as well as their hyperparameters.
An error is raised if a hyperparameter that is not used by the chosen optimization technique is provided.

If you want to sample `f(X)` without optimizing it, use `"User-Defined Samples"` for a list of chosen positions, `"Grid Search"` for a regular grid, or `"Random Search"` for positions distributed in the whole search space.

The optimization techniques can be divided in three groups:
- **baselines** (`"Grid Search"`, `"Random Search"`): the previous results are not used to choose the next positions;
- **evolutionary computation**: at each iteration a group of positions is evaluated, and the best results are used to choose the next ones. These methods are often simply called evolutionary algorithms. The main difference between them is what passes from one iteration to the next:
  - `"Particle Swarm Optimization"`, `"Adaptive Particle Swarm Optimization"`, `"FST-PSO"`: a group of particles, which move in the search space and remember the best positions that they have visited. They are also called swarm intelligence methods;
  - `"Genetic Algorithm"`: the best positions, which are combined to obtain the new ones;
  - `"CMA-ES"`: only a probability distribution, from which all the new positions are drawn;
- **methods with a surrogate model** (`"Bayesian Optimization"`): the next positions are chosen with a model of the function, built with all the previous results.

The hyperparameters of each technique are described below.

- `"Grid Search"`: the arrays `X` of the `number_of_samples_per_iteration` samples are evenly distributed in each dimension `idim` between `search_interval[idim][0]` and `search_interval[idim][1]`, with `samples_per_dimension[idim]` samples.
Optimizer hyperparameters:
  - `samples_per_dimension` a list of `number_of_dimensions` integers, whose product must be equal to the product of `number_of_samples_per_iteration` and `number_of_iterations`.
  
- `"User-Defined Samples"`: `f(X)` is evaluated at the positions provided by the user, without optimizing it. This is useful to launch selected simulations, or to repeat the same position several times to measure the noise of the results.
`search_interval` and `number_of_iterations` can be omitted. By default, all the positions are evaluated in one iteration, i.e. all the simulations are launched together. If `number_of_samples_per_iteration` is provided, the positions are evaluated in groups of that size, in the given order; the last group can be smaller.
Hyperparameter:
  - `positions`: list or `numpy` array with one row for each sample, containing the values of its `number_of_dimensions` parameters. For example, `positions = [[2.,13.],[2.5,14.],[3.,12.5]]` defines three samples of two parameters.

- `"Random Search"`: in this optimization method, the array `X` for each sample of each iteration is generated pseudo-randomly, with a uniform distribution within the `search_interval`. 
Optimizer hyperparameter:
  - `use_Halton_sequence` (default value = `True`): if `True`, a scrambled Halton sequence (https://en.wikipedia.org/wiki/Halton_sequence) is used to draw the samples. Otherwise, they are drawn using `numpy.random.uniform` scaled and shifted for each dimension to draw `X` from the `search_interval` of interest.
  
- `"Bayesian Optimization"`: based on the implementation of Gaussian Process Regression  provided by the `scikit-learn` library (https://scikit-learn.org/stable/modules/generated/sklearn.gaussian_process.GaussianProcessRegressor.html#sklearn.gaussian_process.GaussianProcessRegressor), with a Matérn kernel characterized by its `nu` and `length_scale`. An expected improvement acquisition function is used. Each new sample is the position where this function is maximum: first the function is evaluated at `number_of_tests` random positions, then a gradient-based local search (L-BFGS-B) starts from the best of them. For the maximization of acquisition functions, see J. Wilson et al., Advances in Neural Information Processing Systems 31 (2018) https://arxiv.org/abs/1805.10196 .
When `number_of_samples_per_iteration` is larger than 1, the samples of an iteration are chosen one after the other with the Kriging Believer method, described in D. Ginsbourger et al., Computational Intelligence in Expensive Optimization Problems, 131 (2010) https://doi.org/10.1007/978-3-642-10701-6_6 : after choosing a sample, its function value is temporarily assumed equal to the prediction of the surrogate model. This avoids choosing samples too close to each other.

Optimizer hyperparameters:
  - `number_of_tests` (default value: `2000*number_of_dimensions`): the number of points evaluated with the surrogate model function to pick the most promising ones through the expected improvement acquisition function. 
  - `nu` (default value = `1.5`): parameter for the Matérn kernel, related to its differentiability. See its definition in https://scikit-learn.org/stable/modules/generated/sklearn.gaussian_process.kernels.Matern.html
  - `length_scale` (default value = `1.0`): ideally it should be of the order of the variation scale/s (normalized by the `search_interval` size) of the function to optimize. The Gaussian Process Regressor will try to optimize it/them by maximizing the log-marginal-likelihood every time new data is fitted to the model, i.e. at each iteration. See its definition in https://scikit-learn.org/stable/modules/generated/sklearn.gaussian_process.kernels.Matern.html
  See also https://scikit-learn.org/stable/modules/gaussian_process.html#gp-kernels (Example 1.7.2.1) to understand how a good choice of `length_scale` can improve the surrogate model function predictions.
  - `length_scale_bounds` (default value = `(1e-05, 100000.0)`): bounds of `length_scale` during their optimization. See its definition in https://scikit-learn.org/stable/modules/generated/sklearn.gaussian_process.kernels.Matern.html
  - `xi` (default value = `0.`): parameter used in the acquisition function (expected improvement) 
  to tune the balance between exploitation of good points already found and exploration of the possible `X` positions. When equal to 0, exploitation is privileged. High values instead privilege exploration.
  - `number_of_initial_random_samples` (default value: `number_of_samples_per_iteration`): number of samples of the first iteration, whose positions are random. The next iterations have `number_of_samples_per_iteration` samples, whose positions are chosen with the surrogate model. For example, with `number_of_initial_random_samples = 5`, `number_of_samples_per_iteration = 1` and `number_of_iterations = 30`, the function is evaluated 5+29 = 34 times. With more than one dimension, at least 5 initial random samples are recommended.
  - `use_Halton_sequence` (default value = `True`): if `True`, the positions of the initial random samples are drawn with a scrambled Halton sequence, to distribute them more uniformly in the search space. Otherwise, they are drawn from a uniform distribution.

- `"Particle Swarm Optimization"`: the most common version of Particle Swarm Optimization (PSO), where an inertia term is added to the velocity update, as described in Y. Shi, R.C. Eberhart, 1998 https://ieeexplore.ieee.org/document/699146 . The `num_sample` samples represent the particles of the swarm, with position `X` and a velocity. At each iteration `t` the velocity of the particles are updated adding a cognitive velocity component (proportional to a constant coefficient `c1`), a social velocity component (proportional to a constant coefficient `c2`, `c1+c1<4`) and the velocity at the last iteration multiplied by the constant inertia weight `w` (which must be `<1` to avoid velocity divergence). At each iteration, for each dimension `k`, the velocity component `V_k` and the position component `X_k` of each particle `i` at iteration `t+1` will be updated at each iteration using 
`V_k(t+1)=w*V_k(t)+c1*rand1*[Best_X_i_k-X_k(t)]+c2*rand2*[Best_X_swarm_k-X_k(t)]` 
and 
`X_k(t+1)=X_k(t)+V_k(t+1)`,
where `rand1` and `rand2` are two random numbers from between `0` and `1`, and `Best_X_i_k` and `Best_X_swarm` are the best positions `X` found so far respectively by the particle `i` and by the entire swarm.
The optimum positions `Best_X_i` are updated if better positions are found the particles `i`. Coherently, if one of these positions is better than the best one found by the swarm so far,  `Best_X_swarm` is updated. The particles initial positions are initialized with a scrambled Halton sequence. Particles crossing a `search_interval` boundary in a dimension will have their coordinate in that dimension reinitialized, drawn from a uniform distribution in the `search_domain` span in that dimension, their velocity will remain unchanged.
Optimizer hyperparameters:
  - `c1` (cognitive acceleration coefficient, default value = `2.`): high values of `c1` promote the exploitation of positions near the best position found by the individual particle, updated at each iteration if a better position is found. If provided by the users, they must ensure that `c1+c1<4`.
  - `c2` (social acceleration coefficient, default value = `2.`): high values of `c2` promote the exploitation of positions near the best position found by the entire swarm, updated at each iteration if a better position is found. If provided by the users, they must ensure that `c1+c1<4`.
  - `w` (inertia weight, default value = `0.8`): high values of this coefficient reduce the variations of the velocity of the particle. If provided by the users, they must ensure that it is `<1` to avoid velocity divergence.
  - `w1`, `w2` (initial and final inertia weight, default value equal to `w`): if these values are specified, the inertia
  weight will linearly decrease from `w1` to `w2`, otherwise it will remain constant.
  - `max_speed` (maximum speed, default value: an array with elements equal to the respective size of `search_interval` in each dimension multiplied by `0.4`). This array is also the maximum absolute value for the initial velocities of the particles in each dimension (which are drawn randomly).
  - `boundary_conditions` (default: `"relocating"`): if `"relocating"` and a particle exits the `search_interval` in one of its position coordinates, that coordinate is reassigned randomly within the `search_interval` boundaries, the velocity of the particle remains unchanged. If `"damping"` and a particle exits the `search_interval` in one of its position coordinates, that coordinate is reassigned at the crossed boundary, the velocity in that dimension is inverted and multiplied by a random number within the interval [0,1).
  - `use_multiple_swarms` (default = False)`: if `True`, the swarm is divides in `int(number_of_samples_per_iteration/subswarm_size)` independent swarms
  - `subswarm_size`: the size of the swarm if `use_multiple_swarms=True`. This number must divide evenly the `number_of_samples_per_iteration`.
  - `subswarms_distribution` (default: `"all_the_search_space"`): if `"all_the_search_space"`, the subswarms will be distributed through the whole search space; if `"search_space_subdomains"`, each subswarm will be initially assigned to a different part of the search space.
  - `subswarm_regrouping` (default: `False`): if `True`, every `iterations_beween_subswarm_regrouping` iterations the particles are reassigned randomly to a different subswarm, similarly to J.J. Liang, P.N. Suganthan, Proceedings 2005 IEEE Swarm Intelligence Symposium, 2005. SIS 2005 (https://doi.org/10.1109/SIS.2005.1501611).
  - `iterations_beween_subswarm_regrouping` (default: 5): number of iterations between subswarm regrouping (if activated).
  
- `"Adaptive Particle Swarm Optimization"` (Adaptive PSO): based on from Z.-H. Zhan et al., IEEE Transactions on Systems, Man, and Cybernetics, Part B (Cybernetics) 39, 6 (2009) https://ieeexplore.ieee.org/document/4812104 .
Based on the evolutionary state of the swarm, the coefficients `c1`, `c2` and the inertia weight `w` are updated as described in that article. Compared to the description in the original reference, no fuzzy classification is used. 
Optimizer hyperparameters:
  - `c1` (cognitive acceleration coefficient, default value = `2.0`): same as in the `"Particle Swarm Optimization"`, but the value provided by the user is just the initial value of the coefficient.
  - `c2` (social acceleration coefficient, default value = `2.0`): same as in the `"Particle Swarm Optimization"`, but the value provided by the user is just the initial value of the coefficient.
  - `w` (inertia weight, default value = `0.9`): same as in the `"Particle Swarm Optimization"`, but the value provided by the user is just the initial value of the inertia weight.
  - `boundary_conditions`: same as in the `"Particle Swarm Optimization"`.
  - `perturbation_global_best_particle` (default value = `True`): when `True` and the evolutionary state of the swarm is `Convergence`, the position of the best particle (the one with highest `f(X)`) is mutated adding a random perturbation drawn from a Gaussian distribution on one random coordinate (see original reference) and this new position is assigned to the worst particle of the swarm (the one with lowest `f(X)`). This feature allows the swarm to jump out of a local maximum more easily.
  - `max_speed`: this hyperparameter is not available in this version of PSO, since the maximum speed for the particles is adaptively changed following X. Li et al., Neurocomputing 447 (2021) 64–79, https://doi.org/10.1016/j.neucom.2021.03.077 . The ratio between the maximum speed in a given dimension and the `search_interval` size in that dimension is the value `mu`, which will be chosen within the interval [`mu_min`,`mu_max`]. The initial `mu` for the initial speed of the particles is `mu_max`.
  - `mu_min` (default value = `0.4`).
  - `mu_max` (default value = `0.7`), must be larger than `mu_min`.
- `"FST-PSO"` (Fuzzy Self-Tuning PSO): at each iteration, the hyperparameters of each particle (`c1`,`c2`,`w`,`L`,`U`), where `L` and `U` are the minimum and maximum absolute values for the normalized velocity, are adapted following the set of fuzzy rules described in M. Nobile et al., Swarm and Evolutionary Computation 39 (2018) 70–85. This way the user only has to set the `boundary_conditions` of the optimizer.
  - `boundary_conditions`: same as in the `"Particle Swarm Optimization"`. In the article cited above, `"damping"` is used.
  - `use_multiple_swarms`: same as in the `"Particle Swarm Optimization"`.
  - `subswarm_size`: same as in the `"Particle Swarm Optimization"`.
  - `subswarms_distribution`: same as in the `"Particle Swarm Optimization"`
  - `subswarm_regrouping` (default: `False`): same as in the `"Particle Swarm Optimization"`. 
  - `iterations_beween_subswarm_regrouping` (default: 5): same as in the `"Particle Swarm Optimization"`.
  - `subswarm_regrouping` (default: `False`): same as in the `"Particle Swarm Optimization"`. 
  - `iterations_beween_subswarm_regrouping` (default: 5): same as in the `"Particle Swarm Optimization"`.
  
- `"Genetic Algorithm"`: genetic algorithm for real parameters. It keeps a population made of the best `number_of_samples_per_iteration` positions found since the start of the run. At each iteration, each new sample ("child") is generated from this population in three steps:
  1. two parents are chosen with binary tournaments, i.e. each parent is the best of two random elements of the population. The selection of the parents and of the new population is the one described in K. Deb et al., IEEE Transactions on Evolutionary Computation 6, 182 (2002) https://doi.org/10.1109/4235.996017, here with only one function to optimize;
  2. each coordinate of the child is drawn in an interval around the coordinates of the parents (blend crossover BLX-alpha), described in L. J. Eshelman and J. D. Schaffer, Foundations of Genetic Algorithms 2, 187 (1993) https://doi.org/10.1016/B978-0-08-094832-4.50018-0;
  3. some coordinates of the child are displaced (polynomial mutation), as described in K. Deb and D. Deb, International Journal of Artificial Intelligence and Soft Computing 4, 1 (2014) https://doi.org/10.1504/IJAISC.2014.059280.

  The combination of these operators is not described in a single article. `number_of_samples_per_iteration` must be at least 3. The hyperparameters are:
  - `crossover_extension` (default `0.5`): the parameter alpha of the blend crossover. The interval where a coordinate of the child is drawn extends beyond the coordinates of the parents, on each side, by `crossover_extension` times their distance. With `0.`, the children are always between their parents.
  - `probability_of_mutation` (default `1/number_of_dimensions`): probability of mutation of each coordinate of a child. With the default value, on average one coordinate of each child is mutated.
  - `mutation_distribution_index` (default `20.`): the larger it is, the smaller are the displacements due to the mutation. With the default value, their rms value is approximately 6% of the size of the search interval.

- `"CMA-ES"` (Covariance Matrix Adaptation Evolution Strategy): introduced in N. Hansen and A. Ostermeier, Evolutionary Computation 9, 159 (2001) https://doi.org/10.1162/106365601750190398 . The implementation follows the formulas and the default coefficients of N. Hansen, The CMA Evolution Strategy: A Tutorial (2016) https://arxiv.org/abs/1604.00772 , without the optional negative weights.
At each iteration, the samples are drawn from a Gaussian distribution. In 2D, the positions with the same probability form an ellipse. After each iteration, the distribution is adapted using the best half of the samples:
  1. the new mean is the weighted average of these samples, where the best ones have the largest weights;
  2. the covariance matrix, i.e. the shape and the orientation of the ellipse, is stretched along the directions of the successful displacements;
  3. the step size, i.e. the overall size of the distribution, increases if the mean keeps moving in similar directions, and decreases otherwise.

  This method is suited to functions where the effects of the parameters are correlated. If the function has many separate local maxima, it can converge to one of them. The initial mean is random, and in each dimension it is between 20% and 80% of the search interval. The samples outside the search interval are drawn again. `number_of_samples_per_iteration` must be at least 4; the value recommended in the second reference is `4+int(3*log(number_of_dimensions))`, larger values make the search more global. The hyperparameter is:
  - `initial_step_size` (default `0.3`): standard deviation of the initial Gaussian distribution, normalized by the size of the search interval in each dimension.

#### Postprocessing:
In the folder `postprocessing_scripts` several scripts are available to have an insight on the optimization run(s) made with ``:Discoveri``:
- `readAndPlotOptimizationHistory`: Probably the first script that should be used to have an overview of an optimization run. This script must be used inside the folder of the optimization run to analyse. The script tells the best position `X` found by the run, the corresponding value of the function `f(X)` and the corresponding id of the function evaluation. This is particularly useful if you want to postprocess in detail the outputs in the simulation folder with this id.
The script also plots the evolution of the best function value found during the optimization run, by all the optimizer, by each sample, as function the time needed to perform the iterations, or of the number of iterations, all in different figures. In case the `number_of_dimensions` is equal to 1 or 2, additional visualizations will be plotted.
- `extractAllData`: to be used in a folder containing the folders of one or more optimization runs. The script extract all the datas (positions `X` and function values `f(X)`) explored during the optimization, stores them in a unique `pandas.DataFrame`, saves it in the file `data_optimizations.csv` and plots the `seaborn.pairplot` of these data. Having all the data in a single `DataFrame` is particularly useful if one wants to use machine learning techniques to create a surrogate model of `f(X)`.
- `compareOptimizationHistories.py`: to be used in a folder containing the folders of two or more optimization runs. The script will plot the convergence plot of the optimization runs in the folder where it was called. The average best function value and the standard deviation of the best function values found by the runs will be plotted. This is useful to compare different sets of runs, e.g. performed with a different optimizer, because multiple runs are necessary to study the statistical behavior of the different optimizers for a given problem.
- `readAndPlotAdaptiveParticleSwarmOptimizationHistoryHyperparameters.py`: to be used inside the folder of an optimization run performed with `"Adaptive Particle Swarm Optimization"`. The script plots the evolution of the hyperparameters (inertia weight, evolutionary factor, acceleration coefficients) that are computed and tuned automatically by this optimizer at each iteration.
- `readAndPlotFSTPSOHistoryHyperparameters.py`: to be used inside the folder of an optimization run performed with `"FST-PSO"`. The script plots the evolution of the hyperparameters (inertia weight, acceleration coefficients, minimum and maximum absolute value for velocity) as well as the parameters delta and Phi that are computed aby this optimizer at each iteration.
- `convertOldOutputFiles.py`: to be used inside the folder of an optimization run performed with an old version of ``:Discoveri``, which used `.npy` output files. The script writes the same data in `optimization_history.csv` and `optimizer_history.npz`, to use the other scripts.
  
  
