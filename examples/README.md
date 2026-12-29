# Examples

- **To learn how to use ``:Discoveri``:** start from the [tutorials](tutorials/README.md). They are Jupyter notebooks, with explanations and figures.
- **To prepare your own optimization:** copy one of the Python scripts below and adapt it.

Each script can be launched from any folder, e.g. `python3 FST_PSO.py`, and lasts a few seconds. It writes its results in a new folder, whose name is at the beginning of the script.

## Example scripts
### One script for each method
These scripts optimize the same function, and differ only in the method and its hyperparameters. To use another method, copy its block `method and its hyperparameters` into your script, and adapt the number of samples and of iterations.

- [Grid Search](example_scripts/Grid_Search.py)
- [Random Search](example_scripts/Random_Search.py)
- [Particle Swarm Optimization (PSO)](example_scripts/PSO.py)
- [Adaptive PSO](example_scripts/Adaptive_PSO.py)
- [FST-PSO](example_scripts/FST_PSO.py)
- [Genetic Algorithm](example_scripts/Genetic_Algorithm.py)
- [CMA-ES](example_scripts/CMA_ES.py)
- [Bayesian Optimization](example_scripts/Bayesian_Optimization.py)

To choose a method, see the [main README](../README.md#optimization-methods).

### Other features
- [User-Defined Samples](example_scripts/User_Defined_Samples.py): evaluate the function at a list of positions, without optimizing it
- [Restart, with Bayesian Optimization](example_scripts/Bayesian_Optimization_with_restart.py): continue from an iteration of a previous optimization, changing some parameters. Launch `Bayesian_Optimization.py` first. The restart is available for all the methods
- [Multiple swarms, with PSO](example_scripts/PSO_multiple_swarms.py): swarms of particles that search independently
- [Save the surrogate model, with Bayesian Optimization](example_scripts/Bayesian_Optimization_save_surrogate_model.py), and use it to predict the function
- Discrete parameters: [tutorial on a laser beam that is not Gaussian](tutorials/10_discrete_parameters.ipynb), with an integer and two real numbers

## Simulations
- On a computer: [tutorial with an electron beam and three magnets](tutorials/07_launch_simulations.ipynb)
- Several simulations for each sample: [tutorial on the defects of a space telescope](tutorials/08_several_simulations_for_each_sample.ipynb)
- On a cluster or a workstation: [optimization of Particle in Cell simulations with Smilei](tutorials/advanced_optimization_of_PIC_simulations/README.md). Its input file can be adapted to other simulation codes
