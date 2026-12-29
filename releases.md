# Releases

## Version 2.0 (December 2026)
**New features**
- New methods: Genetic Algorithm, CMA-ES, and evaluation of samples chosen by the user.
- Discrete parameters, also together with real parameters.
- Restart from a chosen iteration of a previous optimization.
- Several simulations for each sample, management of failed simulations, and deletion of large files.
- User-friendly output.
- Installation with `pip`, 10 [tutorials](examples/tutorials/README.md) and a [developer guide](doc/developer_guide.md).

**To use an old input file**
- A hyperparameter that is not used by the chosen method now gives an error: remove it.
- Replace `from toolsSmileiAnalysis import *` with `from discoveri.toolsSmileiAnalysis import *`.
- The [output files](README.md#output-files) are different. To convert the old ones, use `postprocessing_scripts/convertOldOutputFiles.py`.

## Version 1.1 (October 2025)
- PSO and FST-PSO with multiple swarms: the particles can be periodically reassigned to a different swarm.
- New example: optimization of a laser wakefield accelerator with Particle in Cell simulations.
- Licence GPLv3.

## Version 1.0 (November 2023)
First version of ``:Discoveri``, a Python library to maximize a function without knowing its derivatives.
- The function can be a Python function, or the result of simulations. In this case, ``:Discoveri`` prepares the simulations, launches them on a cluster, waits for their results and postprocesses them.
- Methods without a model of the function: Grid Search and Random Search, also with a Halton sequence.
- Particle Swarm Optimization (PSO), with constant or decreasing inertia weight, and two variants that adapt their hyperparameters: Adaptive PSO and FST-PSO.
- Multiple independent swarms for PSO and FST-PSO.
- Bayesian Optimization, where the model of the function can be saved and used after the optimization.
- Scripts to plot the history of an optimization, to compare several optimizations, and to collect all their data in one table.
