# Developer guide
This guide explains how the code is organised, and how to add an optimization method. To use the library, see the [main README](../README.md).

## The main classes
<p align="center"><img src="images/main_classes.png" width="560" alt="The optimization run contains the search space manager, the optimizer, the evaluation manager, the job manager and the output manager"></p>

The function `createOptimizationRun` creates an object of the class `optimizationRun`, which contains the other objects:

- **`optimization_run`** (class `optimizationRun`, file `discoveriMain.py`): checks the parameters given by the user, creates the other objects and executes the iterations.
- **`search_space_manager`** (class `searchSpaceManager`, file `searchSpaceManagerClass.py`): knows the names and the limits of the parameters to optimize. It draws random positions, checks if a position is inside the limits, and converts positions to normalized values and back. If some parameters are discrete, it converts the internal positions of the optimizers to positions with the allowed values (see below).
- **`optimizer`** (a class derived from `Optimizer`, file `optimizerClasses.py`): chooses the positions to explore, using the previous results. There is a class for each method, or family of methods.
- **`evaluation_manager`** (class `evaluationManager`, file `evaluationManagerClass.py`): evaluates the function at these positions. It calls the Python function, or launches the simulations with `job_manager`, waits for their end and postprocesses them. If the function was already evaluated at the same position, it reuses the result.
- **`job_manager`** (class `jobManager`, file `jobManagerClass.py`): only if the function is the result of simulations. It prepares the folder of a simulation, launches it and checks if it has finished. If the user asks for it, it deletes the large files of the samples that are neither among the best nor among the worst ones.
- **`output_manager`** (class `outputManager`, file `outputManagerClass.py`): prints on the screen, writes the files with the results and remembers the best sample.
- **`previous_run`** (class `previousRun`, file `previousRunClass.py`): only for a restart. It reads the results of the previous run and checks which parameters changed.

The optimizer, `evaluation_manager` and `output_manager` exchange objects of the class `functionEvaluation`, defined in `evaluationManagerClass.py`. Each of them is an evaluation of the function, and contains:
- `position`: values of the parameters
- `coordinates_to_write`: the same values, as they are written in the files (some of them can be integers)
- `status`: `"waiting"`, `"running"`, `"finished"`, `"reused"` or `"failed"`
- `function_value`: the result, when it is available
- `configuration_id`, `iteration`, `isample`: number of the evaluation, its iteration and the index of its sample
- `cases`: list of the simulations necessary for this evaluation, if any
- `directory`: directory with the results of its simulations, if any
- `reused_from`: number of the evaluation that gave the result, if it is reused
- `failure_reason`: explanation, if the evaluation failed

Each simulation is an object of the class `simulationCase`, defined in the same file. It contains its `status`, its `directory`, the number of times that it was launched (`attempt`) and its `result`. Usually an evaluation has only one case. If the user provides `cases_for_each_sample`, it has several cases, and `evaluation_manager` combines their results in one function value. The optimizer does not know the cases.

**Discrete parameters.** The optimizers always work with real numbers, called internal positions, inside `search_interval`. For a discrete parameter, `search_interval` is divided in equal parts, one for each allowed value. When the evaluations are prepared, `search_space_manager.getAllowedPositions` replaces each internal coordinate with the allowed value of its part. Thus, an optimizer does not need to know which parameters are discrete, and a small displacement is not cancelled by the rounding. The internal positions are saved in `optimizer_history.npz`, as `restart_internal_positions`. Without discrete parameters, internal positions and positions are identical.

The file `generalUtilities.py` contains functions used by more than one class.

## What happens in an optimization run
When `optimization_run` is created, the optimizer already chooses the positions of the first iteration. Then, `optimization_run.execute()` repeats these steps for each iteration:

1. **Choose the positions:** `optimizer.updateSamplesForExploration()`. This step is skipped at the first iteration.
2. **Prepare the evaluations:** `optimizer.getEvaluationsToPerform(...)` gives a list with an evaluation for each sample.
3. **Evaluate the function:** `evaluation_manager.performEvaluations(evaluations)` gives back each evaluation as soon as its result is available. Then, `optimizer.receiveEvaluation(evaluation)` stores the result, and `output_manager.recordEvaluation(evaluation)` writes it in `optimization_history.csv` and, if it is the best one, in `best_sample.csv`. At this point, `job_manager` can delete the large files that are not needed any more.
4. **Update the optimum:** at the end of the evaluations, `optimizer.updateOptimumFunctionValueAndPosition()` assigns to the failed evaluations the worst function value found until then, and finds the best position. Then it calls `operationsAfterUpdateOfOptimumFunctionValueAndPosition()`, where a method can use the new results, e.g. Bayesian Optimization updates its model.
5. **Save the state:** `output_manager` writes `optimizer_history.npz`, which is necessary to restart. It also contains the state of the random number generators.

`BayesianOptimization` is an exception: its model uses the allowed values instead of the internal positions (see `getPositionsForModel`), otherwise it would not know that different internal positions give the same result.

If all the parameters are discrete, the run stops when all their combinations have been evaluated.

## The optimizers
All the optimizers are derived from the class `Optimizer`:

- `RandomSearch`
- `GridSearch`
- `UserDefinedSamples`
- `ParticleSwarmOptimization`, from which `AdaptiveParticleSwarmOptimization` and `FSTPSO` are derived
- `GeneticAlgorithm`
- `CMAES`
- `BayesianOptimization`

**Main attributes of an optimizer**
- `samples`: list with the samples of the present iteration. Each sample has a `position`, and the best position that it has found: `optimum_position` and `optimum_function_value`.
- `history_samples_positions_and_function_values`: array with all the results. Its dimensions are the iteration, the sample, and the coordinates (internal positions) followed by the function value.
- `optimum_internal_position`, `optimum_function_value`: best result until now. Use this position to choose the new ones.
- `optimum_position`: the same position, with the allowed values of the discrete parameters. It is the one to show to the user.
- `iteration_number`: present iteration, starting from 0.
- `failed_samples`: for each sample, `True` if its last evaluation failed. Usually a new optimizer does not need it, because the function values of the failed evaluations are already replaced.
- `uses_previous_results`: `False` if the positions to explore do not depend on the results, as in Random Search.

**Functions that a new optimizer must define**
- `__init__`: reads the hyperparameters and creates the samples of the first iteration.
- `updateSamplesForExploration`: chooses the positions of the next iteration.

**Functions that a new optimizer can define, if needed**
- `operationsAfterUpdateOfOptimumFunctionValueAndPosition`: uses the results at the end of each iteration.
- `getHistoryOfQuantities`: gives the arrays to save in `optimizer_history.npz`, e.g. the hyperparameters that change at each iteration.
- `restoreStateFromPreviousRun`: after a restart, restores the quantities that the class `Optimizer` does not know, e.g. the velocity of the particles.
- `lastAdaptationOfHyperparameters`: last operations at the end of the run.

**Variants of Particle Swarm Optimization**

The class `ParticleSwarmOptimization` contains everything that the variants have in common: velocity and position update, boundary conditions, multiple swarms and restart. A derived class defines only what is different:
- `available_hyperparameters`: names of its hyperparameters.
- `initializeHyperparameters`: reads the hyperparameters and gives their initial values.
- `adaptHyperparameters`: changes the hyperparameters after each iteration.
- `getHyperparametersOfParticle`: only if they are different for each particle, as in FST-PSO.
- `getHistoryOfQuantities` and `restoreStateFromPreviousRun`: save and restore its hyperparameters. They must first call the function of `ParticleSwarmOptimization`, with `super()`.

## How to add a new optimizer
As an example, this simple optimizer draws the new positions from a Gaussian distribution around the best position:

```python
class GaussianSearch(Optimizer):
    def __init__(self, name, number_of_samples_per_iteration, search_space_manager, number_of_iterations, **kwargs):
        super().__init__(name, number_of_samples_per_iteration, search_space_manager, number_of_iterations, **kwargs)

        # hyperparameters
        self.checkHyperparameters(["normalized_width"])
        self.normalized_width = kwargs.get("normalized_width",0.1)

        # positions of the first iteration
        for position in self.search_space_manager.drawRandomPositions(self.number_of_samples_per_iteration):
            self.samples.append(RandomSearchSample(position))

    def updateSamplesForExploration(self):
        self.iteration_number = self.iteration_number+1
        width                 = self.normalized_width*self.search_space_manager.search_interval_size
        for sample in self.samples:
            new_position       = np.random.normal(self.optimum_internal_position,width)
            sample.position[:] = self.search_space_manager.moveInside(new_position)
```

1. Add the class in `optimizerClasses.py`.
2. In `discoveriMain.py`, add the name of the method where the optimizer is created, and in the error message for an unknown method.
3. If some of its parameters cannot change at restart, add them to `checkParameters` in `previousRunClass.py`.
4. In `tests/test_discoveri.py`, add the method to the list `optimization_methods`: many tests are repeated for each method of this list, including the restart.
5. Describe the method and its hyperparameters in the [main README](../README.md#optimization-methods), with the references to the articles where it is described.
6. Add a script in `examples/example_scripts`, and present the method in the [tutorials](../examples/tutorials/README.md).

## Coding guidelines
- Use only the random numbers of `random` and `numpy.random`: they are controlled by `random_seed`, and their state is saved for the restart.
- To change the position of a sample, write `sample.position[:] = new_position`. With `sample.position = new_position`, the sample could share its array with another variable, and change with it.
- Print with `printMessage`, so that `print_output = False` works. Warnings use `print`, because they must always appear.
- Use long and explicit names, and short comments that explain the reason of an operation.
- Before proposing a change, launch the [automatic tests](../README.md#automatic-tests) with `python3 -m pytest tests`.
