########################################################################################################################
########################################################################################################################
####                                                                                                                ####
####                                                                                                                ####
####                                             DISCOVERI                                                          ####
####                      Data-driven Investigation through Simulations on Clusters                                 ####
####             for the Optimization of the physical Variables' Effects in Regimes of Interest                     ####
####                                                                                                                ####
####                                   Cooperative OpenSource Project                                               ####
####                                          started May 2023                                                      ####
####                                                                                                                ####
####                                                                                                                ####
########################################################################################################################
########################################################################################################################

##### Author      : Francesco Massimo (Laboratoire de Physique des Gaz et des Plasmas, CNRS)
##### Purpose     : perform an optimizing parameter space exploration on a cluster using PIC simulations (or test functions I guess)
#####               available optimization algorithms: Random Search, Particle Swarm Optimization ("classic", IAPSO, PSO-TPME), Bayesian Optimization


# import "standard" libraries
import random
import numpy as np
import os,sys
import time,json
# import libraries from this software
from .searchSpaceManagerClass import *
from .optimizerClasses import *
from .jobManagerClass import *
from .evaluationManagerClass import *
from .outputManagerClass import *
from .previousRunClass import *
from .generalUtilities import *



class optimizationRun:
    def __init__(self, starting_directory=None, home_directory="", command_to_launch_jobs="",
                 name_log_file_simulations="", word_marking_end_of_simulation_in_log_file="",
                 path_executable="", path_input_namelist="", name_input_namelist="",
                 path_submission_script="", path_second_submission_script="",
                 optimization_method="", number_of_samples_per_iteration=None, number_of_dimensions=None, search_interval=None,
                 number_of_iterations=None,time_to_wait_for_iteration_results = 1.,
                 input_parameters_names=[],use_test_function=None,test_function=None,simulation_postprocessing_function=None,iterations_between_outputs=1,random_seed=None,
                 iterations_between_prints=1,print_samples_coordinates=False,restart_from=None,restart_iteration=None,
                 maximum_number_of_simulations_in_parallel=None,print_output=True,
                 stop_if_a_simulation_fails=False,number_of_new_attempts_for_failed_simulation=0,
                 word_marking_error_in_log_file=None,name_error_file_simulations=None,maximum_duration_of_simulation_before_failed_label=None,
                 cases_for_each_sample=None,case_postprocessing_function=None,postprocessing_function_combining_multiple_cases=None,
                 reuse_results_of_identical_samples=None,discrete_inputs_and_allowed_values=None,
                 files_to_delete_after_postprocessing=None,number_of_best_samples_kept_with_all_files=1,number_of_worst_samples_kept_with_all_files=0,**kwargs):

        self.print_output                = print_output
        setPrintOutput(self.print_output)
        printLogo()

        # all the random numbers used by the optimizers depend on these two generators
        if (random_seed is not None):
            random.seed(random_seed)
            np.random.seed(random_seed)

        # with samples defined by the user, these parameters can be deduced from their positions
        if (optimization_method == "User-Defined Samples"):
            if ("positions" not in kwargs):
                raise ValueError("positions must be provided with 'User-Defined Samples'.")
            positions           = np.array(kwargs["positions"],dtype=float)
            kwargs["positions"] = positions
            if ( (positions.ndim!=2) or (positions.size==0) ):
                raise ValueError("positions must contain a row for each sample, with the values of its parameters, e.g. [[1.,2.],[3.,4.]].")
            if (np.all(np.isfinite(positions))==False):
                raise ValueError("positions contains values that are not finite.")
            if (search_interval is None):
                search_interval = [[np.min(positions[:,idim]),np.max(positions[:,idim])] for idim in range(0,positions.shape[1])]
                # for the discrete inputs, include all their allowed values
                for idim,name in enumerate(input_parameters_names[0:positions.shape[1]]):
                    if ( (discrete_inputs_and_allowed_values is not None) and (name in discrete_inputs_and_allowed_values) ):
                        search_interval[idim] = [min(discrete_inputs_and_allowed_values[name]),max(discrete_inputs_and_allowed_values[name])]
            if (len(search_interval)!=positions.shape[1]):
                raise ValueError("positions contains "+str(positions.shape[1])+" parameters, but search_interval contains "+str(len(search_interval))+" intervals.")
            if (number_of_samples_per_iteration is None):
                number_of_samples_per_iteration = len(positions)
            number_of_samples_per_iteration     = min(number_of_samples_per_iteration,len(positions))
            # the last iteration can have fewer samples than the others
            necessary_number_of_iterations      = int(np.ceil(len(positions)/number_of_samples_per_iteration))
            if (number_of_iterations is None):
                number_of_iterations = necessary_number_of_iterations
            if (number_of_iterations != necessary_number_of_iterations):
                raise ValueError("number_of_iterations must be "+str(necessary_number_of_iterations)+" to evaluate all the "+str(len(positions))+" positions, or it can be omitted.")

        if (number_of_samples_per_iteration is None):
            number_of_samples_per_iteration = 1
        if (search_interval is None):
            search_interval = [[0.,1.]]

        # names and limits of the parameters to optimize
        self.search_space_manager        = searchSpaceManager(search_interval,number_of_dimensions=number_of_dimensions,input_parameters_names=input_parameters_names, \
                                                                       discrete_inputs_and_allowed_values=discrete_inputs_and_allowed_values)
        input_parameters_names           = self.search_space_manager.input_parameters_names
        if (optimization_method == "User-Defined Samples"):
            positions_outside            = positions[self.search_space_manager.isInside(positions)==False]
            if (len(positions_outside)>0):
                raise ValueError("the position "+str(positions_outside[0].tolist())+" is outside search_interval.")

        # several simulations, or calls of the test function, for each sample
        if (cases_for_each_sample is None):
            if ( (case_postprocessing_function is not None) or (postprocessing_function_combining_multiple_cases is not None) ):
                raise ValueError("case_postprocessing_function and postprocessing_function_combining_multiple_cases can be used only if cases_for_each_sample is provided.")
        else:
            cases_for_each_sample = self.checkCases(cases_for_each_sample,input_parameters_names)
            if (postprocessing_function_combining_multiple_cases is None):
                raise ValueError("with cases_for_each_sample, postprocessing_function_combining_multiple_cases must be provided.")
            if (simulation_postprocessing_function is not None):
                raise ValueError("with cases_for_each_sample, use case_postprocessing_function instead of simulation_postprocessing_function.")
            if ( (test_function is None) and (case_postprocessing_function is None) ):
                raise ValueError("with cases_for_each_sample, provide test_function or case_postprocessing_function.")
            # function called for each simulation
            simulation_postprocessing_function = case_postprocessing_function

        # the function to optimize is the one provided by the user
        if (use_test_function is None):
            if ( (test_function is not None) and (simulation_postprocessing_function is not None) ):
                raise ValueError("test_function and simulation_postprocessing_function are both provided: choose one with use_test_function.")
            use_test_function = (test_function is not None)
        if ( (use_test_function==True) and (test_function is None) ):
            raise ValueError("use_test_function is True, but test_function is not provided.")
        if ( (use_test_function==False) and (simulation_postprocessing_function is None) ):
            raise ValueError("the function to optimize is missing: provide test_function or simulation_postprocessing_function.")

        # for a Grid Search, the number of iterations is fixed by the number of samples in the grid
        if (number_of_iterations is None):
            number_of_iterations = 1
            if ( (optimization_method == "Grid Search") and ("samples_per_dimension" in kwargs) ):
                number_of_iterations = max(1,int(np.prod(kwargs["samples_per_dimension"]))//number_of_samples_per_iteration)

        if starting_directory is None:
            self.starting_directory = os.getcwd()
        else:
            self.starting_directory = os.path.abspath(starting_directory)

        # parameters saved in the output, to check if a restart from this run is possible
        convertArrayToList               = lambda array : np.asarray(array).tolist()
        self.parameters                  = {"optimization_method":optimization_method,"input_parameters_names":list(input_parameters_names),
                                            "search_interval":np.asarray(search_interval,dtype=float).tolist(),
                                            "number_of_samples_per_iteration":number_of_samples_per_iteration,"number_of_iterations":number_of_iterations,
                                            "random_seed":random_seed,"hyperparameters":kwargs,"restart_from":"","restart_iteration":0}
        if (cases_for_each_sample is not None):
            self.parameters["cases_for_each_sample"] = cases_for_each_sample
        if (self.search_space_manager.has_discrete_inputs==True):
            self.parameters["discrete_inputs_and_allowed_values"] = {name:values for name,values in zip(input_parameters_names,self.search_space_manager.allowed_values) if (values is not None)}
        self.parameters                  = json.loads(json.dumps(self.parameters,default=convertArrayToList))

        # read the results of the previous run
        self.previous_run                = None
        if ( (restart_from is None) and (restart_iteration is not None) ):
            raise ValueError("restart_iteration is provided, but restart_from is not.")
        if (restart_from is not None):
            self.previous_run            = previousRun(restart_from,restart_iteration)
            if (os.path.realpath(self.previous_run.directory)==os.path.realpath(self.starting_directory)):
                raise ValueError("restart_from and starting_directory must be different: the results of the previous run are not modified.")
            self.previous_run.checkParameters(self.parameters)
            self.previous_run.useInternalPositions(self.search_space_manager,self.parameters)
            self.parameters["restart_from"]      = self.previous_run.directory
            self.parameters["restart_iteration"] = self.previous_run.number_of_iterations
            # continue the sequence of random numbers of the previous run, unless a new seed is provided
            self.previous_run.restore_random_state = ( (random_seed is None) or (self.parameters["random_seed"]==self.previous_run.parameters["random_seed"]) )
            if (random_seed is None):
                self.parameters["random_seed"]   = self.previous_run.parameters["random_seed"]

        # state of the random number generators at the end of each iteration
        self.random_state_integers       = []
        self.random_state_floats         = []

        # initialize configuration number
        self.config_id                   = 0
        self.iterations_between_outputs  = iterations_between_outputs



        self.optimization_method         = optimization_method

        # Initialize job manager object, only if the function to optimize is the result of simulations
        self.job_manager = None
        if ( (use_test_function==True) and (files_to_delete_after_postprocessing is not None) ):
            raise ValueError("files_to_delete_after_postprocessing can be used only if the function to optimize is the result of simulations.")
        if (use_test_function==False):
            self.job_manager = jobManager( starting_directory = self.starting_directory, home_directory = home_directory, \
                                  command_to_launch_jobs = command_to_launch_jobs, \
                                  name_log_file_simulations = name_log_file_simulations, \
                                  word_marking_end_of_simulation_in_log_file = word_marking_end_of_simulation_in_log_file, \
                                  word_marking_error_in_log_file = word_marking_error_in_log_file, \
                                  name_error_file_simulations = name_error_file_simulations, \
                                  path_executable = path_executable, \
                                  path_input_namelist = path_input_namelist, \
                                  name_input_namelist = name_input_namelist, \
                                  path_submission_script = path_submission_script, \
                                  path_second_submission_script = path_second_submission_script, \
                                  input_parameters_names = input_parameters_names, \
                                  files_to_delete_after_postprocessing = files_to_delete_after_postprocessing, \
                                  number_of_best_samples_kept_with_all_files = number_of_best_samples_kept_with_all_files, \
                                  number_of_worst_samples_kept_with_all_files = number_of_worst_samples_kept_with_all_files )

        # by default, a position repeated by the user is evaluated each time, e.g. to measure the noise of the results
        if (reuse_results_of_identical_samples is None):
            reuse_results_of_identical_samples = (optimization_method != "User-Defined Samples")

        # Initialize evaluation manager object
        self.evaluation_manager = evaluationManager( test_function = test_function, \
                                  simulation_postprocessing_function = simulation_postprocessing_function, \
                                  job_manager = self.job_manager, \
                                  cases_for_each_sample = cases_for_each_sample, \
                                  postprocessing_function_combining_multiple_cases = postprocessing_function_combining_multiple_cases, \
                                  time_to_wait_for_iteration_results = time_to_wait_for_iteration_results, \
                                  maximum_number_of_simulations_in_parallel = maximum_number_of_simulations_in_parallel, \
                                  number_of_new_attempts_for_failed_simulation = number_of_new_attempts_for_failed_simulation, \
                                  maximum_duration_of_simulation_before_failed_label = maximum_duration_of_simulation_before_failed_label, \
                                  reuse_results_of_identical_samples = reuse_results_of_identical_samples )
        self.stop_if_a_simulation_fails      = stop_if_a_simulation_fails
        self.number_of_consecutive_failures  = 0
        self.all_the_evaluations_failed      = True # until the first evaluation that finishes

        if (self.optimization_method   == "Random Search"):
            # initialize a Random Search
            self.optimizer             = RandomSearch         (name=optimization_method,                                      \
                                                              number_of_samples_per_iteration=number_of_samples_per_iteration, \
                                                              search_space_manager=self.search_space_manager, number_of_iterations=number_of_iterations, \
                                                              **kwargs )
        elif (self.optimization_method == "User-Defined Samples"):
            # evaluate the function at the positions defined by the user
            self.optimizer             = UserDefinedSamples   (name=optimization_method,                                      \
                                                              number_of_samples_per_iteration=number_of_samples_per_iteration, \
                                                              search_space_manager=self.search_space_manager, number_of_iterations=number_of_iterations, \
                                                              **kwargs )
        elif (self.optimization_method == "Grid Search"):
            # initialize a Grid Search
            self.optimizer             = GridSearch           (name=optimization_method,                                      \
                                                              number_of_samples_per_iteration=number_of_samples_per_iteration, \
                                                              search_space_manager=self.search_space_manager, number_of_iterations=number_of_iterations, \
                                                              **kwargs )

        elif (self.optimization_method == "Bayesian Optimization"):
            # initialize a Bayesian Optimizer
            self.optimizer             = BayesianOptimization (name=optimization_method,                                      \
                                                              number_of_samples_per_iteration=number_of_samples_per_iteration, \
                                                              search_space_manager=self.search_space_manager, number_of_iterations=number_of_iterations, \
                                                              **kwargs )
        elif (self.optimization_method == "Particle Swarm Optimization"):
            # initialize a swarm of particles, "classic" version of the Particle Swarm Optimization
            self.optimizer             = ParticleSwarmOptimization(name=optimization_method,                                  \
                                                              number_of_samples_per_iteration=number_of_samples_per_iteration, \
                                                              search_space_manager=self.search_space_manager, number_of_iterations=number_of_iterations, \
                                                              **kwargs )


        elif (self.optimization_method == "Adaptive Particle Swarm Optimization"):
            # initialize a swarm of particles, version of the Particle Swarm Optimization
            # where the hyperparameters of the swarm are automatically tuned during the optimization
            self.optimizer             = AdaptiveParticleSwarmOptimization(name=optimization_method,                                  \
                                                              number_of_samples_per_iteration=number_of_samples_per_iteration, \
                                                              search_space_manager=self.search_space_manager, number_of_iterations=number_of_iterations, \
                                                              **kwargs )

        elif (self.optimization_method == "FST-PSO"):
            # initialize a swarm of particles, version of the Particle Swarm Optimization
            # where the hyperparameters of each particle are automatically tuned during the optimization
            self.optimizer             = FSTPSO               (name=optimization_method,                                  \
                                                              number_of_samples_per_iteration=number_of_samples_per_iteration, \
                                                              search_space_manager=self.search_space_manager, number_of_iterations=number_of_iterations, \
                                                              **kwargs )

        elif (self.optimization_method == "Genetic Algorithm"):
            # initialize a Genetic Algorithm
            self.optimizer             = GeneticAlgorithm     (name=optimization_method,                                      \
                                                              number_of_samples_per_iteration=number_of_samples_per_iteration, \
                                                              search_space_manager=self.search_space_manager, number_of_iterations=number_of_iterations, \
                                                              **kwargs )

        elif (self.optimization_method == "CMA-ES"):
            # initialize a Covariance Matrix Adaptation Evolution Strategy
            self.optimizer             = CMAES                (name=optimization_method,                                      \
                                                              number_of_samples_per_iteration=number_of_samples_per_iteration, \
                                                              search_space_manager=self.search_space_manager, number_of_iterations=number_of_iterations, \
                                                              **kwargs )

        else:
            print("Error, the optimization_method must be either 'User-Defined Samples', 'Grid Search', 'Random Search', 'Bayesian Optimization', 'Particle Swarm Optimization', 'Adaptive Particle Swarm Optimization', 'FST-PSO', 'Genetic Algorithm' or 'CMA-ES' \n")
            sys.exit()
        self.optimizer.reuse_results_of_identical_samples = reuse_results_of_identical_samples

        # Initialize output manager object
        self.output_manager = outputManager( starting_directory = self.starting_directory, input_parameters_names = input_parameters_names, \
                                             number_of_iterations = number_of_iterations, \
                                             number_of_samples_per_iteration = number_of_samples_per_iteration, \
                                             use_test_function = use_test_function, \
                                             iterations_between_prints = iterations_between_prints, \
                                             print_samples_coordinates = print_samples_coordinates )

        # continue from the previous run
        if (self.previous_run is not None):
            self.optimizer.restartFromPreviousRun(self.previous_run)
            self.output_manager.restartFromPreviousRun(self.previous_run,self.optimizer)
            self.storeResultsOfPreviousRun()
            self.config_id             = self.output_manager.first_configuration_id
            self.random_state_integers = list(self.previous_run.quantities["restart_random_state_integers"][0:self.previous_run.number_of_iterations])
            self.all_the_evaluations_failed = np.isinf(self.previous_run.worst_function_value)
            self.random_state_floats   = list(self.previous_run.quantities["restart_random_state_floats"  ][0:self.previous_run.number_of_iterations])

    def storeResultsOfPreviousRun(self):
        # the results of the previous run can be reused too
        for row in self.output_manager.rows_of_previous_run:
            values         = dict(zip(self.output_manager.columns,row))
            if (values["status"]=="finished"):
                position   = [values[name] for name in self.search_space_manager.input_parameters_names]
                directory  = None
                if (self.job_manager is not None):
                    directory = os.path.normpath(os.path.join(self.starting_directory,values["folder"]))
                    # these samples can be among the best ones, but the files of the previous run are never deleted
                    self.job_manager.updateSamplesKeptWithAllFiles(float(values["function_value"]),[])
                self.evaluation_manager.storeResult(position,float(values["function_value"]),directory,int(values["configuration"]))

    def deleteLargeFiles(self,evaluation):
        # called when the result of the evaluation, and the best sample, are already written in the output files.
        # The failed simulations keep their files. A reused result has the files of the original sample
        if ( (self.job_manager is not None) and (evaluation.status=="finished") ):
            self.job_manager.updateSamplesKeptWithAllFiles(evaluation.function_value,[case.directory for case in evaluation.cases])

    def checkCases(self,cases_for_each_sample,input_parameters_names):
        # cases_for_each_sample is a list of dictionaries with the same keys
        cases_for_each_sample = list(cases_for_each_sample)
        if ( (len(cases_for_each_sample)==0) or any([isinstance(case,dict)==False for case in cases_for_each_sample]) ):
            raise ValueError("cases_for_each_sample must be a list of dictionaries, e.g. [{'focus_position':-1.},{'focus_position':1.}].")
        for case in cases_for_each_sample:
            if (set(case)!=set(cases_for_each_sample[0])):
                raise ValueError("all the dictionaries of cases_for_each_sample must contain the same parameters.")
            for name in case:
                if (name in input_parameters_names):
                    raise ValueError("the parameter "+str(name)+" is both in input_parameters_names and in cases_for_each_sample.")
        return cases_for_each_sample

    def getQuantitiesToSave(self):
        # quantities of the optimizer, and quantities needed only to restart
        quantities                                  = self.optimizer.getHistoryOfQuantities()
        quantities["restart_parameters"]            = json.dumps(self.parameters)
        quantities["restart_random_state_integers"] = np.array(self.random_state_integers)
        quantities["restart_random_state_floats"]   = np.array(self.random_state_floats)
        if (self.search_space_manager.has_discrete_inputs==True):
            number_of_completed_iterations          = len(self.random_state_integers)
            quantities["restart_internal_positions"]= self.optimizer.history_samples_positions_and_function_values[0:number_of_completed_iterations,:,0:self.search_space_manager.number_of_dimensions]
        return quantities

    def execute(self):
        # the simulations are launched and postprocessed inside their folders:
        # at the end, or after an interruption, go back to the initial folder
        initial_directory = os.getcwd()
        try:
            self.executeIterations()
        finally:
            os.chdir(initial_directory)

    def executeIterations(self):

        # another optimization run could have been created with a different value
        setPrintOutput(self.print_output)
        self.output_manager.start()

        first_iteration = 0
        if (self.previous_run is not None):
            first_iteration = self.previous_run.number_of_iterations
            if (self.previous_run.restore_random_state==True):
                setStateOfRandomGenerators(self.random_state_integers[-1],self.random_state_floats[-1])

        stop_before_last_iteration = False
        for iteration in range(first_iteration,self.optimizer.number_of_iterations):
            if (self.allCombinationsHaveBeenEvaluated()==True):
                stop_before_last_iteration = True
                self.output_manager.stopBeforeIteration(iteration,"all the "+str(self.search_space_manager.getNumberOfCombinations())+" combinations of the parameters have been evaluated.")
                self.optimizer.removeIterationsFromHistory(iteration)
                break

            self.output_manager.printStartOfIteration(iteration)

            # the positions explored at iteration = 0 are chosen when the optimizer is initialized
            if (iteration>0):
                # generate new samples position to explore, store position history
                self.optimizer.updateSamplesForExploration()

            # evaluate the function at the position of each sample.
            # Each result is given to the optimizer and written in the output as soon as it is available
            evaluations                  = self.optimizer.getEvaluationsToPerform(iteration,self.config_id)
            for evaluation in self.evaluation_manager.performEvaluations(evaluations):
                self.optimizer.receiveEvaluation(evaluation)
                self.output_manager.recordEvaluation(evaluation)
                self.deleteLargeFiles(evaluation)
                self.updateNumberOfFailures(evaluation)
            self.checkFailuresOfIteration(evaluations)

            # when all the results of the iteration are available, update the global optimum
            self.optimizer.updateOptimumFunctionValueAndPosition()

            # configuration number of the first sample of the next iteration
            self.config_id               = self.config_id+len(evaluations)

            integers,floats              = getStateOfRandomGenerators()
            self.random_state_integers.append(integers)
            self.random_state_floats.append(floats)

            # Diagnostic
            self.output_manager.printEndOfIteration(iteration)
            if ((iteration+1)%self.iterations_between_outputs==0):
                self.output_manager.writeOptimizerHistoryFile(self.getQuantitiesToSave())

        # adapt the hyperparameters after the last iteration, then save all the history of the optimizer
        if (stop_before_last_iteration==False):
            self.optimizer.lastAdaptationOfHyperparameters()
        self.output_manager.writeOptimizerHistoryFile(self.getQuantitiesToSave())

        self.output_manager.end()

    def allCombinationsHaveBeenEvaluated(self):
        # if all the parameters are discrete, and the results of identical samples are reused, new iterations would only repeat the same results
        if ( (self.evaluation_manager.reuse_results_of_identical_samples==False) or (self.optimization_method=="User-Defined Samples") ):
            return False
        return (self.evaluation_manager.getNumberOfAvailableResults()>=self.search_space_manager.getNumberOfCombinations())

    def updateNumberOfFailures(self,evaluation):
        if (evaluation.status=="failed"):
            self.number_of_consecutive_failures = self.number_of_consecutive_failures+1
            if (self.stop_if_a_simulation_fails==True):
                raise RuntimeError("the optimization run was stopped because an evaluation failed. Reason of the failure: "+evaluation.failure_reason+".")
        else:
            self.number_of_consecutive_failures = 0
            self.all_the_evaluations_failed     = False

    def checkFailuresOfIteration(self,evaluations):
        # stop if all the evaluations of an iteration failed, because it is probably due to an error in the input files.
        # If an iteration has less than 5 evaluations, wait until 5 consecutive failures
        if any([evaluation.status!="failed" for evaluation in evaluations]):
            return
        failure_reason = evaluations[-1].failure_reason
        if (self.number_of_consecutive_failures>=5):
            raise RuntimeError("the last "+str(self.number_of_consecutive_failures)+" evaluations failed. Reason of the last failure: "+failure_reason+".")
        # the optimizer needs at least a function value to choose the next positions
        if ( self.optimizer.uses_previous_results and self.all_the_evaluations_failed ):
            raise RuntimeError("all the evaluations until now failed. Reason of the last failure: "+failure_reason+".")

def createOptimizationRun(*args,**kwargs):
    # the arguments are the same of the class optimizationRun
    return optimizationRun(*args,**kwargs)
