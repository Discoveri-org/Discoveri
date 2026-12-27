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
from optimizerClasses import *
from jobManagerClass import *
from outputManagerClass import *
from previousRunClass import *
from generalUtilities import *



class optimizationRun:
    def __init__(self, starting_directory=None, home_directory="", command_to_launch_jobs="",
                 name_log_file_simulations="", word_marking_end_of_simulation_in_log_file="",
                 path_executable="", path_input_namelist="", name_input_namelist="",
                 path_submission_script="", path_second_submission_script="",
                 optimization_method="", number_of_samples_per_iteration=None, number_of_dimensions=None, search_interval=None,
                 number_of_iterations=None,time_to_wait_for_iteration_results = 1.,
                 input_parameters_names=[],use_test_function=None,test_function=None,simulation_postprocessing_function=None,iterations_between_outputs=1,random_seed=None,
                 iterations_between_prints=1,print_samples_coordinates=False,restart_from=None,restart_iteration=None,**kwargs):
                 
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
            if (len(search_interval)!=positions.shape[1]):
                raise ValueError("positions contains "+str(positions.shape[1])+" parameters, but search_interval contains "+str(len(search_interval))+" intervals.")
            for idim in range(0,positions.shape[1]):
                if ( np.any(positions[:,idim]<search_interval[idim][0]) or np.any(positions[:,idim]>search_interval[idim][1]) ):
                    raise ValueError("some positions are outside search_interval in the dimension "+str(idim)+".")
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

        # the number of dimensions is the number of intervals in search_interval
        if (number_of_dimensions is None):
            number_of_dimensions = len(search_interval)
        if (number_of_dimensions != len(search_interval)):
            raise ValueError("number_of_dimensions is "+str(number_of_dimensions)+", but search_interval contains "+str(len(search_interval))+" intervals.")
        if ( (len(input_parameters_names)!=0) and (len(input_parameters_names)!=number_of_dimensions) ):
            raise ValueError("input_parameters_names must contain a name for each of the "+str(number_of_dimensions)+" dimensions.")

        if (len(input_parameters_names)==0):
            input_parameters_names = ["dimension_"+str(idim) for idim in range(0,number_of_dimensions)]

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
        
        self.running_jobs                = []
        self.list_configurations         = []   
        
        
        self.optimization_method         = optimization_method
        
        # Initialize classes
        self.optimizer     = None
        self.job_manager   = None


        # Initialize job manager object
        self.job_manager = jobManager( starting_directory = self.starting_directory, home_directory = home_directory, \
                                  command_to_launch_jobs = command_to_launch_jobs, \
                                  name_log_file_simulations = name_log_file_simulations, \
                                  word_marking_end_of_simulation_in_log_file = word_marking_end_of_simulation_in_log_file, \
                                  path_executable = path_executable, \
                                  path_input_namelist = path_input_namelist, \
                                  name_input_namelist = name_input_namelist, \
                                  path_submission_script = path_submission_script, \
                                  path_second_submission_script = path_second_submission_script,\
                                  time_to_wait_for_iteration_results = time_to_wait_for_iteration_results,\
                                  input_parameters_names=input_parameters_names,\
                                  use_test_function=use_test_function,\
                                  test_function=test_function,\
                                  simulation_postprocessing_function=simulation_postprocessing_function,\
                                  iterations_between_outputs=iterations_between_outputs )

        if (self.optimization_method   == "Random Search"):
            # initialize a Random Search
            self.optimizer             = RandomSearch         (name=optimization_method,                                      \
                                                              number_of_samples_per_iteration=number_of_samples_per_iteration, number_of_dimensions=number_of_dimensions,         \
                                                              search_interval=search_interval, number_of_iterations=number_of_iterations, \
                                                              **kwargs )
        elif (self.optimization_method == "User-Defined Samples"):
            # evaluate the function at the positions defined by the user
            self.optimizer             = UserDefinedSamples   (name=optimization_method,                                      \
                                                              number_of_samples_per_iteration=number_of_samples_per_iteration, number_of_dimensions=number_of_dimensions,         \
                                                              search_interval=search_interval, number_of_iterations=number_of_iterations, \
                                                              **kwargs )
        elif (self.optimization_method == "Grid Search"):
            # initialize a Grid Search
            self.optimizer             = GridSearch           (name=optimization_method,                                      \
                                                              number_of_samples_per_iteration=number_of_samples_per_iteration, number_of_dimensions=number_of_dimensions,         \
                                                              search_interval=search_interval, number_of_iterations=number_of_iterations, \
                                                              **kwargs )
                                                              
        elif (self.optimization_method == "Bayesian Optimization"):
            # initialize a Bayesian Optimizer
            self.optimizer             = BayesianOptimization (name=optimization_method,                                      \
                                                              number_of_samples_per_iteration=number_of_samples_per_iteration, number_of_dimensions=number_of_dimensions,         \
                                                              search_interval=search_interval, number_of_iterations=number_of_iterations, \
                                                              **kwargs )
        elif (self.optimization_method == "Particle Swarm Optimization"):
            # initialize a swarm of particles, "classic" version of the Particle Swarm Optimization
            self.optimizer             = ParticleSwarmOptimization(name=optimization_method,                                  \
                                                              number_of_samples_per_iteration=number_of_samples_per_iteration, number_of_dimensions=number_of_dimensions,         \
                                                              search_interval=search_interval, number_of_iterations=number_of_iterations, \
                                                              **kwargs )
                                                              
                                                              
        elif (self.optimization_method == "Adaptive Particle Swarm Optimization"):
            # initialize a swarm of particles, version of the Particle Swarm Optimization
            # where the hyperparameters of the swarm are automatically tuned during the optimization
            self.optimizer             = ParticleSwarmOptimization(name=optimization_method,                                  \
                                                              number_of_samples_per_iteration=number_of_samples_per_iteration, number_of_dimensions=number_of_dimensions,         \
                                                              search_interval=search_interval, number_of_iterations=number_of_iterations, \
                                                              **kwargs )
                                                              
        elif (self.optimization_method == "FST-PSO"):
            # initialize a swarm of particles, version of the Particle Swarm Optimization
            # where the hyperparameters of each particle are automatically tuned during the optimization
            self.optimizer             = ParticleSwarmOptimization(name=optimization_method,                                  \
                                                              number_of_samples_per_iteration=number_of_samples_per_iteration, number_of_dimensions=number_of_dimensions,         \
                                                              search_interval=search_interval, number_of_iterations=number_of_iterations, \
                                                              **kwargs )
                                                              
        elif (self.optimization_method == "Genetic Algorithm"):
            # initialize a Genetic Algorithm
            self.optimizer             = GeneticAlgorithm     (name=optimization_method,                                      \
                                                              number_of_samples_per_iteration=number_of_samples_per_iteration, number_of_dimensions=number_of_dimensions,         \
                                                              search_interval=search_interval, number_of_iterations=number_of_iterations, \
                                                              **kwargs )

        elif (self.optimization_method == "CMA-ES"):
            # initialize a Covariance Matrix Adaptation Evolution Strategy
            self.optimizer             = CMAES                (name=optimization_method,                                      \
                                                              number_of_samples_per_iteration=number_of_samples_per_iteration, number_of_dimensions=number_of_dimensions,         \
                                                              search_interval=search_interval, number_of_iterations=number_of_iterations, \
                                                              **kwargs )

        else:
            print("Error, the optimization_method must be either 'User-Defined Samples', 'Grid Search', 'Random Search', 'Bayesian Optimization', 'Particle Swarm Optimization', 'Adaptive Particle Swarm Optimization', 'FST-PSO', 'Genetic Algorithm' or 'CMA-ES' \n")
            sys.exit()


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
            self.config_id             = self.output_manager.first_configuration_id
            self.random_state_integers = list(self.previous_run.quantities["restart_random_state_integers"][0:self.previous_run.number_of_iterations])
            self.random_state_floats   = list(self.previous_run.quantities["restart_random_state_floats"  ][0:self.previous_run.number_of_iterations])

    def getQuantitiesToSave(self):
        # quantities of the optimizer, and quantities needed only to restart
        quantities                                  = self.optimizer.getHistoryOfQuantities()
        quantities["restart_parameters"]            = json.dumps(self.parameters)
        quantities["restart_random_state_integers"] = np.array(self.random_state_integers)
        quantities["restart_random_state_floats"]   = np.array(self.random_state_floats)
        return quantities

    def execute(self):

        self.output_manager.start()

        first_iteration = 0
        if (self.previous_run is not None):
            first_iteration = self.previous_run.number_of_iterations
            if (self.previous_run.restore_random_state==True):
                setStateOfRandomGenerators(self.random_state_integers[-1],self.random_state_floats[-1])

        for iteration in range(first_iteration,self.optimizer.number_of_iterations):
            self.output_manager.printStartOfIteration(iteration)

            # the positions explored at iteration = 0 are chosen when the optimizer is initialized
            if (iteration>0):
                # generate new samples position to explore, store position history
                self.optimizer.updateSamplesForExploration()

            self.running_jobs            = []
            self.list_configurations     = []

            # Launching the simulations - one simulation corresponding to each sample
            for isample in range(0,self.optimizer.number_of_samples_per_iteration):
                input_parameters         = self.optimizer.samples[isample].position
                if (self.job_manager.use_test_function==False): # samples are made of simulations
                    # launch the simulation corresponding to isample
                    new_simulation_directory, configuration_parameters = self.job_manager.launchSimulation(self.config_id,input_parameters)
                    # add simulation to list of jobs, store information for later use
                    self.running_jobs.append(new_simulation_directory)
                    self.list_configurations.append(new_simulation_directory+", "+configuration_parameters+" \n")
                else: # samples are evaluated with a test function
                    configuration_parameters = self.job_manager.generateConfigurationToWriteOnNamelist(input_parameters,self.optimizer.number_of_dimensions)
                    self.list_configurations.append(getConfigurationName(self.config_id)+": "+configuration_parameters+" \n")

                # increase the configuration number
                self.config_id           = self.config_id+1

            # Check if the simulations launched in this iteration have finished
            # and analyse all of them until all are finished
            # then, update the global optimum
            self.job_manager.performFunctionEvaluations(self.optimizer,self.output_manager,self.list_configurations,iteration)

            integers,floats              = getStateOfRandomGenerators()
            self.random_state_integers.append(integers)
            self.random_state_floats.append(floats)

            # Diagnostic
            self.output_manager.printEndOfIteration(iteration)
            if ((iteration+1)%self.iterations_between_outputs==0):
                self.output_manager.writeOptimizerHistoryFile(self.getQuantitiesToSave())

        # adapt the hyperparameters after the last iteration, then save all the history of the optimizer
        self.optimizer.lastAdaptationOfHyperparameters()
        self.output_manager.writeOptimizerHistoryFile(self.getQuantitiesToSave())

        self.output_manager.end()

def createOptimizationRun(*args,**kwargs):
    # the arguments are the same of the class optimizationRun
    return optimizationRun(*args,**kwargs)
