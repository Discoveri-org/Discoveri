##### Author      : Francesco Massimo (Laboratoire de Physique des Gaz et des Plasmas, CNRS)
##### Purpose     : define optimizer classes 
#####               available optimization algorithms: Random Search, Particle Swarm Optimization ("classic", IAPSO, PSO-TPME), Bayesian Optimization 



import random
import numpy as np
import os,sys
from scipy.stats import qmc
import math

# this import is needed for Adaptive Particle Swarm Optimization
from .generalUtilities import *

# this import is needed for the FST Particle Swarm Optimization
from .FuzzyLogicUtilitiesForFSTPSO import *

# these imports are necessary for the Bayesian Optimization
import warnings
from scipy.stats import norm
from scipy.optimize import minimize
from sklearn.gaussian_process import GaussianProcessRegressor
from warnings import catch_warnings
from warnings import simplefilter
from sklearn.gaussian_process.kernels import Matern
from sklearn.gaussian_process.kernels import RBF
from sklearn.gaussian_process.kernels import ConstantKernel


####### Classes for samples

class Sample:
    def __init__(self):
        self.position = None
        self.velocity = None

## Inherits from the class Sample
class RandomSearchSample(Sample):
    def __init__(self, position):
        self.position = position
        self.optimum_position = position.copy()
        self.optimum_function_value = float('-inf')

## Inherits from the class Sample but has also a velocity 
class SwarmParticle(Sample):
    def __init__(self, position, velocity):
        self.position = position
        self.velocity = velocity
        self.optimum_position = position.copy()
        self.optimum_function_value = float('-inf')

class Optimizer:
    def __init__(self, name = "", number_of_samples_per_iteration = 1, number_of_dimensions = 1, search_interval = [], number_of_iterations = 1, **kwargs ):
        
        self.name                            = name                             # name of the optimizer
        self.number_of_iterations            = number_of_iterations             # maximum number of iterations
        self.number_of_samples_per_iteration = number_of_samples_per_iteration  # number of samples drawn at each iteration
        self.number_of_dimensions            = number_of_dimensions             # number of dimensions of the parameter space to explore
        self.optimizer_hyperparameters       = kwargs
        self.search_interval                 = search_interval                  # list of lists, with the boundaries of the space to explore
        self.optimum_position                = None                             # optimum position found by the optimizer, yielding the swarm_optimum_function_value
        self.optimum_function_value          = float('-inf')                    # maximum value found of the function to optimize, in all the the swarm
        self.samples                         = []                               # array containing the explored samples at the present iterations
        self.iteration_number                = 0                                # present iteration number 
        self.use_multiple_swarms             = False                            # use or not multiple swarms if Particle Swarm Optimization or FST-PSO are used
        # history of the positions traveled by the particles
        # dimension 0 : iteration
        # dimension 1 : sample number
        # dimension 2 : the first number_of_dimensions indices give the number_of_dimensions components of the isample position at that iteration,
        #               while the last index gives the value of that function found by isample at that iteration
        self.history_samples_positions_and_function_values = np.zeros(shape=(number_of_iterations,number_of_samples_per_iteration,number_of_dimensions+1)) 
        
        # this is used mostly for normalizations
        self.search_interval_size            = [self.search_interval[idim][1]-self.search_interval[idim][0] for idim in range(0,self.number_of_dimensions)]
        
        # used for optimizers with a predictive model e.g. Bayesian Optimization
        self.number_of_tests                 = 1
        self.model                           = None
        self.xi                              = 0.
        self.X                               = np.zeros(1)
        self.y                               = np.zeros(1)
        
        
        self.initialPrint(**kwargs)   
        
    def checkHyperparameters(self,available_hyperparameters):
        # raise an error if the user provided a hyperparameter that is not used by the optimizer
        for hyperparameter in self.optimizer_hyperparameters:
            if (hyperparameter not in available_hyperparameters):
                raise ValueError("'"+hyperparameter+"' is not a hyperparameter of "+self.name+". Available hyperparameters: "+", ".join(available_hyperparameters)+".")

    def initialPrint(self,**kwargs):
        printMessage("")
        printMessage("Optimizer                                = ", self.name)
        printMessage("Number of iterations                     = ",self.number_of_iterations)
        printMessage("Number of dimensions                     = ",self.number_of_dimensions)
        printMessage("Number of samples per iteration          = ",self.number_of_samples_per_iteration)
        printMessage("Search interval                          = ",self.search_interval)
        printMessage("Hyperparameters provided by the user     = ",kwargs,"\n")
    
    def updateSamplesForExploration(self):
        print("In an optimizer, you must define a way to pick new positions to explore for each sample")
    
    def operationsAfterUpdateOfOptimumFunctionValueAndPosition(self):
        pass

    def lastAdaptationOfHyperparameters(self):
        pass

    def getHistoryOfQuantities(self):
        # dictionary of the arrays to save in optimizer_history.npz, empty if the optimizer has no quantities to save
        return {}
        
    def isInsideSearchInterval(self,positions):
        # True for each row of positions inside the search interval
        lower_limits = np.array([interval[0] for interval in self.search_interval])
        upper_limits = np.array([interval[1] for interval in self.search_interval])
        return np.all((positions>=lower_limits) & (positions<=upper_limits),axis=1)

    def restartFromPreviousRun(self,previous_run):
        # continue from the last iteration of previous_run, using its positions and function values.
        # If the search interval changed, the positions outside the new one are not used to find the optimum
        number_of_previous_iterations  = previous_run.number_of_iterations
        number_of_samples_per_iteration= max([self.number_of_samples_per_iteration]+[len(samples) for samples in previous_run.positions_and_function_values])
        # the number of samples per iteration can change: the elements of the history without a sample are not defined
        self.history_samples_positions_and_function_values = np.full((self.number_of_iterations,number_of_samples_per_iteration,self.number_of_dimensions+1),np.nan)
        for sample in self.samples:
            sample.optimum_function_value = float('-inf')

        for iteration,samples_of_this_iteration in enumerate(previous_run.positions_and_function_values):
            self.history_samples_positions_and_function_values[iteration,0:len(samples_of_this_iteration),:] = samples_of_this_iteration
            is_inside                  = self.isInsideSearchInterval(samples_of_this_iteration[:,0:self.number_of_dimensions])
            for isample in range(0,len(samples_of_this_iteration)):
                index_sample           = isample%self.number_of_samples_per_iteration
                position               = samples_of_this_iteration[isample,0:self.number_of_dimensions]
                function_value         = samples_of_this_iteration[isample,self.number_of_dimensions]
                self.samples[index_sample].position[:] = position
                if ( is_inside[isample] and (function_value>self.samples[index_sample].optimum_function_value) ):
                    self.updateSampleOptimumFunctionValueAndOptimumPosition(index_sample,function_value,position)

        best_sample                    = max(self.samples,key=lambda sample:sample.optimum_function_value)
        if (best_sample.optimum_function_value==float('-inf')):
            raise ValueError("the previous run has no samples inside the new search_interval: start a new run instead.")
        self.optimum_function_value    = best_sample.optimum_function_value
        self.optimum_position          = best_sample.optimum_position
        self.iteration_number          = number_of_previous_iterations-1

        self.restoreStateFromPreviousRun(previous_run)

    def restoreStateFromPreviousRun(self,previous_run):
        # operations that depend on the optimizer
        pass

    def updateOptimumFunctionValueAndPosition(self):
        function_values_of_samples   = [sample.optimum_function_value for sample in self.samples]
        self.optimum_function_value  = max(function_values_of_samples)
        self.optimum_position        = self.samples[function_values_of_samples.index(self.optimum_function_value)].optimum_position
        
        self.operationsAfterUpdateOfOptimumFunctionValueAndPosition()
    
    def updateSamplePositionAndFunctionHistory(self,iteration,isample,function_value):
        self.history_samples_positions_and_function_values[iteration,isample,0:self.number_of_dimensions]     = self.samples[isample].position[:]
        self.history_samples_positions_and_function_values[iteration,isample,self.number_of_dimensions]       = function_value
    
    def updateSampleOptimumFunctionValueAndOptimumPosition(self,iparticle,function_value,new_optimum_position):
        self.samples[iparticle].optimum_function_value  = function_value
        self.samples[iparticle].optimum_position[:]     = new_optimum_position[:]
        
    def updateHistoryAndCheckIfFunctionValueIsBetter(self,iteration,isample,function_value):
        # store position and function value in history
        self.updateSamplePositionAndFunctionHistory(iteration,isample,function_value)
        # update the optimum value found by the individual swarm particle if necessary 
        sample = self.samples[isample]
        if function_value>sample.optimum_function_value:
            self.updateSampleOptimumFunctionValueAndOptimumPosition(isample,function_value,sample.position[:])
            
    # Optimize the acquisition function

class RandomSearch(Optimizer):
    def __init__(self, name, number_of_samples_per_iteration, number_of_dimensions, search_interval, number_of_iterations, **kwargs):
        super().__init__(name, number_of_samples_per_iteration, number_of_dimensions, search_interval, number_of_iterations, **kwargs)
        self.checkHyperparameters(["use_Halton_sequence"])

        self.seed_Halton_sequence     = np.random.randint(2**31-1)
        self.sampler_for_position     = qmc.Halton(d=self.number_of_dimensions, scramble=True, seed=self.seed_Halton_sequence)
        self.total_sample_index       = 0
        self.random_position_sequence = self.sampler_for_position.random(n=self.number_of_samples_per_iteration*self.number_of_iterations)
        
        
        default_value_use_Halton_sequence  = True
        self.use_Halton_sequence           = kwargs.get('use_Halton_sequence', default_value_use_Halton_sequence)

        # Initialize each sample
        for isample in range(self.number_of_samples_per_iteration):
            position = np.zeros(self.number_of_dimensions)
            if (self.use_Halton_sequence==True):
                # use a Halton sequence to sample more uniformly the parameter space
                for idim in range(0,self.number_of_dimensions):
                    position[idim] = self.search_interval[idim][0]+self.random_position_sequence[isample][idim]*(self.search_interval[idim][1]-self.search_interval[idim][0]) #np.random.uniform(self.search_interval[dimension][0], self.search_interval[dimension][1])
            else: 
                # do not use Halton sequence
                for idim in range(0,self.number_of_dimensions):
                    random_number  = np.random.uniform(0., 1.)
                    position[idim] = self.search_interval[idim][0]+random_number*(self.search_interval[idim][1]-self.search_interval[idim][0]) 
            random_sample          = RandomSearchSample(position) 
            self.samples.append(random_sample)
            self.total_sample_index = self.total_sample_index+1
            self.history_samples_positions_and_function_values[0,isample,0:self.number_of_dimensions] = position[:]
        
    def pseudorandomlyExtractNewPositionsToExplore(self):
        for isample in range(0,self.number_of_samples_per_iteration):
            if (self.use_Halton_sequence==True):
                # use a Halton sequence to sample more uniformly the parameter space
                for idim in range(self.number_of_dimensions):
                    # extract random number
                    self.samples[isample].position[idim] = self.search_interval[idim][0]+self.random_position_sequence[self.total_sample_index][idim]*(self.search_interval[idim][1]-self.search_interval[idim][0]) #np.random.uniform(self.search_interval[dimension][0],self.search_interval[dimension][1],1)[0]
            else:
                # do not use Halton sequence
                for idim in range(0,self.number_of_dimensions):
                    random_number                        = np.random.uniform(0., 1.)
                    self.samples[isample].position[idim] = self.search_interval[idim][0]+random_number*(self.search_interval[idim][1]-self.search_interval[idim][0]) 
            self.total_sample_index = self.total_sample_index+1
            
    def updateSamplesForExploration(self):
        # randomly choose new samples, store position history
        self.pseudorandomlyExtractNewPositionsToExplore()

    def getHistoryOfQuantities(self):
        return {"restart_seed_Halton_sequence":self.seed_Halton_sequence}

    def restoreStateFromPreviousRun(self,previous_run):
        # continue the same Halton sequence, unless a new random seed is used
        self.total_sample_index        = sum([len(samples) for samples in previous_run.positions_and_function_values])
        number_of_remaining_iterations = self.number_of_iterations-previous_run.number_of_iterations
        if (previous_run.restore_random_state==True):
            self.seed_Halton_sequence  = int(previous_run.quantities["restart_seed_Halton_sequence"])
        self.sampler_for_position      = qmc.Halton(d=self.number_of_dimensions, scramble=True, seed=self.seed_Halton_sequence)
        self.random_position_sequence  = self.sampler_for_position.random(n=self.total_sample_index+self.number_of_samples_per_iteration*number_of_remaining_iterations)

class UserDefinedSamples(Optimizer):
    # the function is evaluated at the positions provided by the user, without optimizing it
    def __init__(self, name, number_of_samples_per_iteration, number_of_dimensions, search_interval, number_of_iterations, positions, **kwargs):
        super().__init__(name, number_of_samples_per_iteration, number_of_dimensions, search_interval, number_of_iterations, **kwargs)
        self.checkHyperparameters(["positions"])

        self.positions = positions
        printMessage("Number of positions to sample            = ",len(self.positions))

        # the last iteration can have fewer samples than the others:
        # the elements of the history without a sample are not defined
        self.history_samples_positions_and_function_values[:] = np.nan

        for isample in range(0,self.number_of_samples_per_iteration):
            self.samples.append(RandomSearchSample(self.positions[isample].copy()))
            self.history_samples_positions_and_function_values[0,isample,0:self.number_of_dimensions] = self.positions[isample]

    def updateSamplesForExploration(self):
        self.iteration_number                = self.iteration_number+1
        index_first_sample                   = self.iteration_number*self.history_samples_positions_and_function_values.shape[1]
        self.number_of_samples_per_iteration = min(self.number_of_samples_per_iteration,len(self.positions)-index_first_sample)
        for isample in range(0,self.number_of_samples_per_iteration):
            self.samples[isample].position[:] = self.positions[index_first_sample+isample]

class GridSearch(Optimizer):
    def __init__(self, name, number_of_samples_per_iteration, number_of_dimensions, search_interval, number_of_iterations, **kwargs):
        super().__init__(name, number_of_samples_per_iteration, number_of_dimensions, search_interval, number_of_iterations, **kwargs)
            
        self.checkHyperparameters(["samples_per_dimension"])

        default_samples_per_dimension  = [self.number_of_samples_per_iteration]
        self.samples_per_dimension     = kwargs.get('samples_per_dimension', default_samples_per_dimension)
        
        self.samples_per_dimension     = np.asarray(self.samples_per_dimension)
        
        if ( np.size(self.samples_per_dimension) != self.number_of_dimensions):
            print("ERROR: samples_per_dimension must be a list of integers with size equal to number_of_dimensions.")
            sys.exit()
        
        if ( np.prod(self.samples_per_dimension) != self.number_of_samples_per_iteration * self.number_of_iterations  ):
            print("ERROR: the number_of_samples_per_iteration times the number_of_iterations must be equal to the product of the samples_per_dimension.")
            sys.exit()
        
        if ( np.prod(self.samples_per_dimension) % self.number_of_samples_per_iteration != 0 ):
            print("ERROR: The product of the samples_per_dimension must be a multiple of the number_of_samples_per_iteration.")
            sys.exit()
        
        printMessage("\n -- hyperparameters used by the optimizer -- ")
        printMessage("samples_per_dimension                    = ",self.samples_per_dimension)
        
        # create population of samples 
        for isample in range(self.number_of_samples_per_iteration):
            random_sample          = RandomSearchSample(np.zeros(self.number_of_dimensions))
            self.samples.append(random_sample)
        
        # fill the population with the correct position, print and save
        position_arrays_along_dimensions = [np.linspace(self.search_interval[idim][0], self.search_interval[idim][1], num=self.samples_per_dimension[idim]) for idim in range(self.number_of_dimensions)]
        mesh_grid       = np.meshgrid(*position_arrays_along_dimensions, indexing='ij')
        self.flat_mesh_grid  = np.array(mesh_grid).reshape(number_of_dimensions, -1).T; 
        for isample in range(0,self.number_of_samples_per_iteration):
            for idim in range(self.number_of_dimensions):
                self.samples[isample].position[idim]=self.flat_mesh_grid[isample, idim] 
            self.history_samples_positions_and_function_values[0,isample,0:self.number_of_dimensions] = self.samples[isample].position[:]
    
    def updateSamplesForExploration(self):
        self.iteration_number = self.iteration_number+1
        for isample in range(0,self.number_of_samples_per_iteration):
            self.samples[isample].position[:] = self.flat_mesh_grid[self.iteration_number*self.number_of_samples_per_iteration+isample]
        

    
class ParticleSwarmOptimization(Optimizer):
    # in this Optimizer, each sample is a particle of the swarm
    def __init__(self, name, number_of_samples_per_iteration, number_of_dimensions, search_interval, number_of_iterations, **kwargs):
        super().__init__(name, number_of_samples_per_iteration, number_of_dimensions, search_interval, number_of_iterations, **kwargs)
        
        available_hyperparameters      = ["boundary_conditions"]
        if (self.name=="Particle Swarm Optimization"):
            available_hyperparameters += ["c1","c2","w","w1","w2","max_speed"]
        elif (self.name=="Adaptive Particle Swarm Optimization"):
            available_hyperparameters += ["c1","c2","w","perturbation_global_best_particle","mu_min","mu_max"]
        if (self.name!="Adaptive Particle Swarm Optimization"):
            available_hyperparameters += ["use_multiple_swarms","subswarm_size","subswarms_distribution","subswarm_regrouping","iterations_beween_subswarm_regrouping"]
        self.checkHyperparameters(available_hyperparameters)

        if (self.number_of_samples_per_iteration < 2):
            print("ERROR: in any variant of Particle Swarm Optimization there should be at least two particles in the swarm,")
            print("i.e. number_of_samples_per_iteration must be at least equal to 2.")
            sys.exit()
        
        # c1 (cognitive parameter): It determines the weight or influence of the particle's personal optimum position on its velocity update
        # A higher value of c1 gives more importance to the particle's historical optimum position and encourages exploration.
        default_value_c1  = 2.
        self.c1           = kwargs.get('c1', default_value_c1)
        
        # c2 (social parameter): It determines the weight or influence of the swarm's swarm optimum position on the particle's velocity update.
        # A higher value of c2 gives more importance to the swarm optimum position and encourages its exploitation.
        default_value_c2  = 2.
        self.c2           = kwargs.get('c2', default_value_c2)
        
        if ((self.c1+self.c2)>4.):
            print("ERROR: c1+c2 must be < 4.")
            sys.exit()
        
        # maximum speed for a particle, it must be a vector with number_of_dimensions elements
        default_max_speed = np.zeros(self.number_of_dimensions)
        for idim in range(0,self.number_of_dimensions):
            default_max_speed[idim]   = 0.4*(self.search_interval[idim][1]-self.search_interval[idim][0])
                
        self.max_speed                                     = kwargs.get('max_speed', default_max_speed)
        
        # Boundary conditions for particles crossing the domain boundaries
        default_boundary_conditions   = "relocating"
        self.boundary_conditions      = kwargs.get('boundary_conditions', default_boundary_conditions)
        
        if ( (self.boundary_conditions!="relocating") and (self.boundary_conditions!="damping") ):
            print("ERROR: boundary_conditions for ",self.name,"can be either 'relocating' or 'damping' " )
            sys.exit()
            
        
        printMessage("\n -- hyperparameters used by the optimizer -- ")
        
        printMessage("boundary_conditions                      = ",self.boundary_conditions )
        
        # Choose if using multiple (almost) independent swarms searching in parallel for the optimum
        default_use_multiple_swarms   = False
        self.use_multiple_swarms      = kwargs.get('use_multiple_swarms', default_use_multiple_swarms)
        printMessage("use_multiple_swarms                      = ",self.use_multiple_swarms )
        
        # Choose if how to distribute the subswarms 
        # if "by_search_space_subdomains", each subswarm will be initially assigned to a different part of the domain
        # if "all_the_search_space", the subswarms will be distributed through the whole domain
        default_subswarms_distribution= "all_the_search_space"
        self.subswarms_distribution   = kwargs.get('subswarms_distribution', default_subswarms_distribution)
        if ( (self.subswarms_distribution!="all_the_search_space") and (self.subswarms_distribution!="search_space_subdomains") ):
            raise ValueError("subswarms_distribution can be either 'all_the_search_space' or 'search_space_subdomains'.")
        if (self.use_multiple_swarms==True):
            printMessage("subswarms_distribution                   = ",self.subswarms_distribution )
        
        default_subswarm_size         = self.number_of_samples_per_iteration
        self.number_of_subswarms      = 1
        if (self.use_multiple_swarms==True):
            self.subswarm_size        = kwargs.get('subswarm_size', default_subswarm_size)
            if (self.subswarm_size == self.number_of_samples_per_iteration):
                print("ERROR: if use_multiple_swarms=True, you have to choose a subswarm size < number_of_samples_per_iteration")
                sys.exit()
            if (self.number_of_samples_per_iteration%self.subswarm_size!=0):
                print("ERROR: subswarm_size must divide number_of_samples_per_iteration evenly")
                sys.exit()
            printMessage("subswarm_size                            = ",self.subswarm_size )
            self.number_of_subswarms  = int(self.number_of_samples_per_iteration/self.subswarm_size)
            printMessage("number_of_subswarms                      = ",self.number_of_subswarms )
        
        # If yes, the particles are randomly exchanged between subswarms every iterations_beween_subswarm_regrouping iterations
        # similarly to J.J. Liang, P.N. Suganthan, Proceedings 2005 IEEE Swarm Intelligence Symposium, 2005. SIS 2005,
        default_subswarm_regrouping   = False
        self.subswarm_regrouping      = kwargs.get('subswarm_regrouping', default_subswarm_regrouping)
        
        default_iterations_beween_subswarm_regrouping = 5
        self.iterations_beween_subswarm_regrouping    = kwargs.get('iterations_beween_subswarm_regrouping', default_iterations_beween_subswarm_regrouping)
        
        if (self.name=="Particle Swarm Optimization"):

            # "classic" version of Particle Swarm Optimization, but using an inertia term to avoid divergence
            # as described in Y. Shi, R.C. Eberhart, 1998, https://ieeexplore.ieee.org/document/69914
            # the acceleration coefficients and the inertia weight are kept constant
            
            # w (inertia weight): It controls the impact of the particle's previous velocity on the current velocity update. 
            # A higher value of w emphasizes the influence of the particle's momentum, promoting exploration.
            # On the other hand, a lower value of w emphasizes the influence of the current optimum positions, promoting exploitation.
            default_value_w  = 0.8
            self.w           = kwargs.get('w', default_value_w)
            
            if ((self.w)>1.):
                print("ERROR: w must be < 1.")
                sys.exit()
            
            # The inertia will be decreased from w1 to w2.
            # If no value for w1 and w2 is provided, the inertia will remain constant
            default_value_w1 = self.w
            self.w1          = kwargs.get('w1', default_value_w1)
            
            default_value_w2 = self.w1
            self.w2          = kwargs.get('w2', default_value_w2)
            
            
            if ( (self.w1 > 1) or (self.w2 > 1) ):
                print("ERROR: w1 and w2 should be smaller than 1")
                sys.exit()
                
            if ( self.w2 > self.w1 ):
                print("ERROR: w2 should be smaller than w")
                sys.exit()
            
            printMessage("max_speed                                = ",self.max_speed )
            printMessage("c1                                       = ",self.c1)
            printMessage("c2                                       = ",self.c2)
            printMessage("w                                        = ",self.w)
            if (self.w2 != self.w):
                printMessage("w1                                       = ",self.w1)
                printMessage("w2                                       = ",self.w2)
            printMessage("")

        elif (self.name=="Adaptive Particle Swarm Optimization"):
            # from Z.-H. Zhan, J. Zhang, Y. Li; H. S.-H. Chung
            # IEEE Transactions on Systems, Man, and Cybernetics, Part B (Cybernetics) 39, 6 (2009)
            # https://ieeexplore.ieee.org/document/4812104
            # in this version of PSO: 
            #     the c1,c2,w coefficient are adapted based on the evolutionary state of the swarm
            #     compared to the version in that reference, no fuzzy classification is used for the evolutionary state.
            #     the intervals for this classification based on the parameter f are just 
            #     Convergence: [0,0.25), Exploitation: [0.25,0.5), Exploration: [0.5,0.75), Jumping-Out: [0.75,1.)]
            
            if (self.use_multiple_swarms==True):
                print("ERROR: multiple swarms are not supported with ",self.name)
                sys.exit()
            
            # w1 (initial inertia weight)
            default_value_w    = 0.9
            self.w             = kwargs.get('w', default_value_w)
            
            if ((self.w)>1.):
                print("ERROR: w must be < 1.")
                sys.exit()
            
            self.history_w     = np.zeros(self.number_of_iterations)
            self.history_c1    = np.zeros(self.number_of_iterations)
            self.history_c2    = np.zeros(self.number_of_iterations)
            self.history_f     = np.zeros(self.number_of_iterations)
            
            self.history_w[0]  = self.w 
            self.history_c1[0] = self.c1
            self.history_c2[0] = self.c2
            self.f             = 0.      # evolutionary factor of the swarm
            
            self.history_mu    = np.zeros(self.number_of_iterations)
            
            self.history_evolutionary_state = []
            
            # if True, when the swarm evolutionary state is convergence
            # the global best particle position will be "mutated" along one random dimension
            # and the resulting mutated position will be assigned to the worst particle of the swarm. 
            # This is to avoid falling on local minima; if the new position is better than the swarm optimum position, then the swarm will be able to exit a local minimum
            default_value_perturbation_global_best_particle = True
            self.perturbation_global_best_particle = kwargs.get('perturbation_global_best_particle', default_value_perturbation_global_best_particle)
            
            # use PSO variant with state-based adaptive velocity limit strategy (PSO-SAVL)
            # described in X. Li et al., Neurocomputing 447 (2021) 64–79, https://doi.org/10.1016/j.neucom.2021.03.077
            # the maximum velocity in each dimension idim, i.e. mu*(search_space_size[idim]) will be adaptively changed
            # depending on the evolutionary state, with mu chosen within the interval [mu_min,mu_max]
            default_mu_min     = 0.4
            self.mu_min        = kwargs.get('mu_min', default_mu_min)
            
            default_mu_max     = 0.7
            self.mu_max        = kwargs.get('mu_max', default_mu_max)
            
            if ( self.mu_max < self.mu_min ):
                print("ERROR: mu_max must be larger than mu_min")
                sys.exit()
                
            self.alpha         = (1./self.mu_min) - 1.
            self.beta          = -math.log( (1./self.mu_max-1.)/self.alpha )
            
            self.mu            = self.mu_max
            self.history_mu[0] = self.mu
            
            # start with the maximum speed initially to promote exploration
            self.max_speed = np.zeros(self.number_of_dimensions)
            for idim in range(0,self.number_of_dimensions):
                self.max_speed[idim] = self.mu*(self.search_interval[idim][1]-self.search_interval[idim][0])
            
            printMessage("max_speed                                = ",self.max_speed                        )
            printMessage("c1 (initial)                             = ",self.c1                               )
            printMessage("c2 (initial)                             = ",self.c2                               )
            printMessage("w  (initial)                             = ",self.w                                )
            printMessage("perturbation_global_best_particle        = ",self.perturbation_global_best_particle)
            printMessage("mu_min                                   = ",self.mu_min                           )
            printMessage("mu_max                                   = ",self.mu_max                           )
            printMessage("")
        
        elif (self.name=="FST-PSO"):
            # Version of Particle Swarm Optimization described in
            # M. Nobile et al., Swarm and Evolutionary Computation 39 (2018) 70–85
            # where all the parameters of the PSO, independently for each particle,
            # are adapted using fuzzy rules
            
            # Parameters for the crisp values of the fuzzy rules, taken from the paper
            
            # maximum normalized distance in the multidimensional space, i.e. the diagonal of the multidimensional cube of the normalized search_interval
            self.delta_max    = max(1.,np.sqrt(self.number_of_dimensions)) # 1 if number_of_dimensions=1, sqrt(number_of_dimensions) otherwise
            self.delta1       = 0.2 * self.delta_max
            self.delta2       = 0.4 * self.delta_max
            self.delta3       = 0.6 * self.delta_max

            # inertia w
            self.w_low        = 0.3
            self.w_medium     = 0.5
            self.w_high       = 1.0

            # acceleration coefficient c1
            self.c1_low       = 0.1
            self.c1_medium    = 1.5
            self.c1_high      = 3.0

            # acceleration coefficient c2
            self.c2_low       = 1.0
            self.c2_medium    = 2.0
            self.c2_high      = 3.0

            # Minimum absolute value of velocity
            self.L_low        = 0.
            self.L_medium     = 0.001
            self.L_high       = 0.01

            # Maximum absolute value of velocity
            self.U_low        = 0.1
            self.U_medium     = 0.15
            self.U_high       = 0.2                           
            
            # arrays to store the hyperparameters for each particle and each iteration
            self.Phi_FSTPSO   = np.zeros(shape=(self.number_of_samples_per_iteration,self.number_of_iterations))
            self.delta_FSTPSO = np.zeros(shape=(self.number_of_samples_per_iteration,self.number_of_iterations))
            self.w_FSTPSO     = np.zeros(shape=(self.number_of_samples_per_iteration,self.number_of_iterations))
            self.c1_FSTPSO    = np.zeros(shape=(self.number_of_samples_per_iteration,self.number_of_iterations))
            self.c2_FSTPSO    = np.zeros(shape=(self.number_of_samples_per_iteration,self.number_of_iterations))
            self.U_FSTPSO     = np.zeros(shape=(self.number_of_samples_per_iteration,self.number_of_iterations))
            self.L_FSTPSO     = np.zeros(shape=(self.number_of_samples_per_iteration,self.number_of_iterations))
            
            
        # use scrambled Halton sampler to extract initial positions
        self.halton_sampler_position                 = qmc.Halton(d=self.number_of_dimensions, scramble=True, seed=np.random.randint(2**31-1))
        self.halton_sampler_random_position          = self.halton_sampler_position.random(n=self.number_of_samples_per_iteration)

        # Initialize each particle the swarm
        for iparticle in range(0,self.number_of_samples_per_iteration):
            position = np.zeros(self.number_of_dimensions)
            velocity = np.zeros(self.number_of_dimensions)
            
            for idim in range(0,self.number_of_dimensions):
                # use a scrambled Halton sequence to sample more uniformly the parameter space
                position[idim] = self.search_interval[idim][0]+self.halton_sampler_random_position[iparticle][idim]*self.search_interval_size[idim] #np.random.uniform(search_interval[dimension][0], search_interval[dimension][1])
                # use initial velocity proportional to the search_space size in this dimension
                velocity[idim] = self.max_speed[idim]*np.random.uniform(-1, 1)
                particle       = SwarmParticle(position,velocity)
            
            self.samples.append(particle)
                
            self.history_samples_positions_and_function_values[0,iparticle,0:self.number_of_dimensions] = position[:]
            self.samples[iparticle].optimum_position[:]                                                 = position[:]
            del position, velocity
            
        self.particles_indices_in_subswarm = []
        if (self.use_multiple_swarms==True):
            # first dimension: iteration number
            # second dimension: number of swarm
            # third dimension: the coordinates of the optimum position for that swarm at that iteration + the corresponding function value
            self.history_subswarm_optimum_position_and_optimum_function_values = np.zeros(shape=(self.number_of_iterations,self.number_of_subswarms,self.number_of_dimensions+1))
            if (self.subswarms_distribution=="all_the_search_space"):
                for iswarm in range(0,self.number_of_subswarms):
                    self.particles_indices_in_subswarm.append(np.asarray([iswarm*self.subswarm_size+iparticle for iparticle in range(0,self.subswarm_size) ]))
            elif (self.subswarms_distribution=="search_space_subdomains"):
                for iswarm in range(0,self.number_of_subswarms):
                    self.particles_indices_in_subswarm.append(np.asarray([iswarm+iparticle*self.number_of_subswarms for iparticle in range(0,self.subswarm_size) ]))

            self.updateSubswarmIndexOfParticles()

        # history of the velocity and of the subswarm of each particle
        # first dimension: iteration, second dimension: particle
        self.history_velocity       = np.zeros(shape=(self.number_of_iterations,self.number_of_samples_per_iteration,self.number_of_dimensions))
        self.history_subswarm_index = np.zeros(shape=(self.number_of_iterations,self.number_of_samples_per_iteration),dtype=int)
        self.number_of_adaptations  = 0
        self.saveVelocityAndSubswarmIndexInHistory()

    def updateParticlePositionAndVelocity(self):    
        
        if (self.name == "Particle Swarm Optimization"):
            self.w = self.w1-(self.w1-self.w2)/(self.number_of_iterations+1)*(self.iteration_number)
        
        for iparticle in range(0,self.number_of_samples_per_iteration):
            
            if (self.use_multiple_swarms == False ):
                # choose as global best position the best one from the entire swarm
                global_best_position = self.optimum_position
            elif (self.use_multiple_swarms == True ):
                # choose as global best position the best one from the particle's subswarm
                subswarm_index       = self.subswarm_index_of_particle[iparticle]
                global_best_position = self.history_subswarm_optimum_position_and_optimum_function_values[self.iteration_number,subswarm_index,0:self.number_of_dimensions]
                
            if (self.name != "FST-PSO"): # not using the Fuzzy Self Tuning PSO
                
                for idim in range(self.number_of_dimensions):
                    # extract two random numbers
                    r1                  = random.random()
                    r2                  = random.random()
                    # compute cognitive velocity, based on the individual particle's exploration
                    cognitive_velocity  = self.c1 * r1 * (self.samples[iparticle].optimum_position[idim] - self.samples[iparticle].position[idim])
                    # compute social velocity, based on the swarm exploration
                    social_velocity     = self.c2 * r2 * (global_best_position[idim] - self.samples[iparticle].position[idim])
                    # update velocity
                    self.samples[iparticle].velocity[idim] = self.w * self.samples[iparticle].velocity[idim] + cognitive_velocity + social_velocity    
                    # limit the velocity to the interval [-max_speed,max_speed]
                    self.samples[iparticle].velocity[idim] = np.clip(self.samples[iparticle].velocity[idim],-self.max_speed[idim],self.max_speed[idim])
                # Update individual particle position
                self.samples[iparticle].position += self.samples[iparticle].velocity
            
            else: # using the Fuzzy Self Tuning PSO, each parameter for the particles (w,c1,c2,L,u) is adaptively changed at each iteration
            
                for idim in range(self.number_of_dimensions):
                    # extract two random numbers
                    r1                  = random.random()
                    r2                  = random.random()
                    # compute cognitive velocity, based on the individual particle's exploration
                    cognitive_velocity  = self.c1_FSTPSO[iparticle,self.iteration_number] * r1 * (self.samples[iparticle].optimum_position[idim] - self.samples[iparticle].position[idim])
                    # compute social velocity, based on the swarm exploration
                    social_velocity     = self.c2_FSTPSO[iparticle,self.iteration_number] * r2 * (global_best_position[idim] - self.samples[iparticle].position[idim])
                    # update velocity
                    self.samples[iparticle].velocity[idim] = self.w_FSTPSO[iparticle,self.iteration_number] * self.samples[iparticle].velocity[idim] + cognitive_velocity + social_velocity    
                    # limit the absolute value of velocity to the interval [L,U]
                    min_absolute_value_velocity = self.L_FSTPSO[iparticle,self.iteration_number]*self.search_interval_size[idim]
                    max_absolute_value_velocity = self.U_FSTPSO[iparticle,self.iteration_number]*self.search_interval_size[idim]
                    self.samples[iparticle].velocity[idim] = np.sign(self.samples[iparticle].velocity[idim])*np.clip(np.abs(self.samples[iparticle].velocity[idim]),min_absolute_value_velocity,max_absolute_value_velocity)
                # Update individual particle position
                self.samples[iparticle].position += self.samples[iparticle].velocity
                            
            # Boundary condition on position:
            for idim in range(self.number_of_dimensions):
                if ((self.samples[iparticle].position[idim] < self.search_interval[idim][0]) or (self.samples[iparticle].position[idim] > self.search_interval[idim][1])):
                    if (self.boundary_conditions=="relocating"):
                        # if the particle exits the search_interval in one of its position coordinates,
                        # reassign that coordinate randomly within the search_interval boundaries;
                        # don't change the velocity
                        self.samples[iparticle].position[idim] = self.search_interval[idim][0]+np.random.uniform(0., 1.)*(self.search_interval[idim][1]-self.search_interval[idim][0])
                    elif (self.boundary_conditions=="damping"):
                        # if the particle exits the search_interval in one of its position coordinates,
                        # reassign that coordinate at the search_interval boundary that was crossed;
                        # the velocity is inverted and multiplied by a random number within [0,1)
                        self.samples[iparticle].velocity[idim] = -np.random.uniform(0., 1.)*self.samples[iparticle].velocity[idim]
                        if   (self.samples[iparticle].position[idim] < self.search_interval[idim][0]):
                            self.samples[iparticle].position[idim] = self.search_interval[idim][0]
                        elif (self.samples[iparticle].position[idim] > self.search_interval[idim][1]):
                            self.samples[iparticle].position[idim] = self.search_interval[idim][1]
                   
        if ((self.use_multiple_swarms == True) and (self.subswarm_regrouping==True) and (self.iteration_number!=0) and ((self.iteration_number+1)%self.iterations_beween_subswarm_regrouping==0)):
            self.regroup_subswarms()
    
    def updateSamplesForExploration(self):
        if (self.name=="Adaptive Particle Swarm Optimization"):
            self.evaluateEvolutionStateAndAdaptHyperparameters()
        if (self.name=="FST-PSO"):
            self.FSTPSOAdaptationOfHyperparameters()
        # update position and velocity of particles, store position history
        self.updateParticlePositionAndVelocity()
        self.iteration_number      = self.iteration_number+1
        self.number_of_adaptations = self.iteration_number
        self.saveVelocityAndSubswarmIndexInHistory()
        
    def evaluateEvolutionStateAndAdaptHyperparameters(self):
        
        # Vectorized version 
        normalized_distances = np.zeros((self.number_of_samples_per_iteration, self.number_of_samples_per_iteration))
        for i in range(self.number_of_samples_per_iteration):
            for j in range(self.number_of_samples_per_iteration):
                if j != i:
                    normalized_distances[i, j] = normalized_euclidean_distance(
                        self.samples[i].position,
                        self.samples[j].position,
                        np.asarray(self.search_interval_size)
                    )
        sum_distances = np.sum(normalized_distances, axis=1)
        average_distance_from_other_particles = sum_distances / (self.number_of_samples_per_iteration - 1)
        
        # compute average distance from the other particles of the globally best particle
        index_globally_best_particle = np.argmax(self.history_samples_positions_and_function_values[self.iteration_number,:,self.number_of_dimensions])
        d_g                         = average_distance_from_other_particles[index_globally_best_particle]
        
        # compute evolutionary factor f
        d_min  = np.amin(average_distance_from_other_particles)
        d_max  = np.amax(average_distance_from_other_particles)
        self.f = (d_g-d_min)/(d_max-d_min+1e-15) # add a small constant to avoid division by 0.
        self.history_f[self.iteration_number] = self.f

        # simple evaluation of the evolutionary state, without the transition rule of the original paper
        self.evolutionary_state = evolutionary_state(self.f)
        
        # set inertia weight based on evolutionary factor f
        self.w = 1. / (1. + 1.5 * np.exp(-2.6 * self.f))
        
        # change acceleration coefficients based on the evolutionary state of the swarm
        delta = 0.05*(1+np.random.random())
        
        if self.evolutionary_state == 1: # Exploration
            self.c1 = self.c1 + delta
            self.c2 = self.c2 - delta
        elif self.evolutionary_state == 2: # Exploitation
            self.c1 = self.c1 + 0.5 * delta
            self.c2 = self.c2 - 0.5 * delta
        elif self.evolutionary_state == 3: # Convergence
            self.c1 = self.c1 + 0.5 * delta
            self.c2 = self.c2 + 0.5 * delta
        elif self.evolutionary_state == 4: # Jumping Out
            self.c1 = self.c1 - delta
            self.c2 = self.c2 + delta
            
        self.c1 = max(1.5, min(2.5, self.c1))
        self.c2 = max(1.5, min(2.5, self.c2))
        
        if (self.c1 + self.c2) > 4.0:
            sum_c1_c2 = self.c1 + self.c2
            self.c1   = 4.0 * self.c1 / sum_c1_c2
            self.c2   = 4.0 * self.c2 / sum_c1_c2
            
        # change the maximum speed following X. Li et al., Neurocomputing 447 (2021) 64–79, https://doi.org/10.1016/j.neucom.2021.03.077
        self.mu = (  1. / ( 1.+self.alpha*np.exp(-self.beta*self.f) ) )
        
        for idim in range(0,self.number_of_dimensions):
            self.max_speed[idim] = self.mu*(self.search_interval[idim][1]-self.search_interval[idim][0])
            
        # store some history of the varying terms    
        self.history_c1[self.iteration_number] = self.c1
        self.history_c2[self.iteration_number] = self.c2
        self.history_w [self.iteration_number] = self.w
        self.history_mu[self.iteration_number] = self.mu
        self.history_evolutionary_state.append(self.evolutionary_state)
        
        if ( (self.perturbation_global_best_particle==True) and ( self.evolutionary_state == 3) ): # if the swarm is at convergence and perturbation is activated
        
            # find the particle with worst function value
            index_worst_particle      = np.argmin(self.history_samples_positions_and_function_values[self.iteration_number,:,self.number_of_dimensions])
            
            # find the particle with the best function value
            index_best_particle       = np.argmax(self.history_samples_positions_and_function_values[self.iteration_number,:,self.number_of_dimensions])
            position_best_particle    = self.samples[index_best_particle].position[:]
            
            # randomly draw the index of the coordinate to mutate 
            index_dimension_to_mutate = random.randint(0, self.number_of_dimensions-1)
            
            # standard deviation of the gaussian for the mutation
            sigma_max                 = 1.0 
            sigma_min                 = 0.1
            rms_width_mutation        = sigma_max-(self.iteration_number+2)*(sigma_max-sigma_min)/self.number_of_iterations
            rms_width_mutation        = rms_width_mutation*(self.search_interval_size[index_dimension_to_mutate])
            
            # start from the best particle position
            # generate new coordinates until one is found within the search_interval in that dimension,
            # by adding to this best position a float drawn from a Gaussian distribution
            candidate_mutated_coordinate = float('-inf')
            while ( (candidate_mutated_coordinate > self.search_interval[index_dimension_to_mutate][1]) \
                or (candidate_mutated_coordinate < self.search_interval[index_dimension_to_mutate][0]) ):
                candidate_mutated_coordinate = position_best_particle[index_dimension_to_mutate]+rms_width_mutation*np.random.normal(0, 1, 1)[0]
            
            # and substitute this mutated position to the position of the worst particle of the swarm
            # do not change its velocity
            self.samples[index_worst_particle].position[:]                         = position_best_particle[:]
            self.samples[index_worst_particle].position[index_dimension_to_mutate] = candidate_mutated_coordinate

    def lastAdaptationOfHyperparameters(self):
        if (self.name=="Adaptive Particle Swarm Optimization"):
            self.evaluateEvolutionStateAndAdaptHyperparameters()
        if (self.name=="FST-PSO"):
            self.FSTPSOAdaptationOfHyperparameters()
        self.number_of_adaptations = self.number_of_iterations

    def getHistoryOfQuantities(self):
        # for each array the first dimension is the iteration, the second one (if present) is the particle.
        # The hyperparameters are adapted after each iteration, just before the next one:
        # during the run, their arrays have one iteration less than the velocity
        number_of_explored_iterations       = self.iteration_number+1
        quantities                          = {}
        quantities["velocity"]              = self.history_velocity[0:number_of_explored_iterations]
        if (self.use_multiple_swarms==True):
            quantities["subswarm_index"]    = self.history_subswarm_index[0:number_of_explored_iterations]
        if (self.name=="Adaptive Particle Swarm Optimization"):
            quantities["evolutionary_factor_f"] = self.history_f [0:self.number_of_adaptations]
            quantities["w"]                 = self.history_w [0:self.number_of_adaptations]
            quantities["c1"]                = self.history_c1[0:self.number_of_adaptations]
            quantities["c2"]                = self.history_c2[0:self.number_of_adaptations]
            quantities["mu"]                = self.history_mu[0:self.number_of_adaptations]
        if (self.name=="FST-PSO"):
            quantities["Phi"]               = self.Phi_FSTPSO  [:,0:self.number_of_adaptations].T
            quantities["delta"]             = self.delta_FSTPSO[:,0:self.number_of_adaptations].T
            quantities["w"]                 = self.w_FSTPSO    [:,0:self.number_of_adaptations].T
            quantities["c1"]                = self.c1_FSTPSO   [:,0:self.number_of_adaptations].T
            quantities["c2"]                = self.c2_FSTPSO   [:,0:self.number_of_adaptations].T
            quantities["L"]                 = self.L_FSTPSO    [:,0:self.number_of_adaptations].T
            quantities["U"]                 = self.U_FSTPSO    [:,0:self.number_of_adaptations].T
        return quantities

    def restoreStateFromPreviousRun(self,previous_run):
        quantities                      = previous_run.quantities
        number_of_previous_iterations   = previous_run.number_of_iterations
        # the hyperparameters are adapted just before computing the new positions
        self.number_of_adaptations      = number_of_previous_iterations-1

        lower_limits                    = np.array([interval[0] for interval in self.search_interval])
        upper_limits                    = np.array([interval[1] for interval in self.search_interval])
        self.history_velocity[0:number_of_previous_iterations] = quantities["velocity"][0:number_of_previous_iterations]
        for iparticle,particle in enumerate(self.samples):
            particle.velocity[:]        = self.history_velocity[self.iteration_number,iparticle]
            # if the search interval changed, move to its boundary the particles that are outside
            particle.position[:]        = np.clip(particle.position,lower_limits,upper_limits)
            if (particle.optimum_function_value==float('-inf')):
                particle.optimum_position[:] = particle.position

        history                         = self.history_samples_positions_and_function_values
        if (self.use_multiple_swarms==True):
            # find the optimum of each subswarm, without the positions outside the search interval
            function_values             = history[0:number_of_previous_iterations,:,self.number_of_dimensions].copy()
            for iteration in range(0,number_of_previous_iterations):
                self.iteration_number                       = iteration
                self.history_subswarm_index[iteration]      = quantities["subswarm_index"][iteration]
                for iswarm in range(0,self.number_of_subswarms):
                    self.particles_indices_in_subswarm[iswarm] = np.flatnonzero(self.history_subswarm_index[iteration]==iswarm)
                is_outside                                  = (self.isInsideSearchInterval(history[iteration,:,0:self.number_of_dimensions])==False)
                history[iteration,is_outside,self.number_of_dimensions] = float('-inf')
                self.operationsAfterUpdateOfOptimumFunctionValueAndPosition()
            history[0:number_of_previous_iterations,:,self.number_of_dimensions] = function_values
            self.updateSubswarmIndexOfParticles()
            # a subswarm without an optimum uses the one of the entire swarm
            for optimum_of_subswarm in self.history_subswarm_optimum_position_and_optimum_function_values[self.iteration_number]:
                if (optimum_of_subswarm[self.number_of_dimensions]==float('-inf')):
                    optimum_of_subswarm[0:self.number_of_dimensions] = self.optimum_position

        if ( (self.name=="Adaptive Particle Swarm Optimization") and (self.number_of_adaptations>0) ):
            for history_quantity,name in [(self.history_f,"evolutionary_factor_f"),(self.history_w,"w"),(self.history_c1,"c1"),(self.history_c2,"c2"),(self.history_mu,"mu")]:
                history_quantity[0:self.number_of_adaptations] = quantities[name][0:self.number_of_adaptations]
            self.history_evolutionary_state = [evolutionary_state(f) for f in self.history_f[0:self.number_of_adaptations]]
            self.c1                     = self.history_c1[self.number_of_adaptations-1]
            self.c2                     = self.history_c2[self.number_of_adaptations-1]

        if (self.name=="FST-PSO"):
            for history_quantity,name in [(self.Phi_FSTPSO,"Phi"),(self.delta_FSTPSO,"delta"),(self.w_FSTPSO,"w"),(self.c1_FSTPSO,"c1"),(self.c2_FSTPSO,"c2"),(self.L_FSTPSO,"L"),(self.U_FSTPSO,"U")]:
                history_quantity[:,0:self.number_of_adaptations] = quantities[name][0:self.number_of_adaptations].T
            self.FSTPSO_worst_function_value = np.amin(history[0:number_of_previous_iterations,:,self.number_of_dimensions])

    def saveVelocityAndSubswarmIndexInHistory(self):
        for iparticle in range(0,self.number_of_samples_per_iteration):
            self.history_velocity[self.iteration_number,iparticle,:] = self.samples[iparticle].velocity[:]
        if (self.use_multiple_swarms==True):
            self.history_subswarm_index[self.iteration_number,:]     = self.subswarm_index_of_particle[:]

    def computePhiFSTPSO(self,iparticle):
        # normalized improvement as described in M. Nobile et al., Swarm and Evolutionary Computation 39 (2018) 70–85
        # updated to follow the definition of version FST-PSO2b of their library
        
        # at the first iteration the particles have not moved yet
        if (self.iteration_number == 0):
            return 0.

        # compute distance_factor
        present_position                                   = self.samples[iparticle].position
        past_position                                      = self.history_samples_positions_and_function_values[self.iteration_number-1,iparticle,0:self.number_of_dimensions]
        normalized_distance_present_past_position          = normalized_euclidean_distance(present_position,past_position,self.search_interval_size)
        distance_factor                                    = normalized_distance_present_past_position/self.delta_max
        
        # compute improvement_factor
        function_improvement_factor = 0.
        present_function_value      = min(-self.history_samples_positions_and_function_values[self.iteration_number,iparticle,self.number_of_dimensions],-self.FSTPSO_worst_function_value)
        past_function_value         = min(-self.history_samples_positions_and_function_values[self.iteration_number-1,iparticle,self.number_of_dimensions],-self.FSTPSO_worst_function_value)
        
        if ( abs(self.optimum_function_value-self.FSTPSO_worst_function_value) == 0 ):
            print("ERROR: division by zero in Phi calculation.")
            print(" This can only happen if the function value of all the particles at the first iteration is zero")
            sys.exit()
        else:
            function_improvement_factor = (present_function_value-past_function_value)/abs(self.optimum_function_value-self.FSTPSO_worst_function_value)
                                                                                                        
        return distance_factor*function_improvement_factor
        
    def FSTPSOAdaptationOfHyperparameters(self):
        for iparticle in range(0,self.number_of_samples_per_iteration):
            
            if (self.use_multiple_swarms == False ):
                # choose as global best position the best one from the entire swarm
                global_best_position = self.optimum_position
            else:
                # choose as global best position the best one from the particle's subswarm
                subswarm_index       = self.subswarm_index_of_particle[iparticle]
                global_best_position = self.history_subswarm_optimum_position_and_optimum_function_values[self.iteration_number,subswarm_index,0:self.number_of_dimensions]
                
                
            # normalized distance between the particle and the optimum
            self.delta_FSTPSO[iparticle,self.iteration_number] = normalized_euclidean_distance(self.samples[iparticle].position,global_best_position,self.search_interval_size)
                                                           
            self.Phi_FSTPSO[iparticle,self.iteration_number]   = self.computePhiFSTPSO(iparticle)
                                                                                   
            self.w_FSTPSO[iparticle,self.iteration_number],  \
            self.c1_FSTPSO[iparticle,self.iteration_number], \
            self.c2_FSTPSO[iparticle,self.iteration_number], \
            self.L_FSTPSO[iparticle,self.iteration_number],  \
            self.U_FSTPSO[iparticle,self.iteration_number]   \
            = self.FSTPSO_adapt_hyperparameters( \
                                            self.delta_FSTPSO[iparticle,self.iteration_number],\
                                            self.Phi_FSTPSO[iparticle,self.iteration_number]\
                                               )

    def FSTPSO_adapt_hyperparameters(self,delta,phi):
        # Dictionaries for the membership functions 
        phi_membership   = {                                                                              \
                            'worse'  : membership_phi_worse(phi),                                         \
                            'same'  : membership_phi_same  (phi),                                         \
                            'better': membership_phi_better(phi)                                          \
                           }
                           
                           
        delta_membership = {                                                                              \
                            'same': membership_delta_same(delta, self.delta1, self.delta2),               \
                            'near': membership_delta_near(delta, self.delta1, self.delta2, self.delta3),  \
                            'far' : membership_delta_far (delta, self.delta2, self.delta3, self.delta_max)\
                            }
                            
        # inertia w      
        weight_low           = phi_membership  ['worse' ] + delta_membership['same']
        weight_medium        = phi_membership  ['same'  ] + delta_membership['near']
        weight_high          = phi_membership  ['better'] + delta_membership['far' ]
        
        w  = (weight_low * self.w_low + weight_medium * self.w_medium + weight_high * self.w_high) / (weight_low + weight_medium + weight_high)
        
        # acceleration coefficient c1
        weight_low           = delta_membership['far'   ]
        weight_medium        = phi_membership  ['worse' ] + phi_membership  ['same'] + delta_membership['same'] + delta_membership['near']
        weight_high          = phi_membership  ['better']
        c1 = (weight_low * self.c1_low + weight_medium * self.c1_medium + weight_high * self.c1_high) / (weight_low + weight_medium + weight_high)
        
        # acceleration coefficient c2
        weight_low           = phi_membership  ['better'] + delta_membership['near']
        weight_medium        = phi_membership  ['same'  ] + delta_membership['same']
        weight_high          = phi_membership  ['worse' ] + delta_membership['far' ]
        c2 = (weight_low * self.c2_low + weight_medium * self.c2_medium + weight_high * self.c2_high) / (weight_low + weight_medium + weight_high)

        # minimum absolute value of velocity L
        weight_low           = phi_membership  ['same'  ] + phi_membership['better'] + delta_membership['far']
        weight_medium        = delta_membership['same'  ] + delta_membership['near']
        weight_high          = phi_membership  ['worse' ]
        L  = (weight_low * self.L_low + weight_medium * self.L_medium + weight_high * self.L_high) / (weight_low + weight_medium + weight_high)
        
        # maximum absolute value of velocity U 
        weight_low           = delta_membership['same'  ]
        weight_medium        = phi_membership  ['same'  ] + phi_membership['better'] + delta_membership['near']
        weight_high          = phi_membership  ['worse' ] +  delta_membership['far']
        U  = (weight_low * self.U_low + weight_medium * self.U_medium + weight_high * self.U_high) / (weight_low + weight_medium + weight_high)    
        
        return w,c1,c2,L,U
        
    def updateSubswarmIndexOfParticles(self):
        # for each particle, store the index of the subswarm it belongs to
        self.subswarm_index_of_particle = np.zeros(self.number_of_samples_per_iteration,dtype=int)
        for iswarm in range(0,self.number_of_subswarms):
            self.subswarm_index_of_particle[self.particles_indices_in_subswarm[iswarm]] = iswarm

    def regroup_subswarms(self):
        # Similarly to J.J. Liang, P.N. Suganthan, Proceedings 2005 IEEE Swarm Intelligence Symposium, 2005. SIS 2005,
        # the particles are redistributed randomly among the swarms periodically.
        # The particles keep their index, position and individual optimum, only the subswarm they belong to changes
        
        
        # assign the shuffled particle indices to the subswarms
        shuffled_particle_indices = list(range(self.number_of_samples_per_iteration))
        random.shuffle(shuffled_particle_indices)
        for iswarm in range(0,self.number_of_subswarms):
            self.particles_indices_in_subswarm[iswarm] = np.sort(shuffled_particle_indices[iswarm*self.subswarm_size:(iswarm+1)*self.subswarm_size])
        self.updateSubswarmIndexOfParticles()

        for iparticle in range(0,self.number_of_samples_per_iteration):
            # reset the velocity
            for idim in range(0,self.number_of_dimensions):
                self.samples[iparticle].velocity[idim] = random.uniform(-1, 1)*self.search_interval_size[idim]
                
                # limit the absolute value of velocity
                if (self.name != "FST-PSO"):
                    self.samples[iparticle].velocity[idim] = np.clip(self.samples[iparticle].velocity[idim],-self.max_speed[idim],self.max_speed[idim])
                else:
                    # limit the absolute value of velocity to the interval [L,U]
                    min_absolute_value_velocity = self.L_FSTPSO[iparticle,self.iteration_number]*self.search_interval_size[idim]
                    max_absolute_value_velocity = self.U_FSTPSO[iparticle,self.iteration_number]*self.search_interval_size[idim]
                    self.samples[iparticle].velocity[idim] = np.sign(self.samples[iparticle].velocity[idim])*np.clip(np.abs(self.samples[iparticle].velocity[idim]),min_absolute_value_velocity,max_absolute_value_velocity)
    
    def operationsAfterUpdateOfOptimumFunctionValueAndPosition(self):
        
        if (self.use_multiple_swarms==True):
            if (self.iteration_number==0):
                for iswarm in range(0,self.number_of_subswarms):
                    # find best particle in subswarm
                    index_best_particle_in_subswarm = \
                    np.argmax(self.history_samples_positions_and_function_values[0,self.particles_indices_in_subswarm[iswarm],self.number_of_dimensions])
                    # find corresponding index in global swarm
                    index_best_particle_in_swarm = self.particles_indices_in_subswarm[iswarm][index_best_particle_in_subswarm]
                    # store its position and function value as best ones in the subswarm
                    self.history_subswarm_optimum_position_and_optimum_function_values[0,iswarm,:] \
                    = self.history_samples_positions_and_function_values[0,index_best_particle_in_swarm,:]
            else: # store only if the subswarm best value is better than the previous one
                for iswarm in range(0,self.number_of_subswarms):
                    # find best particle in subswarm
                    index_best_particle_in_subswarm = \
                    np.argmax(self.history_samples_positions_and_function_values[self.iteration_number,self.particles_indices_in_subswarm[iswarm],self.number_of_dimensions])
                    # find corresponding index in global swarm
                    index_best_particle_in_swarm = self.particles_indices_in_subswarm[iswarm][index_best_particle_in_subswarm]
                    # store its position and function value as best ones in the subswarm, only if the subswarm best value is better than the previous one
                    if (self.history_samples_positions_and_function_values[self.iteration_number,index_best_particle_in_swarm,self.number_of_dimensions] >self.history_subswarm_optimum_position_and_optimum_function_values[self.iteration_number-1,iswarm,self.number_of_dimensions]):
                        self.history_subswarm_optimum_position_and_optimum_function_values[self.iteration_number,iswarm,:] = self.history_samples_positions_and_function_values[self.iteration_number,index_best_particle_in_swarm,:]
                    else:
                        self.history_subswarm_optimum_position_and_optimum_function_values[self.iteration_number,iswarm,:] = self.history_subswarm_optimum_position_and_optimum_function_values[self.iteration_number-1,iswarm,:]
                #sys.exit()
        
        # compute the worst function value for FSTO
        if (self.name == "FST-PSO"):
            if (self.iteration_number==0):
                self.FSTPSO_worst_function_value = np.amin(self.history_samples_positions_and_function_values[self.iteration_number,:,self.number_of_dimensions])
            else:
                present_worst_function_value     = np.amin(self.history_samples_positions_and_function_values[self.iteration_number,:,self.number_of_dimensions])
                self.FSTPSO_worst_function_value = min(self.FSTPSO_worst_function_value,present_worst_function_value)


class BayesianOptimization(Optimizer):
    def __init__(self, name, number_of_samples_per_iteration, number_of_dimensions, search_interval, number_of_iterations, **kwargs):
        super().__init__(name, number_of_samples_per_iteration, number_of_dimensions, search_interval, number_of_iterations, **kwargs)
        
        self.checkHyperparameters(["number_of_tests","nu","length_scale","length_scale_bounds","xi","number_of_initial_random_samples","use_Halton_sequence"])

        # Implementation of Bayesian Optimization based on a Matern Kernel (see https://scikit-learn.org/stable/modules/generated/sklearn.gaussian_process.kernels.Matern.html)
        ### Define the regression model with a Gaussian process
        self.number_of_tests,self.nu,self.length_scale,self.length_scale_bounds,self.xi,\
        self.kernel,self.model,self.XsamplesChosenWithSurrogateModel \
        = initializePredictiveModelForOptimization(number_of_samples_to_choose=self.number_of_samples_per_iteration,number_of_dimensions=self.number_of_dimensions,**kwargs)
        
        printMessage("\n -- hyperparameters used by the optimizer -- ")
        printMessage("number_of_tests                          = ",self.number_of_tests)
        printMessage("nu                                       = ",self.nu)
        printMessage("length_scale                             = ",self.length_scale)
        printMessage("length_scale_bounds                      = ",self.length_scale_bounds)

        # the first iteration can have a number of samples different from the others, to have more data to build the first model
        self.number_of_samples_after_first_iteration = self.number_of_samples_per_iteration
        self.number_of_initial_random_samples        = kwargs.get('number_of_initial_random_samples', self.number_of_samples_per_iteration)
        if ( (int(self.number_of_initial_random_samples)!=self.number_of_initial_random_samples) or (self.number_of_initial_random_samples<1) ):
            raise ValueError("number_of_initial_random_samples must be an integer larger than 0.")
        self.number_of_initial_random_samples        = int(self.number_of_initial_random_samples)
        self.number_of_samples_per_iteration         = self.number_of_initial_random_samples
        if (self.number_of_initial_random_samples!=self.number_of_samples_after_first_iteration):
            # the elements of the history without a sample are not defined
            maximum_number_of_samples                = max(self.number_of_initial_random_samples,self.number_of_samples_after_first_iteration)
            self.history_samples_positions_and_function_values = np.full((self.number_of_iterations,maximum_number_of_samples,self.number_of_dimensions+1),np.nan)

        default_value_use_Halton_sequence            = True
        self.use_Halton_sequence                     = kwargs.get('use_Halton_sequence', default_value_use_Halton_sequence)

        printMessage("number_of_initial_random_samples         = ",self.number_of_initial_random_samples)
        printMessage("use_Halton_sequence                      = ",self.use_Halton_sequence)
        printMessage("")
        
        
        # Initial random samples, with coordinates between 0 and 1
        self.halton_sampler_position   = qmc.Halton(d=self.number_of_dimensions, scramble=True, seed=np.random.randint(2**31-1))
        if (self.use_Halton_sequence==True):
            # use a Halton sequence to sample more uniformly the parameter space
            initial_random_positions   = self.halton_sampler_position.random(n=self.number_of_samples_per_iteration)
        else:
            initial_random_positions   = np.random.uniform(size=(self.number_of_samples_per_iteration,self.number_of_dimensions))
        
        
        # NOTE: X is normalized by the search_interval_size in each dimension
        self.X = np.zeros(shape=(self.number_of_samples_per_iteration, self.number_of_dimensions)) # all normalized positions explored by the Bayesian Optimization
        self.y = np.zeros((self.number_of_samples_per_iteration,1))                                # all the function values found by the Bayesian Optimization
        # Initialize each sample
        for isample in range(self.number_of_samples_per_iteration):
            position = np.zeros(self.number_of_dimensions)
            for idim in range(0,self.number_of_dimensions):
                position[idim]       = search_interval[idim][0]+initial_random_positions[isample][idim]*(search_interval[idim][1]-search_interval[idim][0]) #np.random.uniform(self.search_interval[dimension][0], self.search_interval[dimension][1])
                self.X[isample,idim] = position[idim]/self.search_interval_size[idim] # normalize data
            random_sample            = RandomSearchSample(position) 
            self.samples.append(random_sample)
            self.history_samples_positions_and_function_values[0,isample,0:self.number_of_dimensions] = position[:]
    
    def maximizeAcquisitionFunction(self,model,X):
        # find the normalized position where the acquisition function is maximum
        lower_limits = np.array([interval[0]/size for interval,size in zip(self.search_interval,self.search_interval_size)])
        upper_limits = np.array([interval[1]/size for interval,size in zip(self.search_interval,self.search_interval_size)])

        # evaluate the acquisition function at random test points and pick the best one
        X_test       = np.random.uniform(lower_limits,upper_limits,size=(self.number_of_tests,self.number_of_dimensions))
        # after a restart, some data can be outside the search interval: they are not used to find the best value
        X            = X[np.all((X>=lower_limits) & (X<=upper_limits),axis=1)]
        scores       = np.ravel(getExpectedImprovementAcquisitionFunctionResult(model,X_test,X,self.xi))
        best_x_test  = X_test[np.argmax(scores)]
        best_score   = np.max(scores)
        if not (best_score > 0.):
            return best_x_test

        # starting from this point, find the nearest local maximum with a gradient-based method.
        # The acquisition function is normalized to have values of the order of 1
        def functionToMinimize(x):
            return -np.ravel(getExpectedImprovementAcquisitionFunctionResult(model,x.reshape(1,-1),X,self.xi))[0]/best_score
        result       = minimize(functionToMinimize,best_x_test,method="L-BFGS-B",bounds=list(zip(lower_limits,upper_limits)))
        if (result.fun < -1.):
            return np.clip(result.x,lower_limits,upper_limits)
        return best_x_test

    def chooseNewPositionsToExplore(self):
        # The samples are chosen one after the other with the Kriging Believer method, described in
        # D. Ginsbourger, R. Le Riche, L. Carraro, Computational Intelligence in Expensive Optimization Problems, 131 (2010):
        # after choosing a sample, its function value is assumed equal to the prediction of the surrogate model,
        # to choose the next sample of the same iteration far enough from it.
        # The predicted values are used only here, they are not added to the data self.X, self.y
        model = self.model
        X     = self.X
        y     = self.y
        for isample in range(0,self.number_of_samples_per_iteration):
            new_x = self.maximizeAcquisitionFunction(model,X)
            self.XsamplesChosenWithSurrogateModel[isample,:] = new_x

            if (isample < self.number_of_samples_per_iteration-1):
                predicted_function_value,_ = predictFunctionValueWithSurrogateModel(model,new_x.reshape(1,-1))
                X     = np.vstack((X,new_x))
                y     = np.vstack((y,np.ravel(predicted_function_value)[0]))
                # keep the kernel parameters found with the real data.
                # alpha is added to the diagonal of the kernel matrix, for the numerical stability with nearby points
                model = GaussianProcessRegressor(kernel=self.model.kernel_,optimizer=None,normalize_y=True,alpha=1e-8).fit(X,y)

        # denormalize because XsamplesChosenWithSurrogateModel is normalized, but the positions are not
        for isample in range(0,self.number_of_samples_per_iteration):
            for idim in range(0,self.number_of_dimensions):
                position_coordinate                  = self.XsamplesChosenWithSurrogateModel[isample,idim]*self.search_interval_size[idim]
                # avoid positions outside the search interval due to the finite precision
                self.samples[isample].position[idim] = np.clip(position_coordinate,self.search_interval[idim][0],self.search_interval[idim][1])

    def updateSamplesForExploration(self):
        # after the first iteration, the number of samples is the one chosen by the user for each iteration
        self.number_of_samples_per_iteration = self.number_of_samples_after_first_iteration
        while (len(self.samples)<self.number_of_samples_per_iteration):
            self.samples.append(RandomSearchSample(np.zeros(self.number_of_dimensions)))
        # pick new samples
        self.chooseNewPositionsToExplore()
        self.iteration_number = self.iteration_number+1
    
    def restoreStateFromPreviousRun(self,previous_run):
        # fit the regressor model to all the previous data, including those outside the search interval
        previous_samples = np.vstack(previous_run.positions_and_function_values)
        self.X           = previous_samples[:,0:self.number_of_dimensions]/np.asarray(self.search_interval_size)
        self.y           = previous_samples[:,self.number_of_dimensions].reshape(-1,1)
        self.model.fit(self.X, self.y)

    def operationsAfterUpdateOfOptimumFunctionValueAndPosition(self):
        # fit the regressor model to the data X,y 
        # IMPORTANT: X is normalized
        if self.iteration_number == 0: # if it is the first iteration
            # fit to the initial observation
            for isample in range(0,self.number_of_samples_per_iteration):
                self.y[isample] = self.history_samples_positions_and_function_values[self.iteration_number,isample,self.number_of_dimensions]
            self.model.fit(self.X, self.y)
        else: # if it is one of the next iterations
            # add the new samples to the dataset
            for isample in range(0,self.number_of_samples_per_iteration):
                self.X = np.vstack((self.X, self.samples[isample].position/np.asarray(self.search_interval_size)))
                self.y = np.vstack((self.y, self.history_samples_positions_and_function_values[self.iteration_number,isample,self.number_of_dimensions]))
            # fit to the whole dataset including the new observations
            self.model.fit(self.X, self.y)
            
class GeneticAlgorithm(Optimizer):
    def __init__(self, name, number_of_samples_per_iteration, number_of_dimensions, search_interval, number_of_iterations, **kwargs):
        super().__init__(name, number_of_samples_per_iteration, number_of_dimensions, search_interval, number_of_iterations, **kwargs)
        self.checkHyperparameters(["crossover_extension","probability_of_mutation","mutation_distribution_index"])

        # Genetic algorithm for real parameters, where:
        # - the parents are chosen with binary tournaments, and the new population is made of the best elements
        #   among the previous population and its children, as in K. Deb et al.,
        #   IEEE Transactions on Evolutionary Computation 6, 182 (2002), here with only one function to optimize
        # - the crossover is the blend crossover BLX-alpha of L. J. Eshelman and J. D. Schaffer,
        #   Foundations of Genetic Algorithms 2, 187 (1993)
        # - the mutation is the polynomial mutation described in K. Deb and D. Deb,
        #   International Journal of Artificial Intelligence and Soft Computing 4, 1 (2014)
        #
        # The samples are the children generated at the present iteration,
        # thus the function is never evaluated again for the elements of the population that survive.

        if (self.number_of_samples_per_iteration < 3):
            raise ValueError("number_of_samples_per_iteration must be at least equal to 3 for the Genetic Algorithm.")

        default_crossover_extension         = 0.5
        self.crossover_extension            = kwargs.get('crossover_extension', default_crossover_extension)
        if (self.crossover_extension < 0.):
            raise ValueError("crossover_extension must be larger than or equal to 0.")

        # on average, one coordinate of each child is mutated
        default_probability_of_mutation     = 1./self.number_of_dimensions
        self.probability_of_mutation        = kwargs.get('probability_of_mutation', default_probability_of_mutation)
        if ( (self.probability_of_mutation < 0.) or (self.probability_of_mutation > 1.) ):
            raise ValueError("probability_of_mutation must be between 0. and 1.")

        default_mutation_distribution_index = 20.
        self.mutation_distribution_index    = kwargs.get('mutation_distribution_index', default_mutation_distribution_index)
        if (self.mutation_distribution_index < 0.):
            raise ValueError("mutation_distribution_index must be larger than or equal to 0.")

        printMessage("\n -- hyperparameters used by the optimizer -- ")
        printMessage("crossover_extension                      = ",self.crossover_extension)
        printMessage("probability_of_mutation                  = ",self.probability_of_mutation)
        printMessage("mutation_distribution_index              = ",self.mutation_distribution_index)
        printMessage("")

        self.lower_limits               = np.array([interval[0] for interval in self.search_interval],dtype=float)
        self.upper_limits               = np.array([interval[1] for interval in self.search_interval],dtype=float)

        # population from which the parents are chosen, ordered from the best element to the worst
        self.population_positions       = np.zeros(shape=(0,self.number_of_dimensions))
        self.population_function_values = np.zeros(0)

        # use a Halton sequence to sample more uniformly the parameter space at the first iteration
        halton_sampler_position         = qmc.Halton(d=self.number_of_dimensions, scramble=True, seed=np.random.randint(2**31-1))
        halton_sampler_random_position  = halton_sampler_position.random(n=self.number_of_samples_per_iteration)
        for isample in range(0,self.number_of_samples_per_iteration):
            position                    = self.lower_limits+halton_sampler_random_position[isample]*(self.upper_limits-self.lower_limits)
            self.samples.append(RandomSearchSample(position))
            self.history_samples_positions_and_function_values[0,isample,0:self.number_of_dimensions] = position[:]

    def operationsAfterUpdateOfOptimumFunctionValueAndPosition(self):
        self.updatePopulation()

    def updateSamplesForExploration(self):
        for isample in range(0,self.number_of_samples_per_iteration):
            index_parent_1,index_parent_2    = self.chooseParents()
            child_position                   = self.crossover(self.population_positions[index_parent_1],self.population_positions[index_parent_2])
            self.samples[isample].position[:] = self.mutation(child_position)
        self.iteration_number = self.iteration_number+1

    def updatePopulation(self):
        # add the samples of the present iteration to the population, then keep only the best elements
        self.addSamplesToPopulation(self.history_samples_positions_and_function_values[self.iteration_number,0:self.number_of_samples_per_iteration])

    def restoreStateFromPreviousRun(self,previous_run):
        # the population is made of the best samples of the previous iterations, inside the search interval
        previous_samples                = np.vstack(previous_run.positions_and_function_values)
        self.addSamplesToPopulation(previous_samples[self.isInsideSearchInterval(previous_samples[:,0:self.number_of_dimensions])])
        if (len(self.population_positions)<3):
            raise ValueError("the previous run must have at least 3 samples inside the new search_interval to restart the Genetic Algorithm.")

    def addSamplesToPopulation(self,samples_of_this_iteration):
        positions                       = np.vstack((self.population_positions,samples_of_this_iteration[:,0:self.number_of_dimensions]))
        function_values                 = np.append(self.population_function_values,samples_of_this_iteration[:,self.number_of_dimensions])
        indices_best_elements           = np.argsort(-function_values,kind="stable")[0:self.number_of_samples_per_iteration]
        self.population_positions       = positions[indices_best_elements]
        self.population_function_values = function_values[indices_best_elements]

    def chooseParents(self):
        # binary tournament: two random elements of the population are compared, the best one becomes a parent.
        # The population is ordered, thus the best element is the one with the smallest index
        population_size    = len(self.population_positions)
        index_parent_1     = min(np.random.choice(population_size,size=2,replace=False))
        index_parent_2     = index_parent_1
        while (index_parent_2==index_parent_1):
            index_parent_2 = min(np.random.choice(population_size,size=2,replace=False))
        return index_parent_1,index_parent_2

    def crossover(self,position_parent_1,position_parent_2):
        # each coordinate of the child is uniformly distributed in an interval that contains the coordinates of the parents,
        # extended on each side by crossover_extension times their distance
        extension              = self.crossover_extension*np.abs(position_parent_1-position_parent_2)
        lower_limits_crossover = np.maximum(np.minimum(position_parent_1,position_parent_2)-extension,self.lower_limits)
        upper_limits_crossover = np.minimum(np.maximum(position_parent_1,position_parent_2)+extension,self.upper_limits)
        return np.random.uniform(lower_limits_crossover,upper_limits_crossover)

    def mutation(self,position):
        # polynomial mutation: small displacements are more probable than large ones,
        # and the mutated coordinates always remain in the search interval
        search_interval_size       = self.upper_limits-self.lower_limits
        exponent                   = self.mutation_distribution_index+1.
        for idim in range(0,self.number_of_dimensions):
            if (np.random.rand() < self.probability_of_mutation):
                random_number      = np.random.rand()
                if (random_number < 0.5): # displacement towards the lower limit
                    normalized_distance_from_limit = (position[idim]-self.lower_limits[idim])/search_interval_size[idim]
                    normalized_displacement        = (2.*random_number+(1.-2.*random_number)*(1.-normalized_distance_from_limit)**exponent)**(1./exponent)-1.
                else:                     # displacement towards the upper limit
                    normalized_distance_from_limit = (self.upper_limits[idim]-position[idim])/search_interval_size[idim]
                    normalized_displacement        = 1.-(2.*(1.-random_number)+(2.*random_number-1.)*(1.-normalized_distance_from_limit)**exponent)**(1./exponent)
                position[idim]     = position[idim]+normalized_displacement*search_interval_size[idim]
        # avoid positions outside the search interval due to the finite precision
        return np.clip(position,self.lower_limits,self.upper_limits)

class CMAES(Optimizer):
    def __init__(self, name, number_of_samples_per_iteration, number_of_dimensions, search_interval, number_of_iterations, **kwargs):
        super().__init__(name, number_of_samples_per_iteration, number_of_dimensions, search_interval, number_of_iterations, **kwargs)
        self.checkHyperparameters(["initial_step_size"])

        # Covariance Matrix Adaptation Evolution Strategy,
        # introduced in N. Hansen and A. Ostermeier, Evolutionary Computation 9, 159 (2001).
        # The formulas and the default coefficients are those of N. Hansen, arXiv:1604.00772,
        # without the optional negative weights.
        #
        # The samples are drawn from a Gaussian distribution, whose mean, step size and covariance matrix
        # are adapted after each iteration using the best half of the samples.
        # The distribution is defined in the normalized search space, where each coordinate is between 0 and 1.

        if (self.number_of_samples_per_iteration < 4):
            raise ValueError("number_of_samples_per_iteration must be at least equal to 4 for CMA-ES.")

        default_initial_step_size       = 0.3
        self.initial_step_size          = kwargs.get('initial_step_size', default_initial_step_size)
        if ( (self.initial_step_size <= 0.) or (self.initial_step_size > 1.) ):
            raise ValueError("initial_step_size must be larger than 0. and smaller than or equal to 1.")

        printMessage("\n -- hyperparameters used by the optimizer -- ")
        printMessage("initial_step_size                        = ",self.initial_step_size)
        printMessage("")

        self.lower_limits               = np.array([interval[0] for interval in self.search_interval],dtype=float)
        self.upper_limits               = np.array([interval[1] for interval in self.search_interval],dtype=float)

        # weights of the best samples, in decreasing order
        self.number_of_selected_samples = self.number_of_samples_per_iteration//2
        ranks                           = np.arange(1,self.number_of_selected_samples+1)
        weights                         = np.log((self.number_of_samples_per_iteration+1.)/2.)-np.log(ranks)
        self.weights                    = weights/np.sum(weights)
        # effective number of selected samples
        self.mu_eff                     = 1./np.sum(self.weights**2)

        # coefficients for the adaptation of the step size
        self.c_sigma                    = (self.mu_eff+2.)/(self.number_of_dimensions+self.mu_eff+5.)
        self.damping_sigma              = 1.+2.*max(0.,np.sqrt((self.mu_eff-1.)/(self.number_of_dimensions+1.))-1.)+self.c_sigma
        # mean norm of a vector drawn from a Gaussian distribution with unit covariance matrix
        self.mean_norm_random_vector    = np.sqrt(self.number_of_dimensions)*(1.-1./(4.*self.number_of_dimensions)+1./(21.*self.number_of_dimensions**2))

        # coefficients for the adaptation of the covariance matrix
        self.c_c                        = (4.+self.mu_eff/self.number_of_dimensions)/(self.number_of_dimensions+4.+2.*self.mu_eff/self.number_of_dimensions)
        self.c_1                        = 2./((self.number_of_dimensions+1.3)**2+self.mu_eff)
        self.c_mu                       = min(1.-self.c_1,2.*(self.mu_eff-2.+1./self.mu_eff)/((self.number_of_dimensions+2.)**2+self.mu_eff))

        # initial distribution: its mean is in the central part of the search space, its covariance matrix is the identity matrix
        self.mean                       = np.random.uniform(0.2,0.8,size=self.number_of_dimensions)
        self.step_size                  = self.initial_step_size
        self.covariance_matrix          = np.eye(self.number_of_dimensions)
        # weighted averages of the displacements of the mean in the previous iterations
        self.path_sigma                 = np.zeros(self.number_of_dimensions)
        self.path_c                     = np.zeros(self.number_of_dimensions)

        # distribution used to draw the samples of each iteration
        self.history_mean               = np.zeros(shape=(self.number_of_iterations,self.number_of_dimensions))
        self.history_step_size          = np.zeros(self.number_of_iterations)
        self.history_covariance_matrix  = np.zeros(shape=(self.number_of_iterations,self.number_of_dimensions,self.number_of_dimensions))

        # quantities adapted at the end of each iteration, needed only to restart from that iteration
        self.history_for_restart        = {"mean"             :np.zeros(shape=(self.number_of_iterations,self.number_of_dimensions)),
                                           "step_size"        :np.zeros(self.number_of_iterations),
                                           "covariance_matrix":np.zeros(shape=(self.number_of_iterations,self.number_of_dimensions,self.number_of_dimensions)),
                                           "path_sigma"       :np.zeros(shape=(self.number_of_iterations,self.number_of_dimensions)),
                                           "path_c"           :np.zeros(shape=(self.number_of_iterations,self.number_of_dimensions))}

        for isample in range(0,self.number_of_samples_per_iteration):
            self.samples.append(RandomSearchSample(np.zeros(self.number_of_dimensions)))
        self.drawSamples()
        for isample in range(0,self.number_of_samples_per_iteration):
            self.history_samples_positions_and_function_values[0,isample,0:self.number_of_dimensions] = self.samples[isample].position[:]

    def operationsAfterUpdateOfOptimumFunctionValueAndPosition(self):
        self.adaptDistribution()
        for name in self.history_for_restart:
            self.history_for_restart[name][self.iteration_number] = getattr(self,name)

    def restoreStateFromPreviousRun(self,previous_run):
        number_of_previous_iterations    = previous_run.number_of_iterations
        for name in self.history_for_restart:
            self.history_for_restart[name][0:number_of_previous_iterations] = previous_run.quantities["restart_"+name][0:number_of_previous_iterations]
            setattr(self,name,self.history_for_restart[name][self.iteration_number].copy())
        for history_quantity,name in [(self.history_mean,"mean"),(self.history_step_size,"step_size"),(self.history_covariance_matrix,"covariance_matrix")]:
            history_quantity[0:number_of_previous_iterations] = previous_run.quantities[name][0:number_of_previous_iterations]

        if (previous_run.parameters["search_interval"]!=np.asarray(self.search_interval,dtype=float).tolist()):
            # express the distribution in the new normalized search space
            previous_limits              = np.array(previous_run.parameters["search_interval"])
            previous_size                = previous_limits[:,1]-previous_limits[:,0]
            ratio_of_sizes               = previous_size/(self.upper_limits-self.lower_limits)
            eigenvalues,eigenvectors     = self.computeEigenvaluesAndEigenvectors()
            previous_square_root         = np.dot(eigenvectors*np.sqrt(eigenvalues),eigenvectors.T)
            self.covariance_matrix       = self.covariance_matrix*np.outer(ratio_of_sizes,ratio_of_sizes)
            eigenvalues,eigenvectors     = self.computeEigenvaluesAndEigenvectors()
            inverse_square_root          = np.dot(eigenvectors/np.sqrt(eigenvalues),eigenvectors.T)
            self.path_sigma              = np.dot(inverse_square_root,ratio_of_sizes*np.dot(previous_square_root,self.path_sigma))
            self.path_c                  = ratio_of_sizes*self.path_c
            # the mean must be inside the new search interval, and the width of the distribution smaller than its size
            mean                         = previous_limits[:,0]+self.mean*previous_size
            self.mean                    = np.clip((mean-self.lower_limits)/(self.upper_limits-self.lower_limits),0.,1.)
            self.step_size               = min(self.step_size,1./np.sqrt(np.max(np.diag(self.covariance_matrix))))

    def updateSamplesForExploration(self):
        self.iteration_number = self.iteration_number+1
        self.drawSamples()

    def drawSamples(self):
        search_interval_size        = self.upper_limits-self.lower_limits
        eigenvalues,eigenvectors    = self.computeEigenvaluesAndEigenvectors()
        maximum_number_of_draws     = 100
        for isample in range(0,self.number_of_samples_per_iteration):
            # a sample outside the search interval is drawn again
            for idraw in range(0,maximum_number_of_draws):
                random_vector       = np.random.normal(size=self.number_of_dimensions)
                normalized_position = self.mean+self.step_size*np.dot(eigenvectors,np.sqrt(eigenvalues)*random_vector)
                if ( np.all(normalized_position>=0.) and np.all(normalized_position<=1.) ):
                    break
            # if all the draws are outside the search interval, the last one is moved to its boundary
            normalized_position     = np.clip(normalized_position,0.,1.)
            self.samples[isample].position[:] = np.clip(self.lower_limits+normalized_position*search_interval_size,self.lower_limits,self.upper_limits)

        # store the distribution, using the units of the search interval for the mean and the covariance matrix
        self.history_mean             [self.iteration_number] = self.lower_limits+self.mean*search_interval_size
        self.history_step_size        [self.iteration_number] = self.step_size
        self.history_covariance_matrix[self.iteration_number] = self.step_size**2*self.covariance_matrix*np.outer(search_interval_size,search_interval_size)

    def computeEigenvaluesAndEigenvectors(self):
        eigenvalues,eigenvectors = np.linalg.eigh(self.covariance_matrix)
        # avoid negative or null eigenvalues due to the finite precision
        return np.maximum(eigenvalues,1e-14*np.max(eigenvalues)),eigenvectors

    def adaptDistribution(self):
        # stop the adaptation when the width of the distribution is near the finite precision
        maximum_width             = np.sqrt(np.max(np.diag(self.covariance_matrix)))
        if (self.step_size*maximum_width < 1e-12):
            return

        # choose the best samples of the present iteration
        samples_of_this_iteration = self.history_samples_positions_and_function_values[self.iteration_number,0:self.number_of_samples_per_iteration]
        indices_best_samples      = np.argsort(-samples_of_this_iteration[:,self.number_of_dimensions],kind="stable")[0:self.number_of_selected_samples]
        normalized_positions      = (samples_of_this_iteration[indices_best_samples,0:self.number_of_dimensions]-self.lower_limits)/(self.upper_limits-self.lower_limits)

        # displacements from the mean, normalized by the step size
        displacements             = (normalized_positions-self.mean)/self.step_size
        mean_displacement         = np.dot(self.weights,displacements)

        # the new mean is the weighted average of the best samples
        self.mean                 = self.mean+self.step_size*mean_displacement

        # inverse of the square root of the covariance matrix
        eigenvalues,eigenvectors  = self.computeEigenvaluesAndEigenvectors()
        inverse_square_root       = np.dot(eigenvectors/np.sqrt(eigenvalues),eigenvectors.T)

        # weighted average of the displacements of the mean, used to adapt the step size
        self.path_sigma           = (1.-self.c_sigma)*self.path_sigma \
                                   +np.sqrt(self.c_sigma*(2.-self.c_sigma)*self.mu_eff)*np.dot(inverse_square_root,mean_displacement)
        norm_path_sigma           = np.linalg.norm(self.path_sigma)

        # weighted average of the displacements of the mean, used to adapt the covariance matrix.
        # The last displacement is not added if path_sigma is too large
        normalization_path_sigma  = np.sqrt(1.-(1.-self.c_sigma)**(2*(self.iteration_number+1)))
        h_sigma                   = float(norm_path_sigma/normalization_path_sigma < (1.4+2./(self.number_of_dimensions+1.))*self.mean_norm_random_vector)
        self.path_c               = (1.-self.c_c)*self.path_c+h_sigma*np.sqrt(self.c_c*(2.-self.c_c)*self.mu_eff)*mean_displacement

        # adapt the covariance matrix with path_c and with the displacements of the best samples
        coefficient_old_matrix    = 1.-self.c_1-self.c_mu+(1.-h_sigma)*self.c_1*self.c_c*(2.-self.c_c)
        self.covariance_matrix    = coefficient_old_matrix*self.covariance_matrix \
                                   +self.c_1 *np.outer(self.path_c,self.path_c)   \
                                   +self.c_mu*np.dot(displacements.T*self.weights,displacements)

        # increase the step size if the displacements of the mean have similar directions, decrease it otherwise.
        # The width of the distribution is kept smaller than the search interval
        self.step_size            = self.step_size*np.exp(self.c_sigma/self.damping_sigma*(norm_path_sigma/self.mean_norm_random_vector-1.))
        maximum_width             = np.sqrt(np.max(np.diag(self.covariance_matrix)))
        self.step_size            = min(self.step_size,1./maximum_width)

    def getHistoryOfQuantities(self):
        # for each array the first dimension is the iteration
        number_of_explored_iterations   = self.iteration_number+1
        quantities                      = {}
        quantities["mean"]              = self.history_mean             [0:number_of_explored_iterations]
        quantities["step_size"]         = self.history_step_size        [0:number_of_explored_iterations]
        quantities["covariance_matrix"] = self.history_covariance_matrix[0:number_of_explored_iterations]
        for name in self.history_for_restart:
            quantities["restart_"+name] = self.history_for_restart[name][0:number_of_explored_iterations]
        return quantities
