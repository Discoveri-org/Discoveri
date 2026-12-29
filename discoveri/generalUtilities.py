##### Author      : Francesco Massimo (Laboratoire de Physique des Gaz et des Plasmas, CNRS)
##### Purpose     : utilities (minor or essential) for the optimization process


import os,sys
import time
import random
import numpy as np

# these imports are necessary for the Bayesian Optimization
import warnings
from scipy.stats import norm
from sklearn.gaussian_process import GaussianProcessRegressor
from warnings import catch_warnings
from warnings import simplefilter
from sklearn.gaussian_process.kernels import Matern
from sklearn.gaussian_process.kernels import RBF
from sklearn.gaussian_process.kernels import ConstantKernel


# if False, the messages are not printed. Warnings and errors are always printed
messages_are_printed = True

def setPrintOutput(print_output):
    global messages_are_printed
    messages_are_printed = print_output

def printMessage(*args,**kwargs):
    if (messages_are_printed==True):
        print(*args,**kwargs)

def printLogo():
    printMessage("                                                                                  ")
    printMessage("             _____    _                                              _            ")
    printMessage(r"         _  |  __ \  (_)                                            (_)           ")
    printMessage("        (_) | |  | |  _   ___    ___    ___   __   __   ___   _ __   _            ")
    printMessage(r"         _  | |  | | | | / __|  / __|  / _ \  \ \ / /  / _ \ | '__| | |           ")
    printMessage(r"        (_) | |__| | | | \__ \ | (__  | (_) |  \ V /  |  __/ | |    | |           ")
    printMessage(r"            |_____/  |_| |___/  \___|  \___/    \_/    \___| |_|    |_|           ")
    printMessage("                                                                                  ")
    printMessage("           Data-driven Investigation through Simulations on Clusters              ")
    printMessage("  for the Optimization of the physical Variables' Effects in Regimes of Interest  ")
    printMessage("                                                                                  ")
    printMessage("                                                                                  ")
    
    
def getConfigurationName(configuration_id,attempt=1):
    # name of a configuration, and of its directory if the function to optimize is the result of a simulation.
    # If a simulation failed and was launched again, the name of the new directory contains the number of the attempt
    configuration_name = "Config_id_"+str(configuration_id).zfill(7)
    if (attempt>1):
        configuration_name = configuration_name+"_attempt_"+str(attempt)
    return configuration_name

def getCaseName(index_case,attempt=1):
    # name of the directory of a case, if there are several simulations for each sample. The first case is case_1
    case_name = "case_"+str(index_case+1)
    if (attempt>1):
        case_name = case_name+"_attempt_"+str(attempt)
    return case_name

def getNameOfLastAttempt(directory,configuration_id):
    # name of the directory of the last attempt of a simulation, inside the directory of an optimization run
    attempt = 1
    while os.path.isdir(os.path.join(directory,getConfigurationName(configuration_id,attempt+1))):
        attempt = attempt+1
    return getConfigurationName(configuration_id,attempt)

def replaceFailedFunctionValues(positions_and_function_values,worst_function_value):
    # the last column contains the function values of an iteration, equal to nan for the failed evaluations.
    # Assign to them the worst function value found until now, and give back this value.
    # If all the evaluations until now failed, their function values remain nan
    function_values             = positions_and_function_values[:,-1]
    worst_function_value        = np.nanmin(np.append(function_values,worst_function_value))
    if (worst_function_value<float("inf")):
        failed                  = np.isnan(function_values)
        function_values[failed] = worst_function_value
    return worst_function_value


def getStateOfRandomGenerators():
    # state of the generators of the modules random and numpy.random, as an array of integers and an array of floats
    _,integers_random,gauss_next                         = random.getstate()
    _,integers_numpy,position,has_gauss,cached_gaussian  = np.random.get_state()
    if (gauss_next is None):
        gauss_next                                       = np.nan
    return np.array([*integers_random,*integers_numpy,position,has_gauss],dtype=np.uint32),np.array([gauss_next,cached_gaussian])

def setStateOfRandomGenerators(integers,floats):
    # restore a state obtained with getStateOfRandomGenerators
    number_of_integers_random = len(random.getstate()[1])
    gauss_next                = None if np.isnan(floats[0]) else float(floats[0])
    random.setstate((3,tuple(int(integer) for integer in integers[0:number_of_integers_random]),gauss_next))
    np.random.set_state(("MT19937",integers[number_of_integers_random:-2],int(integers[-2]),int(integers[-1]),float(floats[1])))


# function to compute the evolutionary state in Adaptive Particle Swarm Optimization
def evolutionary_state(f):
    if 0. <= f < 0.25:
        return 3
    elif 0.25 <= f < 0.5:
        return 2
    elif 0.5 <= f < 0.75:
        return 1
    elif 0.75 <= f <= 1.0:
        return 4
    else:
        raise ValueError("f must be in the interval [0, 1]") 

# Compute the result of a prediction model (surrogate model)
def predictFunctionValueWithSurrogateModel(model, input_position_array):
    # Catch any warning generated when making a prediction
    with warnings.catch_warnings():
        # Ignore generated warnings
        warnings.filterwarnings("ignore")
        return model.predict(input_position_array, return_std=True)

# Expected improvement acquisition function
def getExpectedImprovementAcquisitionFunctionResult(model, Xtest, X, xi):

    # Vectorized version
    # Calculate the best surrogate score found so far
    yhat, _ = predictFunctionValueWithSurrogateModel(model, X)
    best = np.max(yhat)

    # Calculate mean and standard deviation via surrogate model
    mu, std = predictFunctionValueWithSurrogateModel(model, Xtest)

    # Avoid division by zero in the computation of z
    epsilon = 1e-9

    z = (mu - best - xi) / (std + epsilon)
    cdf_z = norm.cdf(z)
    pdf_z = norm.pdf(z)

    ei = (mu - best - xi) * cdf_z + std * pdf_z
        
    return ei
    
def initializePredictiveModelForOptimization(number_of_samples_to_choose=1,number_of_dimensions=1,**kwargs):
    
    ### Set some parameters for the kernel
    
    # number of points to test through the surrogate function when choosing new samples to draw
    default_number_of_tests           = number_of_dimensions*2000
    number_of_tests                   = kwargs.get('number_of_tests', default_number_of_tests)
    
    # nu parameter of the Matern Kernel if different from [0.5, 1.5, 2.5, np.inf] 
    # the optimizer may incur a considerably higher computational cost (appr. 10 times higher)
    default_value_nu                  = 1.5
    nu                                = kwargs.get('nu', default_value_nu)
    
    # The kernel scales are normalized, so the input data to fit and predict must be normalized
    # This length_scale parameter is really important for the regressor.
    
    # See Example 1.7.2.1 of https://scikit-learn.org/stable/modules/gaussian_process.html#gp-kernels
    
    # If it is a float, it is applied to all dimensions.
    # If it is a list of length number_of_dimensions, it will contain the length scale for each dimension
    
    # smaller length_scales mean smaller scales of variations  --> risk of overfitted model
    # larger length_scales mean larger scales of variation     --> risk of biased model
    
    # Thus a good equilibrium should be found ideally
    
    # If the variations of the function to optimize with respect to a certain dimension within the search interval are large,
    # the length_scale associated to that dimension will be smaller.
    # if the function to optimize does not vary much in one dimension, the associated length scale of that dimension can be larger.
    default_length_scale              = 1.0  
    length_scale                      = kwargs.get('length_scale', default_length_scale)
    import numbers

    def is_positive(x):
        return isinstance(x, numbers.Real) and x > 0

    if is_positive(length_scale):
        ok = True
    elif hasattr(length_scale, "__len__") and len(length_scale) == number_of_dimensions and all(is_positive(v) for v in length_scale):
        ok = True
    else:
        ok = False
    if not ok:
        print(
        "ERROR: the length_scale must be either one positive float or a list of positive floats "
        "with length equal to number_of_dimensions")
        sys.exit()
    
    # the length_scale will be optimizer with optimizer="fmin_l_bfgs_b" (see below)
    # the following parameter fixes the bounds for this optimization
    default_length_scale_bounds       = (1e-5, 1e5)
    length_scale_bounds               = kwargs.get('length_scale_bounds', default_length_scale_bounds)
    
    # parameter used in the acquisition function (expected improvement)
    # to tune the balance between exploitation of good points already found and exploration of the parameter space
    # When equal to 0, exploitation is privileged. 
    # High values privilege exploration.
    default_xi                        = 0. # default privileges exploitation
    xi                                = kwargs.get('xi', default_xi )
    
    
    # now the kernel and the model 
    kernel                            = ConstantKernel(1.0, constant_value_bounds="fixed")*Matern(nu=nu,length_scale=length_scale,length_scale_bounds=length_scale_bounds) 
    model                             = GaussianProcessRegressor(optimizer="fmin_l_bfgs_b",kernel=kernel,normalize_y=True)
    XsamplesChosenWithSurrogateModel  = np.zeros(shape=(number_of_samples_to_choose, number_of_dimensions))
    
    
    return number_of_tests,nu,length_scale,length_scale_bounds,xi,kernel,model,XsamplesChosenWithSurrogateModel

                  
                  
                  

                  
                  



                                        