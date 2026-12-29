##### Purpose     : definition of the class that manages the search space,
#####               i.e. the names and the limits of the parameters to optimize, and the operations on their values

import itertools
import numpy as np
from scipy.stats import qmc

class searchSpaceManager:
    def __init__(self,search_interval,number_of_dimensions=None,input_parameters_names=[],discrete_inputs_and_allowed_values=None):

        self.search_interval        = search_interval       # list of [minimum,maximum], one for each parameter
        self.number_of_dimensions   = len(search_interval)  # number of parameters to optimize

        if ( (number_of_dimensions is not None) and (number_of_dimensions!=self.number_of_dimensions) ):
            raise ValueError("number_of_dimensions is "+str(number_of_dimensions)+", but search_interval contains "+str(self.number_of_dimensions)+" intervals.")
        if ( (len(input_parameters_names)!=0) and (len(input_parameters_names)!=self.number_of_dimensions) ):
            raise ValueError("input_parameters_names must contain a name for each of the "+str(self.number_of_dimensions)+" dimensions.")

        if (len(input_parameters_names)==0):
            input_parameters_names  = ["dimension_"+str(idim) for idim in range(0,self.number_of_dimensions)]
        self.input_parameters_names = input_parameters_names

        self.lower_limits           = np.array([interval[0] for interval in search_interval],dtype=float)
        self.upper_limits           = np.array([interval[1] for interval in search_interval],dtype=float)
        self.search_interval_size   = self.upper_limits-self.lower_limits

        for idim in range(0,self.number_of_dimensions):
            if (np.isfinite(self.search_interval_size[idim])==False):
                raise ValueError("the limits of search_interval for "+self.input_parameters_names[idim]+" are not finite.")
            if (self.search_interval_size[idim]<0.):
                raise ValueError("in search_interval, the minimum of "+self.input_parameters_names[idim]+" is larger than its maximum.")

        # The optimizers use internal positions, where all the parameters are real numbers inside the search interval.
        # For a discrete parameter, the search interval is divided in equal parts, one for each allowed value:
        # an internal position corresponds to the allowed value of the part where it is
        self.allowed_values         = [None]*self.number_of_dimensions # sorted list of the allowed values of each parameter, None if it is not discrete
        if (discrete_inputs_and_allowed_values is not None):
            self.readAllowedValues(discrete_inputs_and_allowed_values)
        self.has_discrete_inputs    = any([values is not None for values in self.allowed_values])

    def readAllowedValues(self,discrete_inputs_and_allowed_values):
        if (isinstance(discrete_inputs_and_allowed_values,dict)==False):
            raise ValueError("discrete_inputs_and_allowed_values must be a dictionary, e.g. {'number_of_pulses':[1,2,3]}.")
        for name,values in discrete_inputs_and_allowed_values.items():
            if (name not in self.input_parameters_names):
                raise ValueError("discrete_inputs_and_allowed_values contains "+str(name)+", which is not in input_parameters_names.")
            idim                    = list(self.input_parameters_names).index(name)
            # convert the numbers of numpy to those of Python
            values                  = [value.item() if isinstance(value,np.generic) else value for value in values]
            if any([ (isinstance(value,(int,float))==False) or isinstance(value,bool) or (np.isfinite(value)==False) for value in values]):
                raise ValueError("the allowed values of "+name+" must be finite numbers.")
            if (len(set(values))!=len(values)):
                raise ValueError("the allowed values of "+name+" contain the same value more than once.")
            if (len(values)<2):
                raise ValueError(name+" must have at least two allowed values.")
            for value in values:
                if ( (value<self.lower_limits[idim]) or (value>self.upper_limits[idim]) ):
                    raise ValueError("the allowed value "+str(value)+" of "+name+" is outside its search_interval.")
            self.allowed_values[idim] = sorted(values)

    def getNumberOfCombinations(self):
        # number of different positions, infinite if at least one parameter is a real number
        number_of_combinations      = 1
        for values in self.allowed_values:
            number_of_combinations  = number_of_combinations*(float("inf") if (values is None) else len(values))
        return number_of_combinations

    def getAllCombinations(self):
        # array with all the combinations of the allowed values, one in each row. All the parameters must be discrete
        return np.array(list(itertools.product(*self.allowed_values)),dtype=float)

    def getAllowedPositions(self,internal_positions):
        # from internal positions to positions where the discrete parameters have one of their allowed values.
        # internal_positions can be a position, or an array with a position in each row
        if (self.has_discrete_inputs==False):
            return internal_positions
        positions                   = np.array(internal_positions,dtype=float)
        normalized_positions        = self.normalizePositions(positions)
        for idim,values in enumerate(self.allowed_values):
            if (values is not None):
                indices             = np.clip(np.floor(normalized_positions[...,idim]*len(values)),0,len(values)-1).astype(int)
                positions[...,idim] = np.array(values,dtype=float)[indices]
        return positions

    def moveToNearestAllowedValues(self,position):
        # correct the discrete coordinates of a position that differ from their allowed values due to the finite precision
        position                    = np.array(position,dtype=float)
        for idim,values in enumerate(self.allowed_values):
            if (values is not None):
                position[idim]      = values[np.argmin(np.abs(np.array(values)-position[idim]))]
        return position

    def getInternalPositions(self,positions):
        # the opposite of getAllowedPositions: each allowed value corresponds to the centre of its part of the search interval
        if (self.has_discrete_inputs==False):
            return positions
        internal_positions          = np.array(positions,dtype=float)
        for idim,values in enumerate(self.allowed_values):
            if (values is not None):
                for value in np.unique(internal_positions[...,idim]):
                    if (value not in values):
                        raise ValueError(str(value)+" is not one of the allowed values of "+self.input_parameters_names[idim]+".")
                indices             = np.searchsorted(values,internal_positions[...,idim])
                internal_positions[...,idim] = self.lower_limits[idim]+(indices+0.5)/len(values)*self.search_interval_size[idim]
        return internal_positions

    def getCoordinatesToWrite(self,position):
        # list of the coordinates of a position. The integers in the lists of allowed values remain integers
        coordinates                 = [float(coordinate) for coordinate in position]
        for idim,values in enumerate(self.allowed_values):
            if (values is not None):
                coordinates[idim]   = values[values.index(coordinates[idim])]
        return coordinates

    def normalizePositions(self,positions):
        # from physical values to values between 0 and 1.
        # positions can be a position, or an array with a position in each row
        return (positions-self.lower_limits)/self.search_interval_size

    def denormalizePositions(self,normalized_positions):
        # from values between 0 and 1 to physical values
        return self.lower_limits+normalized_positions*self.search_interval_size

    def isInside(self,positions):
        # True for each row of positions inside the search space
        return np.all((positions>=self.lower_limits) & (positions<=self.upper_limits),axis=1)

    def moveInside(self,positions):
        # move to the boundary of the search space the coordinates that are outside
        return np.clip(positions,self.lower_limits,self.upper_limits)

    def normalizedDistance(self,position_1,position_2):
        # euclidean distance, where the coordinates are normalized by the size of the search interval
        return np.sqrt(np.sum(np.square((position_1-position_2)/self.search_interval_size)))

    def drawRandomPositions(self,number_of_positions,use_Halton_sequence=True,seed_Halton_sequence=None):
        # array with a random position in each row
        if (use_Halton_sequence==True):
            # scrambled Halton sequence, to sample more uniformly the search space
            if (seed_Halton_sequence is None):
                seed_Halton_sequence = np.random.randint(2**31-1)
            normalized_positions     = qmc.Halton(d=self.number_of_dimensions,scramble=True,seed=seed_Halton_sequence).random(n=number_of_positions)
        else:
            normalized_positions     = np.random.uniform(size=(number_of_positions,self.number_of_dimensions))
        return self.denormalizePositions(normalized_positions)
