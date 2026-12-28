##### Purpose     : definition of the class that manages the search space,
#####               i.e. the names and the limits of the parameters to optimize, and the operations on their values

import numpy as np
from scipy.stats import qmc

class searchSpaceManager:
    def __init__(self,search_interval,number_of_dimensions=None,input_parameters_names=[]):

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
