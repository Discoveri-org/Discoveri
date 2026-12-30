import math
import numpy as np
import scipy.constants

c                       = scipy.constants.c              # lightspeed in vacuum,  m/s
epsilon0                = scipy.constants.epsilon_0      # vacuum permittivity, Farad/m
me                      = scipy.constants.m_e            # electron mass, kg
q                       = scipy.constants.e              # electron charge, C

########## Auxiliary functions
def get_charge_conversion_factor(laser_wavelength):
    # from the weights of the macro-particles, in normalized units, to their charge in pC. The laser wavelength is in m
    length_conversion_factor = laser_wavelength/2./math.pi                         # from c/omega0 to m
    critical_density         = epsilon0*me/q/q*(2.*math.pi/laser_wavelength*c)**2  # m^-3
    return q*critical_density*length_conversion_factor**3*1.e12

def weighted_std(values, weights):
    # weighted standard deviation.
    # values and weights are numpy arrays with the same shape
    average = np.average(values, weights=weights)
    # Fast and numerically precise:
    variance = np.average((values-average)**2, weights=weights)
    return math.sqrt(variance)

def weighted_covariance(values1, values2, weights):
    # weighted covariance.
    # values1, values2 and weights are numpy arrays with the same shape
    average1 = np.average(values1, weights=weights)
    average2 = np.average(values2, weights=weights)
    # Fast and numerically precise:
    covariance = np.average((values1-average1)*(values2-average2), weights=weights)
    return covariance

def normalized_emittance(transv_coordinate,transv_momentum,weights):
    sigma_transv          = weighted_std(transv_coordinate, weights)
    sigma_p_transv        = weighted_std(transv_momentum, weights)
    sigma_transv_p_transv = weighted_covariance(transv_coordinate,transv_momentum,weights)
    norm_emittance        = (sigma_transv**2)*(sigma_p_transv**2)-sigma_transv_p_transv**2
    return math.sqrt(norm_emittance)

def weighted_median(data, weights):
    # weighted median. data and weights are lists or numpy arrays with the same length
    data, weights = np.array(data).squeeze(), np.array(weights).squeeze()
    s_data, s_weights = map(np.array, zip(*sorted(zip(data, weights))))
    midpoint = 0.5 * sum(s_weights)
    if any(weights > midpoint):
        w_median = (data[weights == np.max(weights)])[0]
    else:
        cs_weights = np.cumsum(s_weights)
        idx = np.where(cs_weights <= midpoint)[0][-1]
        if cs_weights[idx] == midpoint:
            w_median = np.mean(s_data[idx:idx+2])
        else:
            w_median = s_data[idx+1]
    return w_median
