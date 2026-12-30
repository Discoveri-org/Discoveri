import happi
import math
import numpy as np
import scipy.constants
from .toolsBunchParameters import *


########## Constants
electron_mass_MeV        = scipy.constants.physical_constants["electron mass energy equivalent in MeV"][0]

########## Species name
species_name             = "electronfromion" #"electronbunch"

def get_laser_wavelength(S):
    # laser wavelength in m, read from the namelist of the simulation S opened with happi.
    # If the namelist does not define lambda0 or lambda_0, a wavelength of 0.8 um is assumed
    try:
        laser_wavelength     = S.namelist.lambda0
    except:
        try:
            laser_wavelength = S.namelist.lambda_0
        except:
            laser_wavelength = 0.8e-6
    return laser_wavelength

def get_energy_and_weights_of_tracked_electrons(S,timestep):
    # energy in MeV and statistical weight, in normalized units, of each macro-particle at the chosen timestep.
    # S is the simulation opened with happi
    track_part               = S.TrackParticles(species=species_name, axes=["w","px","py","pz"], sort=False)

    if (timestep not in track_part.getAvailableTimesteps()):
        print(" ")
        print("Selected timestep not available in the DiagTrackParticles output")
        print("Available timesteps = "+str(track_part.getAvailableTimesteps()))
        print(" ")
        exit()

    particles                = track_part.getData(timestep=timestep)[timestep]
    p                        = np.sqrt(particles["px"]**2+particles["py"]**2+particles["pz"]**2) # normalized momentum
    energy_MeV               = electron_mass_MeV*np.sqrt(1.+p**2)
    return energy_MeV,particles["w"]

def get_average_bunch_energy():
    S                        = happi.Open(".", show=False,verbose=False)
    timestep                 = 3000 # timestep where the energy is extracted
    energy_MeV,weights       = get_energy_and_weights_of_tracked_electrons(S,timestep)
    if (np.size(energy_MeV)==0): # no electrons
        return 0.
    return np.average(energy_MeV, weights=weights)

def get_sqrtCharge_times_median_Energy_over_MAD_Energy():
    S                        = happi.Open(".", show=False,verbose=False)
    timestep                 = 13000 # timestep where the energy is extracted
    energy_MeV,weights       = get_energy_and_weights_of_tracked_electrons(S,timestep)
    charge_conversion_factor = get_charge_conversion_factor(get_laser_wavelength(S))

    try:
        # compute median energy
        median_Energy = weighted_median(energy_MeV, weights=weights)
        # compute energy spread as Median absolute deviation of energy
        Energy_deviation = energy_MeV-median_Energy
        abs_Energy_deviation = np.abs(Energy_deviation)

        MAD_Energy = weighted_median(abs_Energy_deviation, weights=weights)
        bool_array = ( (energy_MeV>(median_Energy-MAD_Energy)) & (energy_MeV<(median_Energy+MAD_Energy)) )
        # compute the charge of the electrons with energy in the interval median_Energy +/- MAD_Energy
        Q = abs(np.sum(weights[bool_array])*charge_conversion_factor)
        result = math.sqrt(Q)*median_Energy/MAD_Energy
        if (math.isinf(result) or math.isnan(result) or (MAD_Energy<1.e-2) or (result<1.e-1) or (Q<1.) or math.isinf(np.log(result))):
            return 0.
        else:
            return result
    except:
        return 0.

def get_sqrtCharge_times_median_Energy_over_MAD_Energy_Percent():
    # based on the objective function used in S. Jalas et al, Phys. Rev. Lett. 126, 104801 (2021), https://journals.aps.org/prl/abstract/10.1103/PhysRevLett.126.104801
    S                        = happi.Open(".", show=False,verbose=False)
    timestep                 = 13000 # timestep where the energy is extracted
    energy_MeV,weights       = get_energy_and_weights_of_tracked_electrons(S,timestep)
    charge_conversion_factor = get_charge_conversion_factor(get_laser_wavelength(S))

    try:
        # compute median energy
        median_Energy = weighted_median(energy_MeV, weights=weights)
        # compute energy spread as Median absolute deviation of energy
        Energy_deviation = energy_MeV-median_Energy
        abs_Energy_deviation = np.abs(Energy_deviation)

        MAD_Energy = weighted_median(abs_Energy_deviation, weights=weights)
        # compute charge, using all the measured charge
        Q = abs(np.sum(weights)*charge_conversion_factor)

        Energy_spread_percent = (MAD_Energy)/(median_Energy+1.e-15)*100.
        result = math.sqrt(Q)/Energy_spread_percent;
        if (math.isinf(result) or math.isnan(result) or (MAD_Energy<1.e-2) or (result<1.e-1) or (Q<10.)) :
            return 0.
        else:
            return np.maximum(result,0.)
    except:
        return 0.
