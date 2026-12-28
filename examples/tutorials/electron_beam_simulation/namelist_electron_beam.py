# Simulation of an electron beam focused on a target by three quadrupole magnets.
# The beam propagates along z, and its size is computed in the two transverse directions x and y

import numpy as np
from scipy.constants import c

###########################################################################
############################ Parameters to scan ###########################
###########################################################################

# gradients of the magnets [T/m]: the first and the third magnets have the same gradient.
# These values are used only if this file is launched alone, without Discoveri
configuration          = {"gradient_1":0.,"gradient_2":0.}

# Discoveri writes the values to simulate after the following line
# Configuration to simulate

###########################################################################
################################## Set-up #################################
###########################################################################

# electron beam at the source
number_of_electrons    = 20000
average_momentum       = 200.   # [MeV/c]
relative_energy_spread = 0.01
source_size            = 5.e-6  # [m]
divergence             = 0.5e-3 # [rad]

# beam line
position_magnets       = [0.4,0.8,1.2] # center of each magnet [m]
length_magnets         = 0.1           # [m]
position_target        = 3.            # [m]

# the second magnet is rotated by 90 degrees, thus it focuses in the direction where the others defocus
gradient_magnets       = [configuration["gradient_1"],-configuration["gradient_2"],configuration["gradient_1"]]

###########################################################################
################################ Simulation ###############################
###########################################################################

# initial position [m] and angle [rad] of each electron
random_generator       = np.random.default_rng(0)
x                      = random_generator.normal(0.,source_size,number_of_electrons)
y                      = random_generator.normal(0.,source_size,number_of_electrons)
angle_x                = random_generator.normal(0.,divergence ,number_of_electrons)
angle_y                = random_generator.normal(0.,divergence ,number_of_electrons)
momentum               = average_momentum*(1.+random_generator.normal(0.,relative_energy_spread,number_of_electrons)) # [MeV/c]

dz                     = 2.e-3 # integration step [m]
number_of_steps        = int(round(position_target/dz))
size_x                 = np.zeros(number_of_steps)
size_y                 = np.zeros(number_of_steps)

for step in range(0,number_of_steps):
    # gradient of the magnetic field at this position, equal to zero outside the magnets
    z                  = (step+0.5)*dz
    gradient           = sum([gradient_magnet for gradient_magnet,position in zip(gradient_magnets,position_magnets) if abs(z-position)<length_magnets/2.])
    # half displacement, change of the angle due to the magnetic field, half displacement
    x                  = x+angle_x*dz/2.
    y                  = y+angle_y*dz/2.
    # 1.e-6*c converts the momentum from MeV/c to T*m
    angle_x            = angle_x-gradient*1.e-6*c/momentum*x*dz
    angle_y            = angle_y+gradient*1.e-6*c/momentum*y*dz
    x                  = x+angle_x*dz/2.
    y                  = y+angle_y*dz/2.
    # rms size of the beam
    size_x[step]       = np.std(x)
    size_y[step]       = np.std(y)

###########################################################################
################################## Output #################################
###########################################################################

np.savez("electron_beam.npz",z=dz*np.arange(1,number_of_steps+1),size_x=size_x,size_y=size_y,x_target=x,y_target=y)

# this must be the last line: it tells Discoveri that the results are ready
print("End of the simulation")
