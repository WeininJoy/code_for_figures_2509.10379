##########################
# Goal of this file: find the best-fit 7 parameters 
# mt, kt, $omega_b/(omega_cdm + omega_b)$, $h$, $A_s$, $n_s$, $\tau$, 
# by minimizing chi^2 (difference between prediction and Planck's data)
##########################
import clik
import numpy as np
import sys
import os
import re
from scipy.interpolate import RegularGridInterpolator
from scipy.interpolate import interp1d
from scipy.optimize import root_scalar
from scipy.optimize import minimize
from astropy import units as u
from astropy.constants import c
import pickle
import time
import classy
from classy import Class
from classy import CosmoComputationError
print(classy.__file__)

start_time = time.time()

data = os.path.join(os.getcwd(),'/folder/pathto/clik/clik_installs/data/planck_2018/baseline/plc_3.0') 

# Parameters
# Planck 2018 continuous parameters
params_file = './data/Planck_params/continuous_params_omegak.txt'
params = np.loadtxt(params_file, unpack=True)
# Planck 2018 MCMC best-fit parameters (used for nuisance parameters)
planck2018_filepath = './data/Planck/base_omegak/plikHM_TTTEEE_lowl_lowE/base_omegak_plikHM_TTTEEE_lowl_lowE.minimum'

lam = 1
rt = 1
Omega_gamma_h2 = 2.47e-5 # photon density 
Neff = 3.046

##################
# Set the initial guess
##################
directory = f'./data/best-fit_params_no_constraint_original_class/'
if not os.path.exists(directory):
    os.makedirs(directory)

def find_max_tried_num():
    # Define the directory containing the files
    pattern = re.compile(r"try_params_(\d+)\.txt")
    max_num = 0
    for filename in os.listdir(directory):
        match = pattern.match(filename)
        if match:
            num = int(match.group(1))  # Extract the number and convert to integer
            max_num = max(max_num, num)
    return max_num

import os.path

bestfit_file_root = directory + 'bestfit_params.txt'
if os.path.isfile(bestfit_file_root):
    print("Set initial guess from previous run.")
    try_num = find_max_tried_num() 
    bestfit_params = np.loadtxt(bestfit_file_root, unpack=True)
    start_params = bestfit_params[4:] # mt, kt, $omega_b/(omega_cdm + omega_b)$, $h$, $A_s$, $n_s$, $\tau$
    print("start_parameters = ", start_params)
else:
    print("Set initial guess from Planck best-fit data.")
    try_num = 0
    start_params = [400, 1, params[0]/(params[1]+params[0]), params[3], params[4], params[5], params[6]] # mt, kt, $omega_b/(omega_cdm + omega_b)$, $h$, $A_s$, $n_s$, $\tau$

################
# Load data of z_rec and create Intepolator
################
param_ranges = [[350, 500], [0,1.8], [0.15, 0.17+3*0.02/9], [0.5, 0.75]]  # mt, kt, $omega_b/(omega_cdm + omega_b)$, $h$
grid_num = 10
mt_list = np.linspace(param_ranges[0][0],param_ranges[0][1],grid_num)
kt_list = np.linspace(param_ranges[1][0],param_ranges[1][1],grid_num)
omegab_list = np.linspace(param_ranges[2][0],param_ranges[2][1],grid_num+3)
h_list = np.linspace(param_ranges[3][0],param_ranges[3][1],grid_num)
z_rec_list = np.linspace(1040, 1100, 20)
################
# Define Planck Likelihood
################

class PlanckLikelihood(object):
    """Baseline Planck Likelihood"""
    # Use TTTEEE, without lensing
    
    def __init__(self):
        self.plik = clik.clik(os.path.join(data, "hi_l/plik/plik_rd12_HM_v22b_TTTEEE.clik"))
        self.lowl = clik.clik(os.path.join(data, "low_l/commander/commander_dx12_v3_2_29.clik"))
        self.lowE = clik.clik(os.path.join(data, "low_l/simall/simall_100x143_offlike5_EE_Aplanck_B.clik"))
    
    def __call__(self, cls, nuis):
        lkl = []
        for like in [self.plik, self.lowl, self.lowE]:
            #        for like in [self.plik]:
            lmaxes = like.get_lmax()
            dat = []
            order = ['tt','ee','bb','te','tb','eb']
            
            # print(order,len(lmaxes),len(order))
            for spec, lmax in zip(order, lmaxes):
                if lmax>-1:
                    if spec == 'pp':
                        dat += list(cls[spec][:lmax+1])
                    else:
                        dat += list(cls[spec][:lmax+1]* (1e6 * 2.7255)**2 )
        
            for param in like.get_extra_parameter_names():
                dat.append(nuis[param])
    
            lkl.append(like(dat))
    
        return np.array(lkl).flatten()

lkl = PlanckLikelihood()

def cosmological_parameters(mt, kt, h): 

    # Define Omega_r by assuming massive neutrinos
    # Omegarh2 = 0.00066984
    # Omega_r = Omegarh2 / (h**2) # photon density

    # # Define Omega_r by assuming massless neutrinos
    Omega_r = (1 + Neff*(7/8)*(4/11)**(4/3) ) * Omega_gamma_h2/h**2

    def solve_a0(Omega_r, rt, mt, kt):
        def f(a0):
            return a0**4 - 3*kt*a0**2 + mt*a0 + (rt-1./Omega_r)
        sol = root_scalar(f, bracket=[1, 1.e3])
        return sol.root

    a0 = solve_a0(Omega_r, rt, mt, kt)
    s0 = 1/a0
    Omega_lambda = Omega_r * a0**4
    Omega_m = mt * Omega_lambda**(1/4) * Omega_r**(3/4)
    Omega_K = -3* kt * np.sqrt(Omega_lambda* Omega_r)
    return s0, Omega_lambda, Omega_m, Omega_K


# calculate recombination redshift
def calculate_z_rec(mt, kt, omega_b_ratio, h, A_s, n_s, tau):
    s0, Omega_lambda, Omega_m, Omega_K = cosmological_parameters(mt, kt, h)
    
    CMB_params = {
        'output': 'thermodynamics',  # Request only thermodynamics outputs
        'h': h,
        'Omega_b': omega_b_ratio*Omega_m,
        'Omega_cdm': (1.-omega_b_ratio) *Omega_m,
        'Omega_k': float(Omega_K),
        'A_s': A_s*1e-9, 
        'n_s': n_s,
        'tau_reio': tau,
        'lensing': 'no' #Turn off lensing.
    }

    # Initialize and compute CLASS
    cosmo = Class()
    cosmo.set(CMB_params)
    cosmo.compute()

    # Get thermodynamics data
    thermo = cosmo.get_thermodynamics()
    z = thermo['z']
    free_electron_fraction = thermo['x_e']

    # find z_recombination when xe = 0.1
    z_rec = z[np.argmin(np.abs(free_electron_fraction - 0.1))]
    cosmo.struct_cleanup()
    cosmo.empty()

    return z_rec

# Runs the CLASS code
def run_class(find_params):

    mt, kt, omega_b_ratio, h, A_s, n_s, tau = find_params
    s0, Omega_lambda, Omega_m, Omega_K = cosmological_parameters(mt, kt, h)

    ################
    # Contruct CMB power spectrum by "Class"
    # create instance of the class " Class "
    LambdaCDM = Class() 

    # # pass input parameters
    LambdaCDM.set({'Omega_b': omega_b_ratio*Omega_m, # omega_b = omega_b/(omega_cdm + omega_b) *omega_m
                   'Omega_cdm': (1-omega_b_ratio) *Omega_m, 
                    'Omega_k': Omega_K,
                    'h':h, 
                    'A_s': A_s*1e-9, 
                    'n_s': n_s, 
                    'tau_reio': tau})
    LambdaCDM.set({'output':'tCl,pCl',
                    'lensing':'no',
                    'l_max_scalars':2550})

    # run class
    LambdaCDM.compute()

    # get all C_l output
    cls = LambdaCDM.raw_cl(2550)

    # Don't remove these lines - otherwise uses up too much memory
    LambdaCDM.struct_cleanup()
    LambdaCDM.empty()

    return cls 

################
# load nuisance parameters
################
def load_minimum_file_parameters(filepath):
    """
    Reads parameter names and values from a Planck .minimum output file.

    Args:
        filepath (str): The path to the .minimum file.

    Returns:
        dict: A dictionary where keys are parameter names (as used in your code)
              and values are the corresponding values from the file.
              Returns an empty dictionary if the file is not found or an error occurs.
    """

    parameters = {}
    mapping = {
        'ycal': 'calPlanck',
        'A_cib_217': 'acib217',
        'xi_sz_cib': 'xi',
        'A_sz': 'asz143',
        'ps_A_100_100': 'aps100',
        'ps_A_143_143': 'aps143',
        'ps_A_143_217': 'aps143217',
        'ps_A_217_217': 'aps217',
        'ksz_norm': 'aksz',
        'gal545_A_100': 'kgal100',
        'gal545_A_143': 'kgal143',
        'gal545_A_143_217': 'kgal143217',
        'gal545_A_217': 'kgal217',
        'galf_TE_A_100': 'galfTE100',
        'galf_TE_A_100_143': 'galfTE100143',
        'galf_TE_A_100_217': 'galfTE100217',
        'galf_TE_A_143': 'galfTE143',
        'galf_TE_A_143_217': 'galfTE143217',
        'galf_TE_A_217': 'galfTE217',
        'calib_100T': 'cal0',
        'calib_217T': 'cal2',
    }

    try:
        with open(filepath, 'r') as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith('#'):
                    continue

                parts = line.split()
                if len(parts) >= 3:
                    try:
                        value = float(parts[1])
                        name_in_file = parts[2]
                        for key, value_in_mapping in mapping.items():
                            if value_in_mapping == name_in_file:
                                parameters[key] = value
                                break
                    except ValueError:
                        # Handle lines where parts[1] is not a float (e.g., "chi2")
                        # You might want to log these or handle them differently
                        continue


                #Alternative regex parsing - handles more variability in spacing
                #match = re.search(r'\s*(\d+)\s+([-+]?\d*\.?\d+(?:[Ee][-+]?\d+)?)\s+(\S+)', line)
                #if match:
                #    value = float(match.group(2))
                #    name_in_file = match.group(3)
                #    for key, value_in_mapping in mapping.items():
                #        if value_in_mapping == name_in_file:
                #            parameters[key] = value
                #            break


    except FileNotFoundError:
        print(f"Error: File not found at {filepath}")
    except Exception as e:
        print(f"An error occurred while reading the file: {e}")

    return parameters


# Global variable for best chi^2
best_chisq = 2e+30 
planck_params = load_minimum_file_parameters(planck2018_filepath) 

# Computes TT spectrum and returns chi^2 for given set of parameters params in form [mt, kt, omega_b_ratio, h, A_s, n_s, tau] using linear quantisation
def run_TT(find_params, bestfit_file_root):
            
    try:
        mt, kt, omega_b_ratio, h, A_s, n_s, tau = find_params
        z_rec = calculate_z_rec(mt, kt, omega_b_ratio, h, A_s, n_s, tau) 
        if z_rec_list[0] < z_rec < z_rec_list[-1]: # check whether the recombination redshift is physical (1040< z_rec < 1100)
            # Find corresponding spectra
            cls = run_class(find_params)
            
            if np.isnan([val for val in cls.values()]).any(): # if there is any Nan in cls -> raise CosmoComputationError
                raise CosmoComputationError
            else: 
                if planck_params:
                    
                    nuis={
                        'ycal': planck_params.get('ycal'),
                        'A_cib_217': planck_params.get('A_cib_217'),
                        'xi_sz_cib': planck_params.get('xi_sz_cib'),
                        'A_sz': planck_params.get('A_sz'),
                        'ps_A_100_100': planck_params.get('ps_A_100_100'),
                        'ps_A_143_143': planck_params.get('ps_A_143_143'),
                        'ps_A_143_217': planck_params.get('ps_A_143_217'),
                        'ps_A_217_217': planck_params.get('ps_A_217_217'),
                        'ksz_norm': planck_params.get('ksz_norm'),
                        'gal545_A_100': planck_params.get('gal545_A_100'),
                        'gal545_A_143': planck_params.get('gal545_A_143'),
                        'gal545_A_143_217': planck_params.get('gal545_A_143_217'),
                        'gal545_A_217': planck_params.get('gal545_A_217'),
                        'galf_TE_A_100': planck_params.get('galf_TE_A_100'),
                        'galf_TE_A_100_143': planck_params.get('galf_TE_A_100_143'),
                        'galf_TE_A_100_217': planck_params.get('galf_TE_A_100_217'),
                        'galf_TE_A_143': planck_params.get('galf_TE_A_143'),
                        'galf_TE_A_143_217': planck_params.get('galf_TE_A_143_217'),
                        'galf_TE_A_217': planck_params.get('galf_TE_A_217'),
                        'calib_100T': planck_params.get('calib_100T'),
                        'calib_217T': planck_params.get('calib_217T'),
                        'cib_index':-1.3, #no range given in table so assume fixed
                        #-------------------------------------------------------------------
                        # These are all set to 1, so assume that these are fixed -----------
                        'A_cnoise_e2e_100_100_EE':1.,
                        'A_cnoise_e2e_143_143_EE':1.,
                        'A_cnoise_e2e_217_217_EE':1.,
                        'A_sbpx_100_100_TT':1.,
                        'A_sbpx_143_143_TT':1.,
                        'A_sbpx_143_217_TT':1.,
                        'A_sbpx_217_217_TT':1.,
                        'A_sbpx_100_100_EE':1.,
                        'A_sbpx_100_143_EE':1.,
                        'A_sbpx_100_217_EE':1.,
                        'A_sbpx_143_143_EE':1.,
                        'A_sbpx_143_217_EE':1.,
                        'A_sbpx_217_217_EE':1.,
                        'A_pol':1,
                        'A_planck':1.,
                        #-------------------------------------------------------------------
                        # These are fixed from Planck 2018 Likelihood Paper, Table 16 ------
                        'galf_EE_A_100':0.055,
                        'galf_EE_A_100_143':0.040,
                        'galf_EE_A_100_217':0.094,
                        'galf_EE_A_143':0.086,
                        'galf_EE_A_143_217':0.21,
                        'galf_EE_A_217':0.70,
                        'calib_100P':1.021,
                        'calib_143P':0.966,
                        'calib_217P':1.04,
                        #-------------------------------------------------------------------
                        # These are fixed from Planck 2018 Likelihood Paper, pg 39 ---------
                        'galf_EE_index':-2.4,
                        'galf_TE_index':-2.4,
                        #-------------------------------------------------------------------
                    }
                
                else:
                    print("Could not load Planck parameters.")


                plik, lowl, lowE = -2 * lkl(cls, nuis)
                chi_eff_sq = plik + lowl + lowE
                print("mt, kt, omega_b_ratio, h, A_s, n_s, tau=", find_params)
                print("chi_eff_sq=", chi_eff_sq)

                # Write the data into files
                global try_num
                print("try_num=", try_num)
                filename = directory + f'try_params_{try_num}.txt'
                with open(filename, 'w') as f:
                    print(plik, lowl, lowE, chi_eff_sq, *find_params, file=f)
                try_num += 1
                print("--- %s seconds ---" % (time.time() - start_time))

        else: 
            print('zrec is non-physical')
            plik = 2e+30
            lowl = 2e+30
            lowE = 2e+30
            chi_eff_sq = 2e+30

    except CosmoComputationError:
        print('CosmoComputationError')
        plik = 2e+30
        lowl = 2e+30
        lowE = 2e+30
        chi_eff_sq = 2e+30
    except clik.lkl.CError:
        print('CError')
        plik = 2e+30
        lowl = 2e+30
        lowE = 2e+30
        chi_eff_sq = 2e+30

    global best_chisq

    if chi_eff_sq < best_chisq:
        best_chisq = chi_eff_sq
        with open(bestfit_file_root, 'w') as f:
            print(plik, lowl, lowE, chi_eff_sq, *find_params, file=f)

    return plik, lowl, lowE, chi_eff_sq


def get_data(bestfit_file_root):

    def to_optimise(find_params):
        mt, kt, omega_b_ratio, h, A_s, n_s, tau = find_params
        print(cosmological_parameters(mt, kt, h))
        plik, lowl, lowE, chi_eff_sq = run_TT(find_params, bestfit_file_root)
        return chi_eff_sq

    # Define bounds for each variable
    bounds = [
        (mt_list[0], mt_list[-1]),  # mt
        (kt_list[0], kt_list[-1]),  # kt
        (omegab_list[0], omegab_list[-1]),  # omega_b_ratio
        (h_list[0], h_list[-1]),  # h
        (2.0, 2.2),  # A_s
        (0.95, 0.98),  # n_s
        (0.0386, 0.065)  # tau
    ]
    # Load the initial simplex data generated from anesthetic_Planck_DeltaK.py
    initial_simplex = np.load('./data/Planck_anesthetic/initial_simplex_no_constraint.npy',allow_pickle=True)

    # Perform optimization using Nelder-Mead method 
    res = minimize(to_optimise, start_params, method='Nelder-Mead', options={'initial_simplex': initial_simplex})
    # res = minimize(to_optimise, start_params, method='Nelder-Mead', bounds=bounds)
    sol_params = res.x
    plik, lowl, lowE, chi_eff_sq = run_TT(sol_params, bestfit_file_root)

    print(plik, lowl, lowE, chi_eff_sq, res.success)
    print(sol_params)

    with open(bestfit_file_root, 'w') as f:
        print(plik, lowl, lowE, chi_eff_sq, *sol_params, file=f)


if __name__ == '__main__':

    get_data(bestfit_file_root)
    