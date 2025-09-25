import numpy as np
import matplotlib.pyplot as plt
import time
from scipy.optimize import root_scalar
import os # For checking if files exist
import classy
from classy import Class
print(classy.__file__)

# Parameters
Omega_gamma_h2 = 2.47e-5 # photon density 
Neff = 3.046
rt = 1

###############################
# First figure: CM power spectrum with different nu_spacing values
# Note: 1. require the modified CLASS code ./class_nu_spacing to be installed
#       2. require best-fit parameters from original CLASS, which is found by find_params_no_constraint.py 
#          (the parameters are stored in ./data/best-fit_params_no_constraint_original_class/)
#       3. require the Planck 2018 binned TT power spectrum data (./data/Planck/COM_PowerSpect_CMB-TT-full_R3.01.txt) for error bars.
###############################

# Load Planck spectrum data
data_folder = './data/Planck/'
# the data is downloaded from https://irsa.ipac.caltech.edu/data/Planck/release_3/ancillary-data/cosmoparams/COM_PowerSpect_CMB-TT-full_R3.01.txt
planck_spec_data = data_folder+'COM_PowerSpect_CMB-TT-full_R3.01.txt'

def cosmological_parameters(mt, kt, h): 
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

# load best-fit parameters
bestfit_file_root_no_constraint = './data/best-fit_params_zrec/no_constraint_original_class/bestfit_params.txt'
bestfit_params = np.loadtxt(bestfit_file_root_no_constraint, unpack=True)
mt, kt, omega_b_ratio, h, A_s, n_s, tau = bestfit_params[4:]
s0, Omega_lambda, Omega_m, Omega_K = cosmological_parameters(mt, kt, h)

# Run CLASS
def run_class_CMBparams(nu_spacing, resol_i):

    LambdaCDM = Class()
    l_max_scalars = 2508
    # pass input parameters

    # pass input parameters
    LambdaCDM.set({'Omega_b': omega_b_ratio*Omega_m, # omega_b = omega_b/(omega_cdm + omega_b) *omega_m
                   'Omega_cdm': (1-omega_b_ratio) *Omega_m,
                    'Omega_k': Omega_K,
                    'nu_spacing': nu_spacing,
                    'h':h,
                    'A_s': A_s*1e-9,
                    'n_s': n_s,
                    'tau_reio': tau})

    LambdaCDM.set({'output':'tCl,pCl',
                    'lensing':'no', 
                    'l_max_scalars':l_max_scalars})

    LambdaCDM.set({'l_linstep': l_linstep_list[resol_i],
                'l_logstep': l_logstep_list[resol_i],
                'q_linstep': q_linstep_list[resol_i],
                'q_logstep_spline': q_logstep_spline_list[resol_i],
                'l_switch_limber' : l_switch_limber_list[resol_i],
                'l_switch_limber_for_nc_local_over_z': l_switch_limber_for_nc_local_over_z_list[resol_i],
                'l_switch_limber_for_nc_los_over_z': l_switch_limber_for_nc_los_over_z_list[resol_i],
                'write warnings' : 'yes'})

    # run class
    LambdaCDM.compute()

    # get all C_l output
    cls = LambdaCDM.raw_cl(l_max_scalars)

    # Don't remove these lines - otherwise uses up too much memory
    LambdaCDM.struct_cleanup()
    LambdaCDM.empty()

    return cls


def load_planck_data():
    """
    Loads and combines Planck 2018 binned TT power spectrum data from standard text files.

    Returns:
        l_planck (np.array): multipole values.
        Dl_planck (np.array): D_l values [muK^2].
        err_planck (np.array): Combined errors for D_l, formatted for plt.errorbar
                                      as [negative_errors, positive_errors].
                                      Returns empty arrays if data cannot be loaded.
    """

    # --- Check if data files exist and provide download instructions if not ---
    if not os.path.exists(planck_spec_data):
        print(f"WARNING: Planck spectrum data file '{planck_spec_data}' not found.")

    # --- 1. Load High-l Data (D_l directly) ---
    l_planck,  Dl_planck, err_planck_minus, err_planck_plus = np.array([]), np.array([]), np.array([]), np.array([])
    if os.path.exists(planck_spec_data):
        try:
            # The file COM_PowerSpect_CMB-TT-full_R3.01.txt has columns:
            # ell D_ell uncert-_D_ell uncert+_D_ell ...
            # We skip header lines (starting with #) and use the first four columns.
            planck_data = np.loadtxt(planck_spec_data, comments='#', usecols=(0, 1, 2, 3))
            l_planck = planck_data[:, 0]            # Multipole l
            Dl_planck = planck_data[:, 1]           # D_l value
            err_planck_minus = planck_data[:, 2] # Magnitude of negative error (e.g., err_low)
            err_planck_plus = planck_data[:, 3]  # Magnitude of positive error (e.g., err_high)
        except Exception as e:
            print(f"Error loading high-l Planck data from '{planck_spec_data}': {e}")

    return l_planck, Dl_planck, np.array([err_planck_minus, err_planck_plus])

def plot_CMB():

    for i in range(len(nu_spacing_list)):
        nu_spacing = nu_spacing_list[i]
        if i ==2: resol_i = 0
        else: resol_i = 2
        print(f"nu_spacing = {nu_spacing}")
        start_time = time.time()  # Start timer
        cls = run_class_CMBparams(nu_spacing, resol_i)
        # print out the time taken for each iteration
        end_time = time.time()  # End timer
        elapsed_time = end_time - start_time  # Compute elapsed time
        print(f"Iteration {resol_i+1} took {elapsed_time:.4f} seconds")

        # Plot the CMB power spectrum
        ell = cls['ell'][2:]
        clTT = cls['tt'][2:]
        np.save(f'ell_nu{nu_spacing}_reso{resol_i}.npy', ell)
        np.save(f'clTT_nu{nu_spacing}_reso{resol_i}.npy', clTT)
        ell = np.load(f'ell_nu{nu_spacing}_reso{resol_i}.npy')
        clTT = np.load(f'clTT_nu{nu_spacing}_reso{resol_i}.npy')
        cosmo_tt = ell*(ell+1)*clTT * (1e6 * 2.7255)**2 / (2*np.pi)
        plt.plot(ell,cosmo_tt,color = color_list[i] , zorder=4, label=rf"$\Delta k={nu_spacing}$")


# --- Example of how to use it ---
if __name__ == "__main__":

    plt.figure(figsize=(9,6))

    # Plot CMB power spectrum for different nu_spacing values
    nu_spacing_list = [14, 9, 1]
    color_list = ['lime', 'blue', 'cyan']
    l_linstep_list = [40, 5, 2]  
    l_logstep_list = [1.26, 1.06, 1.007] 
    q_linstep_list = [0.45, 0.2, 0.19] 
    q_logstep_spline_list = [170, 10, 2.0] 
    l_switch_limber_list = [1000, 2500, 2500]
    l_switch_limber_for_nc_local_over_z_list = [1000, 2500, 2500]
    l_switch_limber_for_nc_los_over_z_list = [1000, 2500, 2500]

    plot_CMB()

    # Plot Planck 2018 TT binned data
    l_planck, Dl_planck, err_planck = load_planck_data()

    if l_planck.size > 0:
        print("\nSuccessfully loaded Planck data:")
        print(f"Number of combined data points: {len(l_planck)}")
        print(f"First few l values: {l_planck[:5]}")
        print(f"First few D_l values: {Dl_planck[:5]}")
        print(f"Shape of error array: {err_planck.shape}") # Should be (2, N)
        print(f"First few negative errors: {err_planck[0,:5]}")
        print(f"First few positive errors: {err_planck[1,:5]}")

        plt.errorbar(l_planck, Dl_planck, yerr=err_planck, fmt='o', color='orange',
                     markersize=3, elinewidth=1, capsize=2, label="Planck 2018 TT (Binned)")
        plt.title("Planck 2018 TT Power Spectrum")
        plt.ylim(0, np.max(Dl_planck) * 1.1 if Dl_planck.size >0 else 7000)
        plt.grid(True, alpha=0.3)

        plt.xscale('log')
        plt.xlim(1.9,1000)
        # plt.ylim(0,2500)
        plt.ylabel(r'$\mathcal{D}_\ell^{TT}\: [\mu \mathrm{K}^2]$', fontsize=13)
        plt.xlabel(r'$\ell$', fontsize=13)
        # plt.xticks([2,10,30])
        plt.tick_params(axis='both', which='major', labelsize=13)
        plt.legend(fontsize=13)
        plt.tight_layout()
        plt.savefig(f'CMB_diff_nuspacing.pdf')
    else:
        print("\nNo Planck data was loaded. Check file paths and file contents.")

#######################################
# Second figure: perturbations solutions for few allowed modes
# Notes: before running the script, need to first generate the data 
#        (the generated data and the code for generating them are included in ./data/perturbation_solutions/).
#        there are three steps to generate the data:
#        1. calculate allowedK: run Higher_Order_Finding_U_Matrices.py, Higher_Order_Finding_Xrecs.py,
#           and Higher_Order_Solving_for_Vrinf.py for all k (kvalues = np.linspace(1e-5,15,num=300)) to find the allowed K values. 
#           The data are stored in ./data/perturbation_solutions/data_all_k
#        2. Calculate X1, X2, recValues for all allowedK: run Higher_Order_Finding_U_Matrices.py and Higher_Order_Finding_Xrecs.py 
#           for allowedK. The data are stored in ./data/perturbation_solutions/data_allowedK
#        3. Calculate the time-series of the transfer matrices for all allowedK: run Higher_Order_Finding_U_Matrices_TimeSeries.py
#           for allowedK. The data are stored in ./data/perturbation_solutions/data_allowedK_timeseries.
#######################################
# -*- coding: utf-8 -*-
"""
This script generates and plots the perturbation solutions for a palindromic universe
model using pre-computed time-dependent transfer matrices.

This method avoids unstable backward integration by reconstructing the solution
from a basis of pre-calculated evolutions, making it numerically robust.
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.interpolate import interp1d
from scipy.optimize import root_scalar

# =============================================================================
# 1. SETUP: Parameters and Constants (Mostly Unchanged)
# =============================================================================
nu_spacing = 4

print("--- Setting up parameters and functions ---")
# *** NEW: Point to the time-series data directory ***
folder_path = f'./data/perturbation_solutions/'
folder_path_matrices = folder_path + 'data_allowedK/' # For X1, X2, recValues
folder_path_timeseries = folder_path + 'data_allowedK_timeseries/' # For solution histories

## --- Best-fit parameters for nu_spacing =8 ---
lam = 1
rt = 1
Omega_gamma_h2 = 2.47e-5 # photon density 
Neff = 3.046

def cosmological_parameters(mt, kt, h): 

    Omega_r = (1 + Neff*(7/8)*(4/11)**(4/3) ) * Omega_gamma_h2/h**2

    def solve_a0(Omega_r, rt, mt, kt):
        def f(a0):
            return a0**4 - 3*kt*a0**2 + mt*a0 + (rt-1./Omega_r)
        sol = root_scalar(f, bracket=[1, 1.e3])
        return sol.root

    a0 = solve_a0(Omega_r, rt, mt, kt)
    Omega_lambda = Omega_r * a0**4
    Omega_m = mt * Omega_lambda**(1/4) * Omega_r**(3/4)
    Omega_K = -3* kt * np.sqrt(Omega_lambda* Omega_r)
    return Omega_lambda, Omega_m, Omega_K

# Best-fit parameters from nu_spacing=4 (calculated by find_params_nu_spacing.py CLASS code)
mt, kt, Omegab_ratio, h = 401.38626259929055, 1.4181566171960542, 0.16686454899542, 0.5635275092831583
OmegaLambda, OmegaM, OmegaK = cosmological_parameters(mt, kt, h)
print(f"Using parameters: OmegaLambda={OmegaLambda}, OmegaM={OmegaM}, OmegaK={OmegaK}, h={h}")
OmegaR = (1 + Neff * (7/8) * (4/11)**(4/3)) * Omega_gamma_h2 / h**2
z_rec = 1065.0 
###############################################################################

#set tolerances
atol = 1e-13;
rtol = 1e-13;
stol = 1e-10;
num_variables = 75; # number of pert variables
swaptime = 2; #set time when we swap from s to sigma
deltaeta = 6.6e-4
H0 = 1/np.sqrt(3*OmegaLambda); #we are working in units of Lambda=c=1
Hinf = H0*np.sqrt(OmegaLambda);

#```````````````````````````````````````````````````````````````````````````````
#BACKGROUND EQUATIONS
#```````````````````````````````````````````````````````````````````````````````

#write derivative function for background
def ds_dt(t, s):
    return -1*H0*np.sqrt((OmegaLambda + OmegaM*abs(((s**3))) + OmegaR*abs((s**4))))

t0 = 1e-8;

#set coefficients for initial conditions
smin1 = np.sqrt(3*OmegaLambda/OmegaR);
szero = - OmegaM/(4*OmegaR);
s1 = (OmegaM**2)/(16*np.sqrt(3*OmegaLambda*OmegaR**3)) - OmegaK/(6*np.sqrt(3*OmegaLambda*OmegaR));
s2 = (OmegaM**3)/(192*OmegaLambda*OmegaR**2) + OmegaK*OmegaM/(48*OmegaLambda*OmegaR) ;
s3 = (5*OmegaM**4 - 128*OmegaLambda*(OmegaR**3) -80./3.*OmegaM**2*OmegaR*OmegaK + 224./9.*OmegaR**2*OmegaK**2)/(3840*np.sqrt(3*(OmegaR**5)*(OmegaLambda**3)));
s4 = (-OmegaM**5+20./3.*OmegaM**3*OmegaR*OmegaK - 32./3.*OmegaM*OmegaR**2*OmegaK**2)/(9216*(OmegaR**3)*(OmegaLambda**2))

s0 = smin1/t0 + szero + s1*t0 + s2*t0**2 + s3*t0**3 + s4*t0**4;

print('Performing Initial Background Integration')
def reach_FCB(t, s): return s[0]
reach_FCB.terminal = True

sol = solve_ivp(ds_dt, [t0,12], [s0], max_step = 0.25e-4, events=reach_FCB, method='LSODA', atol=atol, rtol=rtol)
print('Initial Background Integration Done')

# Check if t_events[0] is not empty before trying to access its elements
if sol.t_events and len(sol.t_events[0]) > 0:
    fcb_time = sol.t_events[0][0]
    print(f"fcb_time: {fcb_time}")
else:
    print(f"Event 'reach_FCB' did not occur.")
    # You might want to assign a default value or 'None' to fcb_time here
    fcb_time = None # Or np.nan, or some other indicator

# Rest of your code that uses fcb_time would go here
# For example:
if fcb_time is not None:
    print(f"Further processing with fcb_time = {fcb_time}")
else:
    print(f"No fcb_time available for further processing.")

endtime = fcb_time - deltaeta

#``````````````````````````````````````````````````````````````````````````````
#RECOMBINATION CONFORMAL TIME
#```````````````````````````````````````````````````````````````````````````````

#find conformal time at recombination
s_rec = 1+z_rec  #reciprocal scale factor at recombination

#take difference between s values and s_rec to find where s=s_rec i.e where recScaleFactorDifference=0
recScaleFactorDifference = abs(sol.y[0] - s_rec) #take difference between s values and s_rec to find where s=s_rec 
recConformalTime = sol.t[recScaleFactorDifference.argmin()]
print('Conformal time at recombination is', recConformalTime)

# Perfect fluid ODE for early times (unchanged)
def dX_perfect_sigma(t, X, k):
    sigma, phi, dr, dm, vr, vm = X
    sigmadot = -(H0)*np.sqrt(OmegaLambda*np.exp(-2*sigma)+OmegaM*np.exp(sigma)+OmegaR*np.exp(2*sigma))
    rho_m = 3*(H0**2)*OmegaM*(np.exp(3*sigma))
    rho_r = 3*(H0**2)*OmegaR*(np.exp(4*sigma))
    phidot = sigmadot*phi - ((4/3)*rho_r*vr + rho_m*vm)/(2*np.exp(2*sigma))
    drdot = (4/3)*(3*phidot + k**2*vr)
    dmdot = 3*phidot + k**2*vm
    vrdot = -(phi + dr/4) 
    vmdot = sigmadot*vm - phi
    return [sigmadot, phidot, drdot, dmdot, vrdot, vmdot]

# =============================================================================
# 2. DATA LOADING
# =============================================================================

print("\n--- Loading pre-computed time-dependent transfer matrices ---")
try:
    # *** NEW: Load the time-series data ***
    t_grid = np.load(folder_path_timeseries + 't_grid.npy')
    allowedK = np.load(folder_path_timeseries + 'L70_kvalues.npy')
    all_ABC_solutions = np.load(folder_path_timeseries + 'L70_ABC_solutions.npy')
    all_DEF_solutions = np.load(folder_path_timeseries + 'L70_DEF_solutions.npy')
    all_GHI_solutions = np.load(folder_path_timeseries + 'L70_GHI_solutions.npy')
    
    # Load the static matrices needed for boundary conditions
    ABCmatrices = np.load(folder_path_matrices+'L70_ABCmatrices.npy')
    DEFmatrices = np.load(folder_path_matrices+'L70_DEFmatrices.npy')
    GHIvectors = np.load(folder_path_matrices+'L70_GHIvectors.npy')
    X1matrices = np.load(folder_path_matrices + 'L70_X1matrices.npy')
    X2matrices = np.load(folder_path_matrices + 'L70_X2matrices.npy')
    recValues = np.load(folder_path_matrices + 'L70_recValues.npy')
    
    print(f"Loaded solution histories for {len(allowedK)} allowed K values.")
    print(f"Time grid has {len(t_grid)} points from eta={t_grid[0]:.2f} to eta={t_grid[-1]:.2f}")

except FileNotFoundError as e:
    print(f"Error loading data: {e}")
    print("Please ensure you have run 'Higher_Order_Finding_U_Matrices_TimeSeries.py' first.")
    exit()

# Extract all matrix components
Amatrices = ABCmatrices[:, 0:6, :]
Bmatrices = ABCmatrices[:, 6:8, :]
Cmatrices = ABCmatrices[:, 8:num_variables, :]
Dmatrices = DEFmatrices[:, 0:6, :]
Ematrices = DEFmatrices[:, 6:8, :]
Fmatrices = DEFmatrices[:, 8:num_variables, :]

print(f"Matrix shapes: A={Amatrices.shape}, B={Bmatrices.shape}, C={Cmatrices.shape}")
print(f"               D={Dmatrices.shape}, E={Ematrices.shape}, F={Fmatrices.shape}")

# =============================================================================
# 3. CALCULATE AND RECONSTRUCT SOLUTIONS
# =============================================================================

print("\n--- Reconstructing solutions for the first 3 allowed modes ---")

solutions = []
num_modes_to_plot = min(3, len(allowedK))

for i in range(num_modes_to_plot):
    # This logic now selects the first few modes for simplicity
    k_index = i + 3
    k = allowedK[k_index]
    print(f"\nProcessing mode n={i+1} with k={k:.6f} (index {k_index})")

    # --- a) Get matrices for solving boundary conditions ---
    # *** NEW: Extract endpoint matrices from the time-series data ***
    # The saved arrays are from rec_time to end_time, so the rec_time values are at index 0.

    # Get exact matrices for this k
    A = Amatrices[k_index]
    B = Bmatrices[k_index] 
    C = Cmatrices[k_index]
    D = Dmatrices[k_index]
    E = Ematrices[k_index]
    F = Fmatrices[k_index]
    X1 = X1matrices[k_index]
    X2 = X2matrices[k_index]
    recs_vec = recValues[k_index]

    print(f"Matrix shapes for k={k:.6f}:")
    print(f"A: {A.shape}, B: {B.shape}, C: {C.shape}")
    print(f"D: {D.shape}, E: {E.shape}, F: {F.shape}")
    print(f"X1: {X1.shape}, X2: {X2.shape}")
    print(f"Stored recValues: {recs_vec}")

    # Calculate x^∞ 
    GX3 = np.zeros((6,4))
    GX3[:,2] = GHIvectors[k_index][0:6]

    M_matrix = (A @ X1 + D @ X2)[2:6, :]  # Only use independent components [dr, dm, vr, vm]
    x_rec = recs_vec[2:6]  # Only use independent components from stored values
    # x_inf = np.linalg.solve(M_matrix, x_rec)
    x_inf = np.linalg.lstsq(M_matrix, x_rec, rcond=None)[0]
    print(f"x^∞ = {x_inf}")
    # x_inf[2] = 0

    # Calculate x' and y' at endtime using X1 and X2 (equation 25)
    x_prime_coeffs = X1 @ x_inf
    y_prime_coeffs = X2 @ x_inf

    # --- d) RECONSTRUCT solution from recTime to endTime ---
    # *** THIS ENTIRE SECTION REPLACES THE BACKWARD INTEGRATION ***
    print("  Reconstructing solution from pre-computed basis...")
    ABC_sols_k = all_ABC_solutions[k_index] # Shape: (num_vars, 6, num_times)
    DEF_sols_k = all_DEF_solutions[k_index] # Shape: (num_vars, 2, num_times)
    GHI_sols_k = all_GHI_solutions[k_index] # Shape: (num_vars, num_times)
    
    # Linearly combine the basis solutions using the calculated coefficients
    # Y(t) = U_ABC(t) * x_prime_coeffs + U_DEF(t) * y_prime_coeffs + Y_GHI(t)
    Y_reconstructed = np.einsum('ijt,j->it', ABC_sols_k, x_prime_coeffs) + \
                      np.einsum('ijt,j->it', DEF_sols_k, y_prime_coeffs) # + GHI_sols_k

    # The time array for this solution is simply the loaded t_grid
    t_backward = t_grid
    
    # Add the background 's' variable back for stitching and plotting
    s_background = np.interp(t_grid, sol.t, sol.y[0])
    Y_backward = np.vstack([s_background, Y_reconstructed])
    
    # --- e) Get solution from Big Bang to Recombination (unchanged) ---
    # (Using a simplified initial condition for this example)
    phi1 = -(H0*OmegaM)/(16*(OmegaR**0.5));
    phi2 = (1/60)*(-2*k**2 - 8*OmegaK/OmegaLambda + (9*OmegaM**2)/(16*OmegaLambda*OmegaR));
    
    dr1 = -(H0*OmegaM)/(4*(OmegaR**0.5));
    dr2 = (9*OmegaM**2 - 112*OmegaR*OmegaLambda*k**2 - 128*OmegaR*OmegaK)/(240*OmegaR*OmegaLambda);
    
    dm1 = - (3*H0*OmegaM)/(16*(OmegaR**0.5));
    dm2 = (9*OmegaM**2 - 112*OmegaR*OmegaLambda*k**2 - 128*OmegaR*OmegaK)/(320*OmegaR*OmegaLambda);
    
    vr1 = -1/2;
    vr2 = OmegaM/(16*np.sqrt(3*OmegaR*OmegaLambda));
    vr3 = (-OmegaM**2 + 8*OmegaR*OmegaLambda*k**2)/(160*OmegaR*OmegaLambda) + 4.*OmegaK/(45*OmegaLambda);
    
    vm1 = -1/2;
    vm2 = OmegaM/(16*np.sqrt(3*OmegaR*OmegaLambda));
    vm3 = (-3*OmegaM**2 + 4*OmegaR*OmegaLambda*k**2)/(480*OmegaR*OmegaLambda) + 17*OmegaK/(360*OmegaLambda);
    
    #set initial conditions
    t0 = 1e-8;
    s0 = smin1/t0 + szero + s1*t0 + s2*t0**2 + s3*t0**3;
    sigma0 = np.log(s0)
    phi0 = 1 + phi1*t0 + phi2*t0**2; #t0 from above in "background equations section"
    dr0 = -2 + dr1*t0 + dr2*t0**2;
    dm0 = -1.5 + dm1*t0 + dm2*t0**2;
    vr0 = vr1*t0 + vr2*t0**2 + vr3*t0**3;
    vm0 = vm1*t0 + vm2*t0**2 + vm3*t0**3;

    Y0_perfect = [sigma0, phi0, dr0, dm0, vr0, vm0]
    sol_perfect = solve_ivp(dX_perfect_sigma, [t0, recConformalTime], Y0_perfect,
                            dense_output=True, method='LSODA', atol=atol, rtol=rtol, args=(k,))

    # --- f) Stitch and Reflect ---
    # *** MODIFIED SECTION: PREPARE AND STORE HALVES SEPARATELY ***
    
    # Create the left part (Big Bang -> FCB)
    t_left_unsorted = np.concatenate((sol_perfect.t, t_backward[::-1]))

    Y_perfect_full = np.zeros((num_variables + 1, len(sol_perfect.t)))
    Y_perfect_full[0,:] = np.exp(sol_perfect.y[0,:])
    Y_perfect_full[1,:] = sol_perfect.y[1,:]
    Y_perfect_full[2,:] = sol_perfect.y[1,:]
    Y_perfect_full[3:7,:] = sol_perfect.y[2:,:]
    Y_left_unsorted = np.concatenate((Y_perfect_full, Y_backward[:, ::-1]), axis=1)

    # *** NEW FIX: Sort the left-hand data by time to prevent plotting artifacts ***
    sort_indices = np.argsort(t_left_unsorted)
    t_left = t_left_unsorted[sort_indices]
    Y_left = Y_left_unsorted[:, sort_indices]

    # Create the right part (FCB -> Big Crunch) by reflecting the left part
    # We use the sorted left part to ensure the right part is also sorted correctly.
    t_right = 2 * fcb_time - t_left[::-1]
    
    # Symmetry matrix for reflection
    symm = np.ones(num_variables + 1)
    symm[5] = -1 # vm
    symm[6] = -1 # fr2
    # This loop correctly sets symmetries for odd-l multipoles
    for l_idx in range(num_variables - 8):
        l = l_idx + 3
        if l % 2 != 0:
            symm[8 + l_idx] = -1
    S = np.diag(symm)
    Y_right = S @ Y_left[:, ::-1]
    
    # Store the separate halves for plotting
    solutions.append({
        't_left': t_left,
        'Y_left': Y_left[1:, :],  # Store only perturbation variables
        't_right': t_right,
        'Y_right': Y_right[1:, :] # Store only perturbation variables
    })


# =============================================================================
# 4. PLOTTING (MODIFIED SECTION)
# =============================================================================

print("\n--- Plotting solutions ---")
fig, axes = plt.subplots(num_modes_to_plot, 1, figsize=(12, 6), sharex=True, gridspec_kw={'hspace': 0})
if num_modes_to_plot == 1: axes = [axes]

# Define labels, colors, and the corresponding indices in the perturbation vector
labels = [r'$v_r$', r'$\delta_r$', r'$v_m$', r'$\delta_m$', r'$\phi$', r'$\psi$']
indices = [4, 2, 5, 3, 0, 1]  # Order: vr, dr, vm, dm, phi, psi
colors = ['blue', 'red', 'green', 'black', 'magenta', 'cyan']

for i, sol in enumerate(solutions):
    ax = axes[i]
    for j, (label, index, color) in enumerate(zip(labels, indices, colors)):
        current_label = label if i == 0 else None # Only label the top subplot for the legend

        # Plot the first half (Big Bang to FCB)
        ax.plot(sol['t_left'], sol['Y_left'][index, :], label=current_label, color=color, linewidth=1.5)

        # Plot the second half (FCB to Big Crunch)
        ax.plot(sol['t_right'], sol['Y_right'][index, :], color=color, linewidth=1.5)

    # --- Formatting for each subplot ---
    # Vertical boundary lines
    ax.axvline(fcb_time, color='k', linestyle='--')
    ax.axvline(0, color='cyan', linestyle='--') # Big Bang line
    ax.axvline(2 * fcb_time, color='cyan', linestyle='--') # Big Crunch line
    
    # Horizontal center line
    ax.axhline(0, color='k', linestyle='--', linewidth=0.8, dashes=(5, 5))
    
    # Y-axis label
    ax.set_ylabel(f'$n = {i+3+1}$', rotation=90, labelpad=15, va='center', fontsize=14)
    
    # Y-axis ticks and limits
    if i == 0: ax.set_ylim(-0.3, 0.3) 
    elif i == 1: ax.set_ylim(-0.6, 0.6)
    else:ax.set_ylim(-1., 1.)
    ax.tick_params(axis='y', which='both', left=False, labelleft=False) # Hide y-ticks and labels

# --- Final plot formatting ---
axes[-1].set_xlim(-0.1, 2 * fcb_time + 0.1)
axes[-1].set_xlabel(r'$\eta\sqrt{\Lambda}$', fontsize=16)
axes[-1].tick_params(axis='x', labelsize=12)
axes[-1].set_xticks(np.arange(0, 12, 2)) # Set x-ticks to be 0, 2, 4, ... 8

# Top text labels
axes[0].text(0, 1.1, 'Big Bang', ha='center', va='center', transform=axes[0].transAxes, fontsize=14)
axes[0].text(0.5, 1.1, 'Future Conformal Boundary', ha='center', va='center', transform=axes[0].transAxes, fontsize=14)
axes[0].text(1, 1.1, 'Big Crunch', ha='center', va='center', transform=axes[0].transAxes, fontsize=14)

# Legend above the entire plot
fig.legend(loc='upper center', bbox_to_anchor=(0.5, 1.0), ncol=6, frameon=True, fontsize=14)

# Adjust layout to prevent overlap and make space for top elements
fig.tight_layout(rect=[0.02, 0.02, 0.98, 0.92])

plt.savefig(folder_path + 'perturbation_solutions.pdf')

###############################
# Third figure: triangle plots for Planck 2018 data with different constraint: DeltaK=nu_spacing
# Note: 1. need DeltaK(kt,mt,zrec) data to create the interpolator (the data and the code for generating them are included in ./data/DeltaK_kt_mt_zrec/)
#       2. need Planck MCMC sampling data (in ./data/Planck/)
#       3. the interpolator then used to compute DeltaK values for each Planck MCMC samplings (the vlues are stored in ./data/Planck_anesthetic/DeltaK_data.npy)
#       4. the code is also used to generate initial simplex points for finding best-fit parameters in find_params_nu_spacing.py CLASS code
###############################

from matplotlib import pyplot as plt
import numpy as np
from anesthetic import read_chains, make_2d_axes
from scipy.interpolate import RegularGridInterpolator
from scipy.optimize import root_scalar
from classy import Class
from classy import CosmoComputationError
import random

plt.rcParams['axes.labelsize'] = 10
plt.rcParams['legend.fontsize'] = 8
plt.rcParams['xtick.labelsize'] = 8
plt.rcParams['ytick.labelsize'] = 8
plt.rcParams['text.usetex'] = True
plt.rcParams["font.family"] = "serif"
plt.rc('text.latex', preamble=r'\usepackage{amsmath}')

################
# Load data of Delta K and create Intepolator
################

# Define folder paths

folder_path_low_kt = "./data/DeltaK_kt_mt_zrec/data_CurvedUniverse/low_kt/"
folder_path_high_kt = "./data/DeltaK_kt_mt_zrec/data_CurvedUniverse/high_kt/"

# --- Load and reconstruct low_kt data ---
# Reconstruct mt_list and z_rec_list (they are the same for both)
mt_list = np.linspace(350, 500, 20)
z_rec_list = np.linspace(1040, 1100, 20)

# Load DeltaK_arr_low_kt
kt_list_low = np.linspace(0, 1.8 + 1.8 / 19 * 10, 30)
DeltaK_arr_low_kt = np.load(folder_path_low_kt + 'DeltaK_arr.npy')

# Load DeltaK_arr_high_kt
kt_list_high = np.logspace(np.log2(1.8 + 1.8 / 19 * 11), np.log2(30), num=20, base=2)
DeltaK_arr_high_kt = np.load(folder_path_high_kt + 'DeltaK_arr.npy')

# --- Merge the arrays ---

# 1. Merge kt_list
# It's important to merge them in the correct order: low_kt first, then high_kt
kt_list = np.concatenate((kt_list_low, kt_list_high))

# 2. Merge DeltaK_arr
# Concatenate along axis 1 (the kt dimension)
DeltaK_arr = np.concatenate((DeltaK_arr_low_kt, DeltaK_arr_high_kt), axis=1)

# Define integer wave vector k
for i in range(len(mt_list)):
    for j in range(len(kt_list)):
        for k in range(len(z_rec_list)):
            DeltaK_arr[i,j,k] = 1./ np.sqrt(kt_list[j]) * DeltaK_arr[i,j,k]

# create interpolator based on the data
interpolate_Deltak = RegularGridInterpolator((mt_list, kt_list, z_rec_list), DeltaK_arr, bounds_error=False, fill_value=np.nan)

################
# Calculate cosmological parameters
################
lam = 1
rt = 1
Omega_gamma_h2 = 2.47e-5 # photon density 
Neff = 3.046

def cosmological_parameters(mt, kt, h): 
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

################
# Calculate z_rec
################

# calculate recombination redshift
def calculate_z_rec(omegamh2, Omega_K, omegabh2, H0, A_s, n_s, tau):
    
    CMB_params = {
        'output': 'thermodynamics',  # Request only thermodynamics outputs
        'H0': H0,
        'omega_b': omegabh2,
        'omega_cdm': omegamh2 - omegabh2,
        'Omega_k': Omega_K,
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


############
# Planck 2018
############
data_folder = './data/'
ns = read_chains(data_folder + 'Planck/base_omegak/plikHM_TTTEEE_lowl_lowE/base_omegak_plikHM_TTTEEE_lowl_lowE')
column_names_raw = np.loadtxt(data_folder + 'Planck/base_omegak/plikHM_TTTEEE_lowl_lowE/base_omegak_plikHM_TTTEEE_lowl_lowE.paramnames', dtype=str, usecols=[0])
column_names = [x.replace("b'",'').replace("'",'') for x in column_names_raw]

ns['omegarh2'] = (1 + Neff*(7/8)*(4/11)**(4/3) ) * Omega_gamma_h2
ns['omegar'] = ns['omegarh2'] / ns['H0']**2 * 100**2
ns['omegab'] = ns['omegabh2'] / ns['H0']**2 * 100**2
ns['kappa'] = - ns.omegak / np.sqrt(ns.omegal*ns.omegar) / 3.
ns['m'] = ns.omegam / (ns.omegal)**(1./4.) / (ns.omegar)**(3./4.) 

## calculate DeltaK for each sample
# z_rec_data = []
# DeltaK_data = []
# for i in range(len(ns)):
#     m, kappa, omegamh2, Omega_K, omegabh2, H0, A_s, n_s, tau = ns['m'][i], ns['kappa'][i], ns['omegamh2'][i], ns['omegak'][i], ns['omegabh2'][i], ns['H0'][i], ns['A'][i], ns['ns'][i], ns['tau'][i]
#     z_rec = calculate_z_rec(omegamh2, Omega_K, omegabh2, H0, A_s, n_s, tau)
#     if z_rec_list[0] < z_rec < z_rec_list[-1]:
#         DeltaK = float(interpolate_Deltak([[m, kappa, z_rec]]))
#     else:
#         DeltaK = np.nan
#     z_rec_data.append(z_rec)
#     DeltaK_data.append(DeltaK)
# np.save(data_folder + 'Planck_anesthetic/z_rec_data.npy', z_rec_data)
# np.save(data_folder + 'Planck_anesthetic/DeltaK_data.npy', DeltaK_data)

DeltaK_data = np.load(data_folder + 'Planck_anesthetic/DeltaK_data.npy')
ns['DeltaK'] = DeltaK_data
ns.set_label('omegar', r'$\Omega_r$')
ns.set_label('omegak', r'$\Omega_{K}$')
ns.set_label('kappa', r'$\tilde{\kappa}$')
ns.set_label('omegam', r'$\Omega_{m}$')
ns.set_label('omegal', r'$\Omega_{\Lambda}$')


# ns.kappa.plot.kde_1d()
# plt.show()

column_names = ['H0', 'omegal', 'omegak', 'omegam']
fig, ax = make_2d_axes(column_names, figsize=(3.375,3.375))

kwargs = dict(upper_kwargs=dict(levels=[0.95, 0.68], bins=20, alpha=0.9),
               lower_kwargs=dict(zorder=-10, ms=0.5),
               diagonal_kwargs=dict(bins=20, alpha=0.9),
               kinds=dict(upper='hist_2d', diagonal='hist_1d', lower='scatter_2d'))

ns.plot_2d(ax, **kwargs, color='orange', label="Planck 2018")

################
# Plot data satisfying the constraint DeltaK = nu_spacing
################

nu_spacing_list = [3, 4, 5, 6, 7, 8, 9]
color_list = ['lightsteelblue','cornflowerblue', 'royalblue', 'blue', 'deepskyblue', 'blueviolet', 'navy', 'darkblue']
initial_simplex_data = {}  # Dictionary to store initial simplex data

for i in range(len(nu_spacing_list)):
    nu_spacing = nu_spacing_list[i]
    print(f"nu_spacing = {nu_spacing}")

    # Select data points satisfying interpolate_Deltak(m, kappa, omega_b/omega_m, h) = nu_spacing
    if nu_spacing == 9: tolerance = 0.03 * nu_spacing  # Allowed deviation from nu_spacing
    else: tolerance = 0.02 * nu_spacing  # Allowed deviation from nu_spacing

    filtered_ns = ns[np.abs(ns['DeltaK']-nu_spacing) <= tolerance]

    if filtered_ns.empty:
        print(f"No samples satisfy the constraint Δk = {nu_spacing}.")
        initial_simplex_data[nu_spacing] = None
    else:
        filtered_ns.plot_2d(ax, **kwargs, color=color_list[i], label=rf'$\Delta k = {nu_spacing}$')

        # ==================== INSERT THIS CODE ====================
        # Print out the 16th, 50th, and 84th percentiles for Cosmological Parameters
        print("\n" + "="*50)
        print(f"Cosmological Parameter Constraints for nu_spacing = {nu_spacing}")
        print("="*50)

        # The parameters you are plotting
        params_to_report = ['H0', 'omegal', 'omegak', 'omegam']

        # Calculate the 16th, 50th (median), and 84th percentiles
        # This gives the 68% confidence interval (1-sigma)
        stats = filtered_ns[params_to_report].quantile([0.16, 0.5, 0.84])

        print("Reporting Median +/- 1-sigma errors (68% C.L.):")
        for param in params_to_report:
            median = stats.loc[0.5, param]
            lower_bound = stats.loc[0.16, param]
            upper_bound = stats.loc[0.84, param]

            upper_error = upper_bound - median
            lower_error = median - lower_bound

            # Print in the standard format: value +upper_error / -lower_error
            print(f"  {param:<8}: {median:.4f} +{upper_error:.4f} / -{lower_error:.4f}")

        print("="*50 + "\n")
        # ==========================================================
        # ==================== Generate Initial Simplex ====================
        # Pick 7 data points
        if len(filtered_ns) >= 7:
            # Use sample() to select 7 random points (depends on weighting)
            random_points = filtered_ns.sample(n=7, replace=False)

            # Extract mt, omega_b_ratio, h, A_s, n_s, tau values
            initial_simplex = np.array([
                [row['m'], row['omegab'] / row['omegam'], row['H0'] / 100, row['A'], row['ns'], row['tau']]
                for _, row in random_points.iterrows()
            ])
            # print(initial_simplex)
            initial_simplex_data[nu_spacing] = initial_simplex

        else:
            print(f"Not enough data points in filtered_ns for nu_spacing {nu_spacing}.")
            initial_simplex_data[nu_spacing] = None

    ax.iloc[-1,  0].legend(loc='lower center', bbox_to_anchor=(len(ax)/2, len(ax)), ncol=4)
    # ax['kappa']['kappa'].set_xlim(0, 2.5)
fig.autofmt_xdate()
plt.savefig(f'Planck_diff_nu_spacing_DeltaK.pdf', bbox_inches="tight")
np.save('./data/Planck_anesthetic/initial_simplex_data.npy', initial_simplex_data)

###############################
# Forth figure: plot Delta_chi^2 vs OmegaK
# Note: 1. need DeltaK(kt,mt,zrec) data to create the interpolator (the data and the code for generating them are included in ./data/DeltaK_kt_mt_zrec/)
#       2. need Planck MCMC sampling data (in ./data/Planck
###############################

from matplotlib import pyplot as plt
import numpy as np
from anesthetic import read_chains, make_2d_axes
from scipy.interpolate import RegularGridInterpolator
from scipy.optimize import root_scalar
from classy import Class
from classy import CosmoComputationError
import random

plt.rcParams['axes.labelsize'] = 10
plt.rcParams['legend.fontsize'] = 8
plt.rcParams['xtick.labelsize'] = 8
plt.rcParams['ytick.labelsize'] = 8
plt.rcParams['text.usetex'] = True
plt.rcParams["font.family"] = "serif"
plt.rc('text.latex', preamble=r'\usepackage{amsmath}')

################
# Load data of Delta K and create Intepolator
################

# Define folder paths

folder_path_low_kt = "./data/Delta_kt_mt_zrec/data_CurvedUniverse/low_kt/"
folder_path_high_kt = "./data/Delta_kt_mt_zrec/data_CurvedUniverse/high_kt/"

# --- Load and reconstruct low_kt data ---
# Reconstruct mt_list and z_rec_list (they are the same for both)
mt_list = np.linspace(350, 500, 20)
z_rec_list = np.linspace(1040, 1100, 20)

# Load DeltaK_arr_low_kt
kt_list_low = np.linspace(0, 1.8 + 1.8 / 19 * 10, 30)
DeltaK_arr_low_kt = np.load(folder_path_low_kt + 'DeltaK_arr.npy')

# Load DeltaK_arr_high_kt
kt_list_high = np.logspace(np.log2(1.8 + 1.8 / 19 * 11), np.log2(30), num=20, base=2)
DeltaK_arr_high_kt = np.load(folder_path_high_kt + 'DeltaK_arr.npy')

# --- Merge the arrays ---

# 1. Merge kt_list
# It's important to merge them in the correct order: low_kt first, then high_kt
kt_list = np.concatenate((kt_list_low, kt_list_high))

# 2. Merge DeltaK_arr
# Concatenate along axis 1 (the kt dimension)
DeltaK_arr = np.concatenate((DeltaK_arr_low_kt, DeltaK_arr_high_kt), axis=1)

# Define integer wave vector k
for i in range(len(mt_list)):
    for j in range(len(kt_list)):
        for k in range(len(z_rec_list)):
            DeltaK_arr[i,j,k] = 1./ np.sqrt(kt_list[j]) * DeltaK_arr[i,j,k]

# create interpolator based on the data
interpolate_Deltak = RegularGridInterpolator((mt_list, kt_list, z_rec_list), DeltaK_arr, bounds_error=False, fill_value=np.nan)

################
# Calculate cosmological parameters
################
lam = 1
rt = 1
Omega_gamma_h2 = 2.47e-5 # photon density 
Neff = 3.046

def cosmological_parameters(mt, kt, h): 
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

################
# Calculate z_rec
################

# calculate recombination redshift
def calculate_z_rec(omegamh2, Omega_K, omegabh2, H0, A_s, n_s, tau):
    
    CMB_params = {
        'output': 'thermodynamics',  # Request only thermodynamics outputs
        'H0': H0,
        'omega_b': omegabh2,
        'omega_cdm': omegamh2 - omegabh2,
        'Omega_k': Omega_K,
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


############
# Planck 2018
############

data_folder = './data/'
ns = read_chains(data_folder+'Planck/base_omegak/plikHM_TTTEEE_lowl_lowE/base_omegak_plikHM_TTTEEE_lowl_lowE')
column_names_raw = np.loadtxt(data_folder+'Planck/base_omegak/plikHM_TTTEEE_lowl_lowE/base_omegak_plikHM_TTTEEE_lowl_lowE.paramnames', dtype=str, usecols=[0])
column_names = [x.replace("b'",'').replace("'",'') for x in column_names_raw]

ns['omegarh2'] = (1 + Neff*(7/8)*(4/11)**(4/3) ) * Omega_gamma_h2
ns['omegar'] = ns['omegarh2'] / ns['H0']**2 * 100**2
ns['omegab'] = ns['omegabh2'] / ns['H0']**2 * 100**2
ns['kappa'] = - ns.omegak / np.sqrt(ns.omegal*ns.omegar) / 3.
ns['m'] = ns.omegam / (ns.omegal)**(1./4.) / (ns.omegar)**(3./4.) 

## calculate DeltaK for each sample
# z_rec_data = []
# DeltaK_data = []
# for i in range(len(ns)):
#     m, kappa, omegamh2, Omega_K, omegabh2, H0, A_s, n_s, tau = ns['m'][i], ns['kappa'][i], ns['omegamh2'][i], ns['omegak'][i], ns['omegabh2'][i], ns['H0'][i], ns['A'][i], ns['ns'][i], ns['tau'][i]
#     z_rec = calculate_z_rec(omegamh2, Omega_K, omegabh2, H0, A_s, n_s, tau)
#     if z_rec_list[0] < z_rec < z_rec_list[-1]:
#         DeltaK = float(interpolate_Deltak([[m, kappa, z_rec]]))
#     else:
#         DeltaK = np.nan
#     z_rec_data.append(z_rec)
#     DeltaK_data.append(DeltaK)
# np.save(data_folder + 'Planck_anesthetic/z_rec_data.npy', z_rec_data)
# np.save(data_folder + 'Planck_anesthetic/DeltaK_data.npy', DeltaK_data)

DeltaK_data = np.load(data_folder + 'Planck_anesthetic/DeltaK_data.npy')
ns['DeltaK'] = DeltaK_data
ns.set_label('omegar', r'$\Omega_r$')
ns.set_label('omegak', r'$\Omega_{K}$')
ns.set_label('kappa', r'$\tilde{\kappa}$')
ns.set_label('omegam', r'$\Omega_{m}$')
ns.set_label('omegal', r'$\Omega_{\Lambda}$')


# --- Create a single figure and axis for the plot ---
fig, ax = plt.subplots(figsize=(4, 3.5))

# --- Define colors for each dataset to match the original plot ---
nu_spacing_list = [3, 4, 5, 6, 7, 8, 9]
color_list = ['lightsteelblue', 'cornflowerblue', 'royalblue', 'mediumblue', 'deepskyblue', 'blueviolet', 'indigo']
color_map = {nu: color for nu, color in zip(nu_spacing_list, color_list)}

# --- Plot the underlying scatter points for each category (plotted first to be in the background) ---

# 1. Planck 2018 (all data)
ax.scatter(ns.omegak, ns.chi2_CMB, color='orange', s=10, alpha=0.3, zorder=1, label='_nolegend_')

# 2. Data for each Δk
for nu_spacing in nu_spacing_list:
    # Use the same filtering logic as in your original script
    tolerance = 0.03 * nu_spacing if nu_spacing == 9 else 0.02 * nu_spacing
    filtered_ns = ns[np.abs(ns['DeltaK'] - nu_spacing) <= tolerance]

    if not filtered_ns.empty:
        ax.scatter(filtered_ns.omegak, filtered_ns.chi2_CMB, color=color_map[nu_spacing], s=15, alpha=0.5, zorder=2, label='_nolegend_')

# --- Calculate stats and plot error bars on top ---

# 1. Planck 2018 error bar
mean_omegak_p = ns.omegak.mean()
std_omegak_p = ns.omegak.std()
mean_chi2_p = ns.chi2_CMB.mean()
std_chi2_p = ns.chi2_CMB.std()
ax.errorbar(mean_omegak_p, mean_chi2_p,
            xerr=std_omegak_p, yerr=std_chi2_p,
            fmt='o', mfc='orange', ecolor='gray', capsize=2.5, elinewidth=0.8,
            markersize=4, markeredgecolor='gray', zorder=5, label='Planck 2018')

# 2. Error bars for each Δk
for nu_spacing in nu_spacing_list:
    tolerance = 0.03 * nu_spacing if nu_spacing == 9 else 0.02 * nu_spacing
    filtered_ns = ns[np.abs(ns['DeltaK'] - nu_spacing) <= tolerance]

    if not filtered_ns.empty:
        mean_omegak = filtered_ns.omegak.mean()
        std_omegak = filtered_ns.omegak.std()
        mean_chi2 = filtered_ns.chi2_CMB.mean()
        std_chi2 = filtered_ns.chi2_CMB.std()

        ax.errorbar(mean_omegak, mean_chi2,
                    xerr=std_omegak, yerr=std_chi2,
                    fmt='o', mfc=color_map[nu_spacing], ecolor='black', capsize=2.5, elinewidth=0.8,
                    markersize=4, markeredgecolor='black', zorder=5, label=rf'$\Delta k = {nu_spacing}$')

# --- Finalize and save the plot ---
ax.set_xlabel(ns.get_label('omegak'), fontsize=15)
ax.set_ylabel(ns.get_label('chi2_CMB'), fontsize=15)
ax.legend(ncol=4, columnspacing=0.4, loc='upper center', bbox_to_anchor=(0.45, 1.23), fontsize=12)

# Set axis limits to match the view from your original image
ax.set_xlim(-0.11, 0.02)
ax.set_ylim(2758, 2802)
ax.grid(True, linestyle='--', alpha=0.5)
# plt.tight_layout(rect=[0, 0, 1, 0.93]) # Adjust layout to make space for legend
plt.xticks(fontsize=12)
plt.yticks(fontsize=12)
plt.savefig('Planck_omegak_vs_chi2_with_errorbars.pdf', bbox_inches="tight")