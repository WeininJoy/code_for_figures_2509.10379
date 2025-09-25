# -*- coding: utf-8 -*-
"""
Created on Tue Apr  6 22:22:53 2021

@author: MRose
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
from scipy.optimize import root_scalar
import sys
import pickle
#working in units 8piG = Lambda = c = hbar = kB = 1 throughout

sys_input = int(sys.argv[1])
# folder_path = './data_CurvedUniverse/low_kt/'
folder_path = './data_CurvedUniverse/high_kt/'

for num in range(20):
    # input_number = int((sys_input+10*(num//20))*100 + num%20)
    input_number = int((sys_input+10)*100 + num%20)
    print('input_number=', input_number)
    try:
        kvalues = np.load(folder_path + f'L70_kvalues_{input_number}.npy')
        print(f'Successfully loaded kvalues for {input_number}.')

    except FileNotFoundError:
        print(f"FileNotFoundError: No file found at {folder_path}L70_kvalues_{input_number}.npy")
        print(f"Skipping to the next case in the loop.")
        continue  # This will immediately jump to the next iteration of the for loop
    except Exception as e:
        # Catch any other unexpected errors during file loading or subsequent calculations
        print(f"An unexpected error occurred for input_number {input_number}: {e}")
        print(f"Skipping to the next case in the loop.")
        continue # This will immediately jump to the next iteration of the for loop
    ###############
    # fix OmegaLambda
    ###############
    # # set cosmological parameters
    # OmegaLambda = 0.68
    # H0 = 1/np.sqrt(3*OmegaLambda) #we are working in units of Lambda=c=1
    # lam = 1
    # rt = 1
    # mt_list = np.linspace(300, 450, 10)
    # kt_list = np.linspace(1.e-4, 1, 10)
    # mt = mt_list[input_number//10]
    # kt = kt_list[input_number%10]

    # # calculate present scale factor a0 and energy densities
    # def solve_a0(omega_lambda, rt, mt, kt):
    #     def f(a0):
    #         return (1./omega_lambda -1)*a0**4 + 3*kt*a0**2 - mt*a0 - rt
    #     sol = root_scalar(f, bracket=[1, 1.e3])
    #     return sol.root

    # def transform(omega_lambda, rt, mt, kt):
    #     a0 = solve_a0(omega_lambda, rt, mt, kt)
    #     s0 = 1/a0
    #     omega_r = omega_lambda / a0**4
    #     omega_m = mt * omega_lambda**(1/4) * omega_r**(3/4)
    #     omega_kappa = -3* kt * np.sqrt(omega_lambda* omega_r)
    #     return s0, omega_lambda, omega_r, omega_m, omega_kappa

    # s0, OmegaLambda, OmegaR, OmegaM, OmegaK = transform(OmegaLambda, rt, mt, kt)
    # print('s0, OmegaLambda, OmegaR, OmegaM, OmegaK=', s0, OmegaLambda, OmegaR, OmegaM, OmegaK)
    
    #################
    # fix OmegaR
    #################
    lam = 1
    rt = 1
    mt_list = np.linspace(350, 500, 20)
    kt_list = np.logspace(np.log2(1.8+1.8/19*11), np.log2(30), num=20, base=2)
    mt = mt_list[input_number//100]
    kt = kt_list[input_number%100]
    z_rec_list = np.linspace(1040, 1100, 20)
    Omega_gamma_h2 = 2.47e-5 # photon density 
    Neff = 3.046
    h = 0.63
    Omega_r = (1 + Neff*(7/8)*(4/11)**(4/3) ) * Omega_gamma_h2/h**2

    # calculate present scale factor a0 and energy densities
    def solve_a0(Omega_r, rt, mt, kt):
        def f(a0):
            return a0**4 - 3*kt*a0**2 + mt*a0 + (rt-1./Omega_r)
        sol = root_scalar(f, bracket=[1, 1.e3])
        return sol.root

    def transform(Omega_r, rt, mt, kt):
        a0 = solve_a0(Omega_r, rt, mt, kt)
        s0 = 1/a0
        Omega_lambda = Omega_r * a0**4
        Omega_m = mt * Omega_lambda**(1/4) * Omega_r**(3/4)
        Omega_K = -3* kt * np.sqrt(Omega_lambda* Omega_r)
        return s0, Omega_lambda, Omega_r, Omega_m, Omega_K

    s0, OmegaLambda, OmegaR, OmegaM, OmegaK = transform(Omega_r, rt, mt, kt)
    print('s0, OmegaLambda, OmegaR, OmegaM, OmegaK=', s0, OmegaLambda, OmegaR, OmegaM, OmegaK)    


    num_variables = 75  # number of pert variables, 75 for original code

    ABCmatrices = np.load(folder_path + f'L70_ABCmatrices_{input_number}.npy')
    DEFmatrices = np.load(folder_path + f'L70_DEFmatrices_{input_number}.npy')
    # GHIvectors = np.load(folder_path + f'L70_GHIvectors_{input_number}.npy')
    X1matrices = np.load(folder_path + f'L70_X1matrices_{input_number}.npy')
    X2matrices = np.load(folder_path + f'L70_X2matrices_{input_number}.npy')
    recValues = np.load(folder_path + f'L70_recValues_{input_number}.npy')

    # set up matrix equations to solve for xinf
    vrfcb = np.zeros(shape=(len(z_rec_list), len(kvalues)))
    drfcb = np.zeros(shape=(len(z_rec_list), len(kvalues)))
    dmfcb = np.zeros(shape=(len(z_rec_list), len(kvalues)))
    vmdotfcb = np.zeros(shape=(len(z_rec_list), len(kvalues)))

    try:
        for i in range(1, len(kvalues)):

            #first extract A and D matrices from results
            ABC = ABCmatrices[i]
            DEF = DEFmatrices[i]

            for n in range(len(z_rec_list)):
                
                A = ABC[n, 0:6, 0:6]
                B = ABC[n, 6:8, 0:6]
                C = ABC[n, 8:num_variables, 0:6]
                D = DEF[n, 0:6, 0:2]
                E = DEF[n, 6:8, 0:2]
                F = DEF[n, 8:num_variables, 0:2]
                
                X1 = X1matrices[i]
                X2 = X2matrices[i]
                recs = recValues[i]
                
                #calculate full matrix but then remove top two rows
                AX1 = A.reshape(6,6) @ X1.reshape(6,4)
                DX2 = D.reshape(6,2) @ X2.reshape(2,4)
                matrixog = AX1 + DX2 #+ GX3
                matrix = matrixog[[2,3,4,5], :]
                
                xrecs = [recs[n, 2], recs[n, 3], recs[n, 4], recs[n, 5]]
                
                xinf = np.linalg.solve(matrix, xrecs)
                vrfcb[n, i] = xinf[2]
                drfcb[n, i] = xinf[0]
                dmfcb[n, i] = xinf[1]
                vmdotfcb[n, i] = xinf[3]

        np.save(folder_path + f'L70_vrfcb_{input_number}', vrfcb)

    except Exception as e:
        # Catch any other unexpected errors during file loading or subsequent calculations
        print(f"An unexpected error occurred for input_number {input_number}: {e}")
        print(f"Skipping to the next case in the loop.")
        continue # This will immediately jump to the next iteration of the for loop

    # save discrete k list for different values of z_rec
    allowedK_save = [] 
    for n in range(len(z_rec_list)):

        idxzeros = np.where(np.diff(np.sign(vrfcb[n, :])) != 0)[0]
        allowedK = []
        for idx in idxzeros:
            k1 = kvalues[idx]
            k2 = kvalues[idx+1]
            vrfcb1 = vrfcb[n, idx]
            vrfcb2 = vrfcb[n, idx+1]
            allowK = k1 - vrfcb1 * (k2 - k1) / (vrfcb2 - vrfcb1)
            allowedK.append(allowK / s0)  # transfer discerete wave vectoer back to the correct value.
        allowedK_save.append(allowedK) # store the allowed K list for the z_rec into the array 
        deltaK_list = [allowedK[i+1] - allowedK[i] for i in range(len(allowedK)-1)]
        deltaK = sum(deltaK_list[len(deltaK_list)//2:-2]) / len(deltaK_list[len(deltaK_list)//2:-2])
        print('Delta K = ', deltaK)
    
    # write the discrete k array into a file
    with open(folder_path + f'allowedK_{input_number}', 'wb') as f:
        pickle.dump(allowedK_save, f)

    # # read and print data
    # with open(folder_path + f'allowedK_{input_number}', 'rb') as f:
    #     allowedK_save = pickle.load(f)
    # print(allowedK_save)
    
