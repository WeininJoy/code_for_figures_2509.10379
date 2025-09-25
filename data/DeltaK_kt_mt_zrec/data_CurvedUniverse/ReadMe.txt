# Generate 3D data points discreteK(mt, kt, z_rec), which then used for interpolation

# parameters:
mt_list = np.linspace(350, 500, 20)
kt_list = np.linspace(0, 1.8+1.8/19*10, 30) # low_kt
kt_list = np.logspace(np.log2(1.8+1.8/19*11), np.log2(30), num=20, base=2) # high_kt
z_rec_list = np.linspace(1040, 1100, 20)

lam = 1
rt = 1
Omega_gamma_h2 = 2.47e-5 # photon density 
Neff = 3.046
h = 0.63
Omega_r = (1 + Neff*(7/8)*(4/11)**(4/3) ) * Omega_gamma_h2/h**2
