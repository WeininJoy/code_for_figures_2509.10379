#####################
# check whether the 3D data DeltaK(mt,kt,z_rec) is smooth enough for interpolation
import numpy as np
import pickle

# folder_path = "./data_CurvedUniverse/low_kt/"
folder_path = "./data_CurvedUniverse/high_kt/"

mt_list = np.linspace(350, 500, 20)
# kt_list = np.linspace(0, 1.8+1.8/19*10, 30)
kt_list = np.logspace(np.log2(1.8+1.8/19*11), np.log2(30), num=20, base=2)
z_rec_list = np.linspace(1040, 1100, 20)
DeltaK_arr = np.zeros((len(mt_list), len(kt_list), len(z_rec_list)))  # 3D array: DeltaK(mt,kt,z_rec)

for i in range(len(mt_list)):
    for j in range(len(kt_list)):
        input_number = int(i*100 + j)
        try: 
            with open(folder_path + f'allowedK_{input_number}', 'rb') as f:
                allowedK_save = pickle.load(f)

            for k in range(len(z_rec_list)):
                allowedK = allowedK_save[k]
                deltaK_list = [allowedK[n+1] - allowedK[n] for n in range(len(allowedK)-1)]
                deltaK = sum(deltaK_list[len(deltaK_list)//2:-2]) / len(deltaK_list[len(deltaK_list)//2:-2])
                DeltaK_arr[i,j,k] = deltaK
        except: 
            print(f"file allowedK_{input_number} doen't exit. DeltaK set to be its neighbor.")
            DeltaK_arr[i,j,:] = DeltaK_arr[i-1,j-1,:]


np.save(folder_path + f'DeltaK_arr', DeltaK_arr)

# Smoothness check for 3D data
def check_smoothness_3d(w):
    smoothness_diff = []
    nx, ny, nz = w.shape
    
    # Iterate through the 3D grid, excluding boundary points
    for i in range(1, nx - 1):
        for j in range(1, ny - 1):
            for k in range(1, nz - 1):
                # Average of 26 surrounding neighbors
                local_avg = np.mean([
                    w[i-1, j-1, k-1], w[i-1, j-1, k], w[i-1, j-1, k+1],
                    w[i-1, j, k-1],   w[i-1, j, k],   w[i-1, j, k+1],
                    w[i-1, j+1, k-1], w[i-1, j+1, k], w[i-1, j+1, k+1],
                    
                    w[i, j-1, k-1],   w[i, j-1, k],   w[i, j-1, k+1],
                    w[i, j, k-1],                     w[i, j, k+1],
                    w[i, j+1, k-1],   w[i, j+1, k],   w[i, j+1, k+1],
                    
                    w[i+1, j-1, k-1], w[i+1, j-1, k], w[i+1, j-1, k+1],
                    w[i+1, j, k-1],   w[i+1, j, k],   w[i+1, j, k+1],
                    w[i+1, j+1, k-1], w[i+1, j+1, k], w[i+1, j+1, k+1]
                ])
                # Difference between the point value and local average
                diff = np.abs(w[i, j, k] - local_avg)
                smoothness_diff.append(diff)
    
    # Quantify smoothness as RMS of differences
    rms_diff = np.sqrt(np.mean(np.square(smoothness_diff)))
    return rms_diff / np.mean(w)

# Apply the function
smoothness_metric = check_smoothness_3d(DeltaK_arr)
print(f"Smoothness metric (RMS difference): {smoothness_metric}")