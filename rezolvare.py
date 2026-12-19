
import numpy as np
import matplotlib.pyplot as plt

# Datele tesuturilor
ADC = [1.68, 1.13, 1.00, 0.70]
T2 = [146, 65, 77, 56]

b = [0, 750, 1500]
TE = [47, 75, 100]

# Construirea semnaturilor RMN
M = []

for adc, t2 in zip(ADC, T2):
    valori = []
    for bi in b:
        for te in TE:
            s = np.exp(-bi * adc * 0.001) * np.exp(-te / t2)
            valori.append(s)
    M.append(valori)

M = np.array(M).T

# Simularea datelor
P = np.random.dirichlet([2, 1, 1, 1], 100)

X = P @ M.T

# Adaugarea zgomotului
X = X + np.random.normal(0, 0.01, X.shape)

# Aplicarea metodei SVD
U, valori, V = np.linalg.svd(X, full_matrices=False)

print("Valorile singulare:")
print(valori)

# Estimarea proportiilor
P_estimat = np.linalg.lstsq(M, X.T, rcond=None)[0].T

# Pastram doar valori pozitive
P_estimat = np.maximum(P_estimat, 0)

# Normalizarea proportiilor
P_estimat = P_estimat / P_estimat.sum(axis=1, keepdims=True)

# Afisarea rezultatelor
plt.plot(P_estimat)
plt.title("Proportiile estimate ale tesuturilor")
plt.xlabel("Voxel")
plt.ylabel("Proportie")
plt.legend(["Sanatos", "BPH", "Inflamatie", "Cancer"])
plt.show()

print("Programul s-a terminat!")
