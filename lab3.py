import numpy as np
import matplotlib.pyplot as plt
# import pandas as pd
#(except for ready-made functions such as np.linalg.svd, etc.

# A = UΣVT -> ATA = VΣ2V^T
def my_svd(A):
    #AᵀA:
    ATA = A.T @ A


    eigvals, eigvecs = np.linalg.eigh(ATA)
    # print(f"eigvals : {eigvals}")
    # print(f"eigvecs : {eigvecs}")

    eigvals = np.maximum(eigvals, 0)

    # Sort eigenvalues and eigenvectors in descending order
    idx = np.argsort(eigvals)[::-1]
    eigvals = eigvals[idx]
    eigvecs = eigvecs[:,idx]

    #get singular val
    # σ = √λ
    singular_values = np.sqrt(eigvals)

    #get Σ = diag(σ)
    sigma = np.diag(singular_values)

    #get Uᵢ = (A·vᵢ)/σᵢ
    m = A.shape[0]
    r = len(singular_values)
    U = np.zeros((m,r))

    for i in range(r):
        if singular_values[i] > 1e-10:
            U[:,i] = (A @ eigvecs[:,i]) / singular_values[i]

    # print(U)

    Vt = eigvecs.T
    # print(Vt)

    #check
    #A = UΣVᵀ
    A_rec = U @ sigma @ Vt
    # print(A_rec)
    # print(np.allclose(A, A_rec))

    return U, sigma, Vt

# Test matrix
tests = [
    np.array([[1, 2], [3, 4], [5, 6]], dtype=float),   # высокая 3x2
    np.array([[2, 0], [1, 3]], dtype=float),           # квадратная 2x2
    np.array([[1, 2, 3], [4, 5, 6]], dtype=float),     # широкая 2x3
]

for A in tests:
    U, S, Vt = my_svd(A)
    print("A:\n", A)
    print("U Σ Vᵀ:\n", U @ S @ Vt)
    print("Совпадают:", np.allclose(A, U @ S @ Vt))
    print()

#------------------------------------------------------------------------
#task 2