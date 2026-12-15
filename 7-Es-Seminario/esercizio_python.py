import numpy as np
from scipy import linalg

np.set_printoptions(precision=4, suppress=True)

A = np.array([[2, 0,  7, -4],
              [5, 8,  3,  8],
              [0, 4, -6,  7],
              [9, 1,  3,  2]], dtype=float)

# 1) Fattorizzazione PLU e verifica
P, L, U = linalg.lu(A)
print("P =\n", P, "\nL =\n", L, "\nU =\n", U)
print("Verifica A = P L U:", np.allclose(A, P.dot(L).dot(U)))

# 2) Norma 1 (massima somma per colonna dei valori assoluti)
print("\nNorma 1 di A =", linalg.norm(A, 1))

# 3) Fattorizzazione QR
Q, R = linalg.qr(A)
print("\nQ =\n", Q, "\nR =\n", R)
print("Verifica A = Q R:", np.allclose(A, Q.dot(R)))

# 4) Autovalori, autovettori e verifica A v = lambda v
w, v = linalg.eig(A)
print("\nAutovalori =", w)
print("Autovettori (per colonne) =\n", v)
for i in range(4):
    print("Verifica per lambda", i, ":", np.allclose(A.dot(v[:, i]), w[i] * v[:, i]))

# Extra: SVD
Us, s, VT = linalg.svd(A)
print("\nValori singolari =", s)
print("Verifica A = U S V^T:", np.allclose(A, Us.dot(np.diag(s)).dot(VT)))
