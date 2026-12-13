from matplotlib.image import imread
import matplotlib.pyplot as plt
import numpy as np

A = imread('img/cane.png')
# A è una matrice  M x N x 3, essendo un'immagine RGB
# A(:,:,1) Red A(:,:,2) Blue A(:,:,3) Green
# su una scala tra 0 e 1
print(A.shape)


X = np.mean(A,-1); # media lungo l'ultimo asse, cioè 2
img = plt.imshow(X)
img.set_cmap('gray')
plt.axis('off')
plt.show()


# If full_matrices=True (default), u and vT have the shapes (M, M) and (N, N), respectively.
# Otherwise, the shapes are (M, K) and (K, N), respectively, where K = min(M, N).
U, S, VT = np.linalg.svd(X,full_matrices=False)
print(S[5])
print(S[20])
print(S[100])
#i valori di S precedenti, in particolare S(100), forniscono una stima dell'errore commesso
# nella compressione dell'immagine con la SVD


# ---- es.3) energia conservata (S e' ancora il vettore dei valori singolari) ----
energia = np.cumsum(S) / np.sum(S)   # energia[k-1] = quota conservata con k valori
print('numero totale di valori singolari n =', len(S))
for k in (5, 20, 100):
	print('k = %3d  energia conservata = %.2f%%' % (k, 100 * energia[k-1]))
 
# ---- es.FACOLTATIVO) minimo k che conserva almeno l'80% dell'energia ----
k_min = np.argmax(energia >= 0.80) + 1   # indice del primo True, +1 perche' parte da 0
print('k minimo per l\'80%% = %d  (energia = %.2f%%)' % (k_min, 100 * energia[k_min-1]))

S = np.diag(S)

j=0
for r in (5,20,100):
	Xapprox = U[:,:r] @ S[0:r,:r] @ VT[:r,:]
	plt.figure(j+1)
	j +=1
	img = plt.imshow(Xapprox)
	img.set_cmap('gray')
	plt.axis('off')
	plt.title('r = ' + str(r))
	plt.show()
