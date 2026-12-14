// Compilare:
// nvcc solve.cpp -o solve -lcusolver

#include <stdio.h>
#include <cuda_runtime.h>
#include <cusolverDn.h>

int main(void) {
    const int n = 3, nrhs = 1, lda = 3, ldb = 3;
    double A[9] = {4,1,0,  1,3,1,  0,1,2};   // per colonne
    double B[3] = {6,10,8};

    // Stampa del sistema lineare in forma matriciale [A | B]
    printf("Sistema lineare [A | B]:\n");
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            printf("%6.2f ", A[j * lda + i]);
        }
        printf("| %6.2f\n", B[i]);
    }
    printf("\n");

    // 1. handle
    cusolverDnHandle_t handle;
    cusolverDnCreate(&handle);

    // 2. memoria GPU e copia dei dati
    double *dA, *dB, *dWork;
    int *dIpiv, *dInfo, lwork = 0, info = 0;
    cudaMalloc(&dA, sizeof(A));
    cudaMalloc(&dB, sizeof(B));
    cudaMalloc(&dIpiv, n * sizeof(int)); // allocazione per P
    cudaMalloc(&dInfo, sizeof(int));
    cudaMemcpy(dA, A, sizeof(A), cudaMemcpyHostToDevice);
    cudaMemcpy(dB, B, sizeof(B), cudaMemcpyHostToDevice);

    // 3. spazio di lavoro
    cusolverDnDgetrf_bufferSize(handle, n, n, dA, lda, &lwork);
    cudaMalloc(&dWork, lwork * sizeof(double));

    // 4. fattorizzazione P*A = L*U
    cusolverDnDgetrf(handle, n, n, dA, lda, dWork, dIpiv, dInfo);

    // 5. controllo
    cudaMemcpy(&info, dInfo, sizeof(int), cudaMemcpyDeviceToHost);
    if (info != 0) { // controllo su devInfo
        printf("getrf fallita, info = %d\n", info);
    } else {
        // 6. soluzione
        cusolverDnDgetrs(handle, CUBLAS_OP_N, n, nrhs, dA, lda,
                         dIpiv, dB, ldb, dInfo); // risoluzione triangolare (sostituzioni)
        // 7. risultato
        cudaMemcpy(B, dB, sizeof(B), cudaMemcpyDeviceToHost);
        printf("Risultato sistema Lineare:\n");
        printf("x = %.2f %.2f %.2f\n", B[0], B[1], B[2]);
    }

    cudaFree(dA); cudaFree(dB); cudaFree(dWork);
    cudaFree(dIpiv); cudaFree(dInfo);
    cusolverDnDestroy(handle);
    return 0;
}