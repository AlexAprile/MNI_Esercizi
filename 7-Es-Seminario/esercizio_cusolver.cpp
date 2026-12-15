// Compilazione: 
// nvcc esercizio_cusolver.cpp -o esercizio -lcusolver -lcublas
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <complex>
#include <utility>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cusolverDn.h>

#define N 4
#define CHECK(x) do { if ((x) != 0) { \
    printf("Errore alla riga %d\n", __LINE__); exit(1); } } while (0)

// Le matrici sono memorizzate per colonne: M(i,j) = M[i + j*N]

static void stampa(const char *nome, const double *M) {
    printf("%s =\n", nome);
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) printf("%10.4f", M[i + j*N]);
        printf("\n");
    }
}

// Z = X * Y (su CPU, serve solo per le verifiche)
static void prodotto(const double *X, const double *Y, double *Z) {
    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++) {
            Z[i + j*N] = 0;
            for (int k = 0; k < N; k++) Z[i + j*N] += X[i + k*N] * Y[k + j*N];
        }
}

static void verifica(const char *testo, const double *A, const double *B) {
    double err = 0;
    for (int i = 0; i < N*N; i++)
        if (fabs(A[i] - B[i]) > err) err = fabs(A[i] - B[i]);
    printf("Verifica %s: %s \n", testo,
           err < 1e-10 ? "OK" : "FALLITA");
}

// alloca sulla GPU e copia n double
static double *su_gpu(const double *src, int n) {
    double *d;
    CHECK(cudaMalloc(&d, n * sizeof(double)));
    CHECK(cudaMemcpy(d, src, n * sizeof(double), cudaMemcpyHostToDevice));
    return d;
}

static void da_gpu(void *dst, const void *src, size_t byte) {
    CHECK(cudaMemcpy(dst, src, byte, cudaMemcpyDeviceToHost));
}

// 1) PLU: getrf
static void es_plu(cusolverDnHandle_t h, const double *A) {
    double *dLU = su_gpu(A, N*N), *dWork, LU[N*N];
    int *dIpiv, *dInfo, ipiv[N], info, lwork;
    CHECK(cudaMalloc(&dIpiv, N * sizeof(int)));
    CHECK(cudaMalloc(&dInfo, sizeof(int)));
    CHECK(cusolverDnDgetrf_bufferSize(h, N, N, dLU, N, &lwork));
    CHECK(cudaMalloc(&dWork, lwork * sizeof(double)));
    CHECK(cusolverDnDgetrf(h, N, N, dLU, N, dWork, dIpiv, dInfo));
    da_gpu(&info, dInfo, sizeof(int));
    CHECK(info);
    da_gpu(LU, dLU, sizeof(LU));
    da_gpu(ipiv, dIpiv, sizeof(ipiv));

    // ipiv (indici da 1): al passo i la riga i è stata scambiata con ipiv[i]
    int perm[N];
    for (int i = 0; i < N; i++) perm[i] = i;
    for (int i = 0; i < N; i++) std::swap(perm[i], perm[ipiv[i] - 1]);

    double P[N*N] = {0}, L[N*N] = {0}, U[N*N] = {0}, T[N*N], PLU[N*N];
    for (int i = 0; i < N; i++) {
        P[perm[i] + i*N] = 1;                  // così A = P L U, come SciPy
        L[i + i*N] = 1;
        for (int j = 0; j < N; j++)
            if (i > j) L[i + j*N] = LU[i + j*N];
            else       U[i + j*N] = LU[i + j*N];
    }
    stampa("P", P); stampa("L", L); stampa("U", U);
    prodotto(L, U, T); prodotto(P, T, PLU);
    verifica("A = P L U", A, PLU);
    cudaFree(dLU); cudaFree(dWork); cudaFree(dIpiv); cudaFree(dInfo);
}

// 2) Norma 1: cuBLAS calcola la somma dei valori assoluti di ogni colonna
static void es_norma1(cublasHandle_t cb, const double *A) {
    double *dA = su_gpu(A, N*N), norma = 0, somma;
    for (int j = 0; j < N; j++) {
        CHECK(cublasDasum(cb, N, dA + j*N, 1, &somma));
        if (somma > norma) norma = somma;
    }
    printf("\nNorma 1 di A = %.4f\n", norma);
    cudaFree(dA);
}

// 3) QR: geqrf + orgqr
static void es_qr(cusolverDnHandle_t h, const double *A) {
    double *dA = su_gpu(A, N*N), *dTau, *dWork, F[N*N], Q[N*N], R[N*N] = {0}, QR[N*N];
    int *dInfo, info, l1, l2;
    CHECK(cudaMalloc(&dTau, N * sizeof(double)));
    CHECK(cudaMalloc(&dInfo, sizeof(int)));
    CHECK(cusolverDnDgeqrf_bufferSize(h, N, N, dA, N, &l1));
    CHECK(cusolverDnDorgqr_bufferSize(h, N, N, N, dA, N, dTau, &l2));
    int lwork = l1 > l2 ? l1 : l2;
    CHECK(cudaMalloc(&dWork, lwork * sizeof(double)));

    CHECK(cusolverDnDgeqrf(h, N, N, dA, N, dTau, dWork, lwork, dInfo));
    da_gpu(&info, dInfo, sizeof(int));
    CHECK(info);
    da_gpu(F, dA, sizeof(F));                  // R sta nel triangolo superiore
    for (int j = 0; j < N; j++)
        for (int i = 0; i <= j; i++) R[i + j*N] = F[i + j*N];

    CHECK(cusolverDnDorgqr(h, N, N, N, dA, N, dTau, dWork, lwork, dInfo));
    da_gpu(&info, dInfo, sizeof(int));
    CHECK(info);
    da_gpu(Q, dA, sizeof(Q));                  // ora dA contiene Q

    printf("\n"); stampa("Q", Q); stampa("R", R);
    prodotto(Q, R, QR);
    verifica("A = Q R", A, QR);
    cudaFree(dA); cudaFree(dTau); cudaFree(dWork); cudaFree(dInfo);
}

// 4) Autovalori e autovettori destri: Xgeev (A non simmetrica)
static void es_autovalori(cusolverDnHandle_t h, const double *A) {
    typedef std::complex<double> cplx;
    cusolverDnParams_t par;
    CHECK(cusolverDnCreateParams(&par));
    double *dA = su_gpu(A, N*N), *dVR, VR[N*N];
    cuDoubleComplex *dW, W[N];
    int *dInfo, info;
    CHECK(cudaMalloc(&dW, sizeof(W)));
    CHECK(cudaMalloc(&dVR, sizeof(VR)));
    CHECK(cudaMalloc(&dInfo, sizeof(int)));

    size_t byteGpu, byteCpu;
    CHECK(cusolverDnXgeev_bufferSize(h, par,
          CUSOLVER_EIG_MODE_NOVECTOR, CUSOLVER_EIG_MODE_VECTOR, N,
          CUDA_R_64F, dA, N, CUDA_C_64F, dW,
          CUDA_R_64F, NULL, N, CUDA_R_64F, dVR, N,
          CUDA_R_64F, &byteGpu, &byteCpu));
    void *dWork, *hWork = malloc(byteCpu);
    CHECK(cudaMalloc(&dWork, byteGpu));
    CHECK(cusolverDnXgeev(h, par,
          CUSOLVER_EIG_MODE_NOVECTOR, CUSOLVER_EIG_MODE_VECTOR, N,
          CUDA_R_64F, dA, N, CUDA_C_64F, dW,
          CUDA_R_64F, NULL, N, CUDA_R_64F, dVR, N,
          CUDA_R_64F, dWork, byteGpu, hWork, byteCpu, dInfo));
    CHECK(cudaDeviceSynchronize());
    da_gpu(&info, dInfo, sizeof(int));
    CHECK(info);
    da_gpu(W, dW, sizeof(W));
    da_gpu(VR, dVR, sizeof(VR));

    // Matrice reale: per una coppia complessa coniugata, le colonne j e j+1
    // di VR contengono parte reale e parte immaginaria dell'autovettore
    cplx v[N][N];                              // v[j] = autovettore j
    for (int j = 0; j < N; j++) {
        if (W[j].y == 0.0) {
            for (int i = 0; i < N; i++) v[j][i] = VR[i + j*N];
        } else {
            for (int i = 0; i < N; i++) {
                v[j][i]   = cplx(VR[i + j*N],  VR[i + (j+1)*N]);
                v[j+1][i] = std::conj(v[j][i]);
            }
            j++;
        }
    }

    printf("\n");
    for (int j = 0; j < N; j++) {
        cplx lambda(W[j].x, W[j].y);
        double err = 0;
        for (int i = 0; i < N; i++) {
            cplx Av = 0;
            for (int k = 0; k < N; k++) Av += A[i + k*N] * v[j][k];
            if (std::abs(Av - lambda * v[j][i]) > err)
                err = std::abs(Av - lambda * v[j][i]);
        }
        printf("lambda = %9.4f %+9.4fi   v = [", W[j].x, W[j].y);
        for (int i = 0; i < N; i++)
            printf(" %.4f%+.4fi", v[j][i].real(), v[j][i].imag());
        printf(" ]\n  Verifica A v = lambda v: %s \n",
               err < 1e-10 ? "OK" : "FALLITA");
    }
    cusolverDnDestroyParams(par);
    cudaFree(dA); cudaFree(dW); cudaFree(dVR); cudaFree(dInfo); cudaFree(dWork);
    free(hWork);
}

// Extra) SVD: gesvd
static void es_svd(cusolverDnHandle_t h, const double *A) {
    double *dA = su_gpu(A, N*N), *dS, *dU, *dVT, *dWork, *dRwork;
    double S[N], U[N*N], VT[N*N], D[N*N] = {0}, T[N*N], USV[N*N];
    int *dInfo, info, lwork;
    CHECK(cudaMalloc(&dS, sizeof(S)));
    CHECK(cudaMalloc(&dU, sizeof(U)));
    CHECK(cudaMalloc(&dVT, sizeof(VT)));
    CHECK(cudaMalloc(&dRwork, N * sizeof(double)));
    CHECK(cudaMalloc(&dInfo, sizeof(int)));
    CHECK(cusolverDnDgesvd_bufferSize(h, N, N, &lwork));
    CHECK(cudaMalloc(&dWork, lwork * sizeof(double)));
    CHECK(cusolverDnDgesvd(h, 'A', 'A', N, N, dA, N, dS, dU, N, dVT, N,
                           dWork, lwork, dRwork, dInfo));
    da_gpu(&info, dInfo, sizeof(int));
    CHECK(info);
    da_gpu(S, dS, sizeof(S));
    da_gpu(U, dU, sizeof(U));
    da_gpu(VT, dVT, sizeof(VT));

    printf("\nValori singolari =");
    for (int i = 0; i < N; i++) { printf(" %.4f", S[i]); D[i + i*N] = S[i]; }
    printf("\n");
    prodotto(D, VT, T); prodotto(U, T, USV);
    verifica("A = U S V^T", A, USV);
    cudaFree(dA); cudaFree(dS); cudaFree(dU); cudaFree(dVT);
    cudaFree(dWork); cudaFree(dRwork); cudaFree(dInfo);
}

int main() {
    const double righe[N][N] = {{2, 0,  7, -4},
                                {5, 8,  3,  8},
                                {0, 4, -6,  7},
                                {9, 1,  3,  2}};
    double A[N*N];                             // conversione per colonne
    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++) A[i + j*N] = righe[i][j];

    cusolverDnHandle_t h;
    cublasHandle_t cb;
    CHECK(cusolverDnCreate(&h));
    CHECK(cublasCreate(&cb));

    es_plu(h, A);
    es_norma1(cb, A);
    es_qr(h, A);
    es_autovalori(h, A);
    es_svd(h, A);

    cublasDestroy(cb);
    cusolverDnDestroy(h);
    return 0;
}
