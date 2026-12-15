/*
Somma di due matrici rettangolari di dimensione N x M
Esercitazione 4b: Somma di due Matrici rettangolari di dimensione NxM.

1. Memorizzazione in array monodimensionali;
2. Griglia 2D di (Bx, By) blocchi e blocchi 2D di (Tx, Ty) thread;
3. Configurazione singola ottimale selezionata in base alla Compute Capability;
4. Calcolo dei blocchi residenti per SM e dei thread attivi.
*/
#include <assert.h>
#include <stdio.h>
#include <cuda.h>
#include <time.h>
#include <math.h>

void sommaCPU(float *a, float *b, float *c, int n, int m);
__global__ void sommaGPU(float *a, float *b, float *c, int n, int m);
void stampaProprietaGPU(cudaDeviceProp prop);
void selezionaConfigurazioneOttimale(cudaDeviceProp prop, int *Tx, int *Ty);
void stampaAnalisiOccupancy(cudaDeviceProp prop, int Tx, int Ty, int Bx, int By);

int main() {
    float *h_A, *h_B, *h_C, *h_C_cpu;
    float *d_A, *d_B, *d_C;
    int N, M;
    long long numElementi;
    size_t nBytes;
    dim3 gridDim, blockDim;
    float elapsed;

    printf("***\t SOMMA DI DUE MATRICI RETTANGOLARI (N x M) \t***\n");
    printf("Inserisci il numero di righe N: ");
    scanf(" %d", &N);
    printf("Inserisci il numero di colonne M: ");
    scanf(" %d", &M);

    numElementi = (long long)N * M;
    nBytes = (size_t)numElementi * sizeof(float);

    // Allocazione memoria Host
    h_A = (float *)malloc(nBytes);
    h_B = (float *)malloc(nBytes);
    h_C = (float *)malloc(nBytes);
    h_C_cpu = (float *)malloc(nBytes);

    // Allocazione memoria Device
    cudaMalloc((void **)&d_A, nBytes);
    cudaMalloc((void **)&d_B, nBytes);
    cudaMalloc((void **)&d_C, nBytes);

    // Inizializzazione randomica delle matrici sull'Host
    srand((unsigned int)time(0));
    for (long long i = 0; i < numElementi; i++) {
        h_A[i] = rand() % 10;
        h_B[i] = rand() % 10;
    }

    // Copia delle matrici dall'Host al Device
    cudaMemcpy(d_A, h_A, nBytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B, nBytes, cudaMemcpyHostToDevice);

    // Azzeramento buffer dei risultati     // da RAM e VRAM
    memset(h_C, 0, nBytes);
    memset(h_C_cpu, 0, nBytes);
    cudaMemset(d_C, 0, nBytes);

    // Recupero proprietà e Compute Capability della GPU
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);

    stampaProprietaGPU(prop);

    // Selezione dell'unica configurazione ottimale (Tx, Ty) per la Compute Capability
    int Tx, Ty;
    selezionaConfigurazioneOttimale(prop, &Tx, &Ty);

    // Configurazione 2D: blocchi (Tx, Ty) e griglia (Bx, By)
    // Asse X -> colonne (M), Asse Y -> righe (N)
    blockDim.x = Tx;
    blockDim.y = Ty;
    blockDim.z = 1;

    int Bx = M / Tx + ((M % Tx) == 0 ? 0 : 1);
    int By = N / Ty + ((N % Ty) == 0 ? 0 : 1);
    gridDim.x = Bx;
    gridDim.y = By;
    gridDim.z = 1;

    printf("\n====================================================\n");
    printf("CONFIGURAZIONE OTTIMALE: Blocchi (Tx=%d, Ty=%d), Griglia (Bx=%d, By=%d)\n",
           Tx, Ty, Bx, By);
    stampaAnalisiOccupancy(prop, Tx, Ty, Bx, By);

    // --- CALCOLO SU GPU ---
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);
    sommaGPU<<<gridDim, blockDim>>>(d_A, d_B, d_C, N, M);
    cudaEventRecord(stop);

    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&elapsed, start, stop);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    printf("\nTempo GPU = %f ms\n", elapsed);

    // Copia risultato dal Device all'Host
    cudaMemcpy(h_C, d_C, nBytes, cudaMemcpyDeviceToHost);

    // --- CALCOLO SU CPU (riferimento seriale) ---
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);
    sommaCPU(h_A, h_B, h_C_cpu, N, M);
    cudaEventRecord(stop);

    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&elapsed, start, stop);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    // Tempo CPU
    printf("Tempo CPU = %f ms\n", elapsed);

    // Verifica correttezza confronto CPU vs GPU
    float maxErrore = 0.0f;
    for (long long i = 0; i < numElementi; i++) {
        float diff = fabsf(h_C[i] - h_C_cpu[i]);
        if (diff > maxErrore) maxErrore = diff;
    }
    printf("Verifica correttezza (errore massimo): %e\n", maxErrore);

    // Stampa delle matrici se N e M sono piccoli (es. <= 6)
    if (N <= 6 && M <= 6) {
        printf("\nMatrice A (%d x %d):\n", N, M);
        for (int i = 0; i < N; i++) {
            for (int j = 0; j < M; j++) printf("%6.1f ", h_A[i * M + j]);
            printf("\n");
        }
        printf("\nMatrice B (%d x %d):\n", N, M);
        for (int i = 0; i < N; i++) {
            for (int j = 0; j < M; j++) printf("%6.1f ", h_B[i * M + j]);
            printf("\n");
        }
        printf("\nMatrice Somma C (%d x %d):\n", N, M);
        for (int i = 0; i < N; i++) {
            for (int j = 0; j < M; j++) printf("%6.1f ", h_C[i * M + j]);
            printf("\n");
        }
    }

    // Deallocazione memoria
    free(h_A); free(h_B); free(h_C); free(h_C_cpu);
    cudaFree(d_A); cudaFree(d_B); cudaFree(d_C);

    return 0;
}

// Seriale - Somma matrici rettangolari N x M su CPU (array 1D Row-Major)
void sommaCPU(float *a, float *b, float *c, int n, int m) {
    for (int row = 0; row < n; row++) {
        for (int col = 0; col < m; col++) {
            int idx = row * m + col;
            c[idx] = a[idx] + b[idx];
        }
    }
}

// Parallelo - Somma matrici rettangolari N x M su GPU          //offset
__global__ void sommaGPU(float *a, float *b, float *c, int n, int m) {
    int col = threadIdx.x + blockIdx.x * blockDim.x;
    int row = threadIdx.y + blockIdx.y * blockDim.y;

    if (row < n && col < m) {
        int idx = row * m + col;
        c[idx] = a[idx] + b[idx];
    }
}



// Stampa delle proprieta' hardware e della Compute Capability della GPU
void stampaProprietaGPU(cudaDeviceProp prop) {
    printf("\n--- PROPRIETA' HARDWARE E COMPUTE CAPABILITY ---\n");
    printf("Dispositivo: %s\n", prop.name);
    printf("Compute Capability: %d.%d\n", prop.major, prop.minor);
    printf("Numero Streaming Multiprocessor (SM): %d\n", prop.multiProcessorCount);
    printf("Warp size: %d | Max thread/blocco: %d | Max thread/SM: %d | Max blocchi/SM: %d\n",
           prop.warpSize,
           prop.maxThreadsPerBlock,
           prop.maxThreadsPerMultiProcessor,
           prop.maxBlocksPerMultiProcessor);
}



// Selezione configurazione ottimale (Tx, Ty) rispetto alla Compute Capability
void selezionaConfigurazioneOttimale(cudaDeviceProp prop, int *Tx, int *Ty) {
    if (prop.major == 1) {
        // CC 1.x: maxThreadsPerBlock = 512, maxThreadsPerSM = 768 o 1024
        *Tx = 16;
        *Ty = 16; // 256 thread -> 3 o 4 blocchi/SM (100% occupancy)
    } else {
        // CC >= 2.0 (es. CC 7.5 Tesla T4, CC 8.0/8.6/8.9, CC 9.0):
        // Tx = 32 allinea ogni riga del blocco a un warp (128 byte coalescenti).
        // Ty = 16 -> 512 thread/blocco divide esattamente 1024 (2 blocchi),
        // 1536 (3 blocchi) e 2048 (4 blocchi), garantendo 100% occupancy.
        int candTx = prop.warpSize; // 32
        int candTy = 16;            // 32 * 16 = 512 thread
        int candThreads = candTx * candTy;

        int blocksPerSM = prop.maxThreadsPerMultiProcessor / candThreads;
        if (blocksPerSM > prop.maxBlocksPerMultiProcessor) {
            blocksPerSM = prop.maxBlocksPerMultiProcessor;
        }

        if (candThreads <= prop.maxThreadsPerBlock &&
            blocksPerSM * candThreads == prop.maxThreadsPerMultiProcessor) {
            *Tx = candTx;
            *Ty = candTy;
        } else {
            // Fallback universale a 256 thread (16 x 16)
            *Tx = 16;
            *Ty = 16;
        }
    }
}



// Calcolo blocchi residenti per SM e thread attivi
void stampaAnalisiOccupancy(cudaDeviceProp prop, int Tx, int Ty, int Bx, int By) {
    int threadsPerBlock = Tx * Ty;
    int maxThreadsPerSM = prop.maxThreadsPerMultiProcessor;
    int maxBlocksPerSM = prop.maxBlocksPerMultiProcessor;
    int numSM = prop.multiProcessorCount;

    int blocksByThreads = maxThreadsPerSM / threadsPerBlock;
    int residentBlocksPerSM = (blocksByThreads < maxBlocksPerSM) ? blocksByThreads : maxBlocksPerSM;

    int activeThreadsPerSM = residentBlocksPerSM * threadsPerBlock;
    int maxActiveThreadsGPU = activeThreadsPerSM * numSM;
    float occupancy = ((float)activeThreadsPerSM / maxThreadsPerSM) * 100.0f;

    long long totalGridBlocks = (long long)Bx * By;
    long long maxResidentBlocksGPU = (long long)residentBlocksPerSM * numSM;
    long long effectiveConcurrentThreads = (totalGridBlocks < maxResidentBlocksGPU)
                                           ? (totalGridBlocks * threadsPerBlock)
                                           : maxActiveThreadsGPU;

    printf("-> Thread per blocco (Tx x Ty): %d (%d warp)\n",
           threadsPerBlock, threadsPerBlock / prop.warpSize);
    printf("-> Blocchi residenti in uno SM: %d\n", residentBlocksPerSM);
    printf("-> Thread attivi per SM: %d / %d (Occupancy teorica: %.1f%%)\n",
           activeThreadsPerSM, maxThreadsPerSM, occupancy);
    printf("-> Capacita' massima thread attivi sull'intera GPU (%d SM): %d\n",
           numSM, maxActiveThreadsGPU);
    printf("-> Thread attivi contemporaneamente per questa griglia (%dx%d blocchi): %lld\n",
           Bx, By, effectiveConcurrentThreads);
}