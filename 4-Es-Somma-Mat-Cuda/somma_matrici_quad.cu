/*
Esercitazione 4a: Somma di due Matrici quadrate di dimensione N.

Somma di due matrici quadrate di dimensione N x N
1. Memorizzazione in array monodimensionali;
2. Configurazione 2D di B x B blocchi e T x T thread per due diversi valori di T;
3. Calcolo dei blocchi residenti per SM e dei thread attivi in base alla GPU.
*/

#include <assert.h>
#include <stdio.h>
#include <cuda.h>
#include <time.h>
#include <math.h>

void sommaCPU(float *a, float *b, float *c, int n);
__global__ void sommaGPU(float *a, float *b, float *c, int n);
void stampaProprietaGPU(cudaDeviceProp prop);
void stampaAnalisiOccupancy(cudaDeviceProp prop, int T, int B);

int main() {
    float *h_A, *h_B, *h_C, *h_C_cpu;
    float *d_A, *d_B, *d_C;
    int N, numElementi, nBytes;
    dim3 gridDim, blockDim;
    float elapsed; // calcolo del tempo

    // Due diversi valori di T per la dimensione TxT dei blocchi
    int valori_T[2] = {16, 32};

    printf("***\t SOMMA DI DUE MATRICI QUADRATE (N x N) \t***\n");
    printf("Inserisci la dimensione N della matrice: ");
    scanf(" %d", &N);

    numElementi = N * N;
    nBytes = numElementi * sizeof(float);

    // Allocazione memoria Host
    h_A = (float *)malloc(nBytes);
    h_B = (float *)malloc(nBytes);
    h_C = (float *)malloc(nBytes);
    h_C_cpu = (float *)malloc(nBytes);

    // Allocazione memoria Device
    cudaMalloc((void **)&d_A, nBytes);
    cudaMalloc((void **)&d_B, nBytes);
    cudaMalloc((void **)&d_C, nBytes);

    // Inizializzazione randomica delle matrici (segue ora attuale del sistema)
    srand((unsigned int)time(0));
    for (int i = 0; i < numElementi; i++) {
        h_A[i] = rand() % 10;
        h_B[i] = rand() % 10;
    }

    // Copia delle matrici dall'host al device
    cudaMemcpy(d_A, h_A, nBytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B, nBytes, cudaMemcpyHostToDevice);

    // --- CALCOLO SU CPU (riferimento seriale) ---
    memset(h_C_cpu, 0, nBytes);
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);
    sommaCPU(h_A, h_B, h_C_cpu, N);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&elapsed, start, stop);
    printf("\nTempo CPU (seriale) = %f ms\n", elapsed);

    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    // Recupero proprietà della GPU utilizzata (device 0)
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);

    stampaProprietaGPU(prop);

    //  TEST DELLE DUE CONFIGURAZIONI DEL KERNEL 
    for (int k = 0; k < 2; k++) {
        int T = valori_T[k];

        if (T * T > prop.maxThreadsPerBlock) {
            printf("\nConfigurazione T=%d non valida: %d thread superano il limite di %d.\n",
                   T, T * T, prop.maxThreadsPerBlock);
            continue;
        }

        // Azzeramento buffer dei risultati     // da RAM e VRAM
        memset(h_C, 0, nBytes);
        cudaMemset(d_C, 0, nBytes);

        // Configurazione 2D: blocchi TxT e griglia BxB
        blockDim.x = T;
        blockDim.y = T;
        blockDim.z = 1;

        int B = N / T + ((N % T) == 0 ? 0 : 1);
        gridDim.x = B;
        gridDim.y = B;
        gridDim.z = 1;

        printf("\n====================================================\n");
        printf("CONFIGURAZIONE %d: Blocchi (%d x %d), Griglia (%d x %d)\n", k + 1, T, T, B, B);
        stampaAnalisiOccupancy(prop, T, B);

        // Misurazione tempo GPU
        cudaEventCreate(&start);
        cudaEventCreate(&stop);

        cudaEventRecord(start);
        sommaGPU<<<gridDim, blockDim>>>(d_A, d_B, d_C, N);
        cudaEventRecord(stop);

        cudaEventSynchronize(stop);
        cudaEventElapsedTime(&elapsed, start, stop);
        cudaEventDestroy(start);
        cudaEventDestroy(stop);

        printf("Tempo GPU = %f ms\n", elapsed);

        // Copia del risultato dal Device all'Host
        cudaMemcpy(h_C, d_C, nBytes, cudaMemcpyDeviceToHost);

        // Verifica correttezza confronto CPU vs GPU
        float maxErrore = 0.0f;
        for (int i = 0; i < numElementi; i++) {
            float diff = fabsf(h_C[i] - h_C_cpu[i]);
            if (diff > maxErrore) maxErrore = diff;
        }
        printf("Verifica correttezza (errore massimo): %e\n", maxErrore);
    }

    // Stampa delle matrici se N è piccolo (es. N <= 6)
    if (N <= 6) {
        printf("\nMatrice A:\n");
        for (int i = 0; i < N; i++) {
            for (int j = 0; j < N; j++) printf("%6.1f ", h_A[i * N + j]);
            printf("\n");
        }
        printf("\nMatrice B:\n");
        for (int i = 0; i < N; i++) {
            for (int j = 0; j < N; j++) printf("%6.1f ", h_B[i * N + j]);
            printf("\n");
        }
        printf("\nMatrice Somma C:\n");
        for (int i = 0; i < N; i++) {
            for (int j = 0; j < N; j++) printf("%6.1f ", h_C[i * N + j]);
            printf("\n");
        }
    }

    // Deallocazione memoria
    free(h_A); free(h_B); free(h_C); free(h_C_cpu);
    cudaFree(d_A); cudaFree(d_B); cudaFree(d_C);

    return 0;
}

// Seriale - Somma matrici su CPU (memorizzate in array 1D)
void sommaCPU(float *a, float *b, float *c, int n) {
    for (int row = 0; row < n; row++) {
        for (int col = 0; col < n; col++) {
            int idx = row * n + col;
            c[idx] = a[idx] + b[idx];
        }
    }
}

// Parallelo - Somma matrici su GPU con griglia 2D e blocchi 2D     //offset
__global__ void sommaGPU(float *a, float *b, float *c, int n) {
    int col = threadIdx.x + blockIdx.x * blockDim.x;
    int row = threadIdx.y + blockIdx.y * blockDim.y;

    if (row < n && col < n) {
        int idx = row * n + col;
        c[idx] = a[idx] + b[idx];
    }
}

// Stampa delle proprieta' hardware e della Compute Capability della GPU
void stampaProprietaGPU(cudaDeviceProp prop) {
    printf("\n--- PROPRIETA' GPU RILEVATA ---\n");
        printf("Dispositivo: %s\n", prop.name);
        printf("Numero Streaming Multiprocessor (SM): %d\n", prop.multiProcessorCount);
        printf("Max thread per SM: %d | Max blocchi per SM: %d | Max thread per blocco: %d\n",
            prop.maxThreadsPerMultiProcessor,
            prop.maxBlocksPerMultiProcessor,
            prop.maxThreadsPerBlock);
}

// Calcolo blocchi residenti per SM e thread attivi
void stampaAnalisiOccupancy(cudaDeviceProp prop, int T, int B) {
    int threadsPerBlock = T * T;
    int maxThreadsPerSM = prop.maxThreadsPerMultiProcessor;
    int maxBlocksPerSM = prop.maxBlocksPerMultiProcessor;
    int numSM = prop.multiProcessorCount;

    // 1. Limite dettato dal numero massimo di thread per SM
    int blocksByThreads = maxThreadsPerSM / threadsPerBlock;

    // 2. Il numero effettivo di blocchi residenti per SM e' il minimo tra i due vincoli
    int residentBlocksPerSM = (blocksByThreads < maxBlocksPerSM) ? blocksByThreads : maxBlocksPerSM;

    // 3. Thread attivi per singolo SM e su tutta la GPU
    int activeThreadsPerSM = residentBlocksPerSM * threadsPerBlock;
    int maxActiveThreadsGPU = activeThreadsPerSM * numSM;
    float occupancy = ((float)activeThreadsPerSM / maxThreadsPerSM) * 100.0f;

    // 4. Thread effettivamente lanciati dalla griglia BxB (nel caso N sia piccolo e non saturi tutti gli SM)
    long long totalGridBlocks = (long long)B * B;
    long long maxResidentBlocksGPU = (long long)residentBlocksPerSM * numSM;
    long long effectiveConcurrentThreads = (totalGridBlocks < maxResidentBlocksGPU)
                                           ? (totalGridBlocks * threadsPerBlock)
                                           : maxActiveThreadsGPU;

    printf("-> Thread per blocco (T x T): %d\n", threadsPerBlock);
    printf("-> Blocchi residenti in uno SM: %d\n", residentBlocksPerSM);
    printf("-> Thread attivi per SM: %d / %d (Occupancy teorica: %.1f%%)\n",
           activeThreadsPerSM, maxThreadsPerSM, occupancy);
    printf("-> Capacita' massima thread attivi sull'intera GPU (%d SM): %d\n",
           numSM, maxActiveThreadsGPU);
    printf("-> Thread attivi contemporaneamente per questa griglia (%dx%d blocchi): %lld\n",
           B, B, effectiveConcurrentThreads);
}


// fine main