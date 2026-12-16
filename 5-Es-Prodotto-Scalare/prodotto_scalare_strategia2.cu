/*
Prodotto scalare di due vettori - Strategia II (1-divergente con shared memory)
1. Configurazione 1D ottimale selezionata in base alla Compute Capability della GPU;
2. Riduzione parziale per blocco in shared memory (Strategia II) sul device;
3. Somma finale dei risultati parziali sull'host + verifica seriale completa.
*/

#include <assert.h>
#include <stdio.h>
#include <cuda.h>
#include <time.h>
#include <math.h>

float sommaCPU(float *v, int n);
float prodottoScalareCPU(const float *a, const float *b, int n);
int selezionaBlockDimOttimale(cudaDeviceProp prop);
__global__ void ProdGPU_Reduction_S2(float *v, const float *a, const float *b, int N);

int main() {
    float *h_a, *h_b, *h_v, h_res, h_res_cpu;
    float *d_a, *d_b, *d_v;
    int N;
    size_t nBytes, nBytesV, sBytes;
    dim3 gridDim, blockDim;
    float elapsed;

    printf("***\t PRODOTTO SCALARE - STRATEGIA II \t***\n");
    printf("Inserire la dimensione degli array N: ");
    scanf("%d", &N);

    // 1. Interrogazione della GPU e scelta ottimale rispetto alla Compute Capability
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);

    // optThreads = 512 threads
    int optThreads = selezionaBlockDimOttimale(prop);
    blockDim.x = optThreads;
    gridDim.x = N / blockDim.x + ((N % blockDim.x) == 0 ? 0 : 1);

    int residentBlocksPerSM = prop.maxThreadsPerMultiProcessor / blockDim.x;
    if (residentBlocksPerSM > prop.maxBlocksPerMultiProcessor) {
        residentBlocksPerSM = prop.maxBlocksPerMultiProcessor;
    }
    int activeThreadsPerSM = residentBlocksPerSM * blockDim.x;

    printf("\n--- ANALISI HARDWARE E CONFIGURAZIONE ---\n");
    printf("GPU: %s (Compute Capability %d.%d)\n", prop.name, prop.major, prop.minor);
    printf("SM: %d | Max thread/SM: %d | Max blocchi/SM: %d\n",
           prop.multiProcessorCount, prop.maxThreadsPerMultiProcessor, prop.maxBlocksPerMultiProcessor);
    printf("Configurazione 1D: gridDim.x = %u blocchi, blockDim.x = %u thread\n",
           gridDim.x, blockDim.x);
    printf("Blocchi residenti/SM: %d | Thread attivi/SM: %d (Occupancy: %.1f%%)\n\n",
           residentBlocksPerSM, activeThreadsPerSM,
           100.0f * activeThreadsPerSM / prop.maxThreadsPerMultiProcessor);

    // Dimensione dei vetori di input
    nBytes = (size_t)N * sizeof(float);
    // Dimensione del vettore delle somme parziali (uno per blocco)
    nBytesV = (size_t)gridDim.x * sizeof(float);
    // dimensione della shared memory dinamica: un float per ogni thread del blocco
    sBytes = (size_t)blockDim.x * sizeof(float);

    // Allocazione memoria Host e Device
    h_a = (float *)malloc(nBytes);
    h_b = (float *)malloc(nBytes);
    h_v = (float *)malloc(nBytesV);
    cudaMalloc((void **)&d_a, nBytes);
    cudaMalloc((void **)&d_b, nBytes);
    cudaMalloc((void **)&d_v, nBytesV);

    // Inizializzazione vettori a e b (assumono valore casuale tra -2 e 2)
    srand((unsigned)time(NULL));
    for (int i = 0; i < N; i++) {
        h_a[i] = (float)(rand() % 5 - 2);
        h_b[i] = (float)(rand() % 5 - 2);
    }

    // Copio i vettori Host -> Device
    cudaMemcpy(d_a, h_a, nBytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, h_b, nBytes, cudaMemcpyHostToDevice);

    // Inizializzo il vettore dei risultati a zero
    memset(h_v, 0, nBytesV);
    cudaMemset(d_v, 0, nBytesV);

    // --- ESECUZIONE SU GPU + SOMMA PARZIALI SU HOST ---
    // calcolo del tempo
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);
    // lancio del kernel, viene inclusa anche la dimensione della shared memory dinamica
    ProdGPU_Reduction_S2<<<gridDim, blockDim, sBytes>>>(d_v, d_a, d_b, N);

    // Copia del vettore delle somme parziali dal Device -> Host
    cudaMemcpy(h_v, d_v, nBytesV, cudaMemcpyDeviceToHost);

    // Somma finale sull'host
    // calcolo avviene su CPU
    h_res = sommaCPU(h_v, gridDim.x);

    // calcolato il tempo di fine esecuzione
    cudaEventRecord(stop);
    // assicura che tutti siano arrivati all'evento stop prima di registrare il tempo
    cudaEventSynchronize(stop);
    // tempo tra i due eventi in millisecondi
    cudaEventElapsedTime(&elapsed, start, stop);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    printf("Tempo totale Strategia II (GPU + riduzione Host) = %f ms\n", elapsed);

    // /* DEBUG
    // --- CALCOLO SERIALE COMPLETO SU CPU (per verifica correttezza) ---
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start);
    h_res_cpu = prodottoScalareCPU(h_a, h_b, N);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&elapsed, start, stop);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    printf("Tempo prodotto scalare seriale completo CPU = %f ms\n", elapsed);
    

    if (N < 20) {
        printf("\nVettore A: ");
        for (int i = 0; i < N; i++) 
            printf("%.2f ", h_a[i]);
        printf("\nVettore B: ");
        for (int i = 0; i < N; i++) 
            printf("%.2f ", h_b[i]);
        printf("\nVettore somme parziali W: ");
        for (unsigned int i = 0; i < gridDim.x; i++) 
            printf("%.2f ", h_v[i]);
        printf("\n");
    }

    printf("Risultato [GPU+Host]: %.2f\n", h_res);

    // /* DEBUG 
    printf("\nRisultato GPU+Host: %.2f | Risultato CPU seriale: %.2f | Errore assoluto: %e\n",
           h_res, h_res_cpu, fabsf(h_res - h_res_cpu));
           

    free(h_a); free(h_b); free(h_v);
    cudaFree(d_a); cudaFree(d_b); cudaFree(d_v);

    return 0;
}

// Prodotto scalare seriale
float prodottoScalareCPU(const float *a, const float *b, int n) {
    float sum = 0.0f;
    for (int i = 0; i < n; i++)
        sum += a[i] * b[i];
    return sum;
}


// Seriale - Somma finale su host (CPU) dei risultati parziali prodotti dai blocchi GPU
// produce uno scalare
float sommaCPU(float *v, int n) {
    float sum = 0.0f;
    for (int i = 0; i < n; i++)
        sum += v[i];
    return sum;
}


// Kernel Strategia II: riduzione ad albero con passo crescente 2^k (1-divergente)
__global__ void ProdGPU_Reduction_S2(float *v, const float *a, const float *b, int N) {
    int nthrd = blockDim.x;
    int menum = threadIdx.x;

    // Memoria condivisa dinamica
    extern __shared__ float s[];

    // indice globale del thread
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    s[menum] = (idx < N) ? (a[idx] * b[idx]) : 0.0f;    // evitiamo bank conflict
    __syncthreads();

    int passi = 0, p = nthrd;
    while (p > 1) {
        p >>= 1;
        passi++;
    }

    for (int k = 0; k < passi; k++) {
        int dist = 1 << k;        // 2^k
        int temp = 1 << (k + 1);  // 2^(k+1)

        // divergenza: t inattivi
        if ((menum % temp) == 0) {
            int recvBy = menum + dist;
            if (recvBy < nthrd) {
                s[menum] += s[recvBy];
            }
        }
        __syncthreads();
    }

    if (menum == 0) {
        v[blockIdx.x] = s[0];
    }
}





// Seleziona una potenza di 2 ottimale in base alla Compute Capability
int selezionaBlockDimOttimale(cudaDeviceProp prop) {
    // CC 1.x supporta max 512 thread/blocco: 256 garantisce 100% occupancy (768 o 1024 th/SM)
    if (prop.major == 1) return 256;

    // Per CC >= 2.0 (7.5 T4 -> 1024 th/SM; 8.6 -> 1536 th/SM; 8.0/9.0 -> 2048 th/SM),
    // 512 e' potenza di 2 e divide esattamente 1024, 1536 e 2048 (100% occupancy).
    int candidate = 512;
    if (candidate <= prop.maxThreadsPerBlock &&
        (prop.maxThreadsPerMultiProcessor % candidate) == 0 &&
        (prop.maxThreadsPerMultiProcessor / candidate) <= prop.maxBlocksPerMultiProcessor) {
        return candidate;
    }
    return 256; // Fallback potenza di 2
}