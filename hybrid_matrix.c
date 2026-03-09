// MPI: Distributed computing across multiple processes/machines
#include <mpi.h>
// OpenMP: Shared-memory parallelism using multiple threads within a process
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>

#define N 1024  // Matrix dimensions: 1024x1024

int main(int argc, char *argv[])
{
    int rank, size;           // rank: this process's ID, size: total number of processes
    int rows_per_process;     // How many rows each process will handle

    // Initialize MPI environment
    MPI_Init(&argc,&argv);
    MPI_Comm_rank(MPI_COMM_WORLD,&rank);  // Get this process's rank (0, 1, 2, ...)
    MPI_Comm_size(MPI_COMM_WORLD,&size);  // Get total number of processes

    // Divide matrix rows equally among all processes
    rows_per_process = N / size;

    // Memory allocation strategy:
    double *A = NULL;  // Only rank 0 needs full matrix A
    double *B = (double*)malloc(N * N * sizeof(double));  // All processes need full matrix B
    double *C = NULL;  // Only rank 0 needs full result matrix C

    // Only the master process (rank 0) initializes the matrices
    if(rank == 0)
    {
        A = (double*)malloc(N * N * sizeof(double));
        C = (double*)malloc(N * N * sizeof(double));

        srand(1);  // Fixed seed for reproducible results
        // Initialize matrices A and B with random values (0-9)
        // Using 1D array indexing: A[i*N + j] accesses row i, column j
        for(int i = 0; i < N; i++)
        {
            for(int j = 0; j < N; j++)
            {
                A[i*N + j] = rand() % 10;
                B[i*N + j] = rand() % 10;
            }
        }
    }

    // BROADCAST: Send matrix B from rank 0 to all other processes
    // All processes need the complete matrix B for multiplication
    MPI_Bcast(B, N*N, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    // Each process allocates space for its portion of the work
    double *local_A = (double*)malloc(rows_per_process * N * sizeof(double));  // Subset of rows from A
    double *local_C = (double*)malloc(rows_per_process * N * sizeof(double));  // Partial results

    // SCATTER: Distribute rows of matrix A from rank 0 to all processes
    // Each process receives 'rows_per_process' rows to work on
    MPI_Scatter(A, rows_per_process*N, MPI_DOUBLE,
                local_A, rows_per_process*N, MPI_DOUBLE,
                0, MPI_COMM_WORLD);

    double start = MPI_Wtime();  // Start timing (only times the computation, not setup)

    // === HYBRID PARALLELISM: MPI + OpenMP ===
    // MPI Level: Each process works on different rows
    // OpenMP Level: Within each process, multiple threads share the row workload
    #pragma omp parallel for  // OpenMP parallelizes the outer loop across CPU cores
    for(int i = 0; i < rows_per_process; i++)  // Each process handles only its assigned rows
    {
        for(int j = 0; j < N; j++)  // For each column in result
        {
            local_C[i*N + j] = 0;
            for(int k = 0; k < N; k++)  // Dot product: row of A * column of B
            {
                local_C[i*N + j] += local_A[i*N + k] * B[k*N + j];
            }
        }
    }

    // GATHER: Collect all partial results from all processes back to rank 0
    // Rank 0 will have the complete matrix C after this
    MPI_Gather(local_C, rows_per_process*N, MPI_DOUBLE,
               C, rows_per_process*N, MPI_DOUBLE,
               0, MPI_COMM_WORLD);

    double end = MPI_Wtime();  // Stop timing

    // Only rank 0 (master process) prints results and writes output file
    if(rank == 0)
    {
        printf("Hybrid MPI+OpenMP Execution Time: %f seconds\n", end - start);

        // Write the complete result matrix to file for verification
        FILE *fout = fopen("hybrid_output.txt", "w");
        if(fout == NULL) { perror("File open failed"); return 1; }

        for(int i = 0; i < N; i++)
        {
            for(int j = 0; j < N; j++)
            {
                fprintf(fout, "%f ", C[i*N + j]);
            }
            fprintf(fout, "\n");
        }
        fclose(fout);
    }

    // Clean up dynamically allocated memory
    free(B);         // All processes allocated B
    free(local_A);   // All processes allocated local_A
    free(local_C);   // All processes allocated local_C
    if(rank == 0)    // Only rank 0 allocated full A and C
    {
        free(A);
        free(C);
    }

    MPI_Finalize();  // Shut down MPI environment
    return 0;
}