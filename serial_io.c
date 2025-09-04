#include "mpi.h"
#include <stdio.h>
#include <stdlib.h>
#include <float.h>
#include <unistd.h>

// Helper function to compute index in grid array
int grid_index(int x, int y, int z, int nx, int ny)
{
    return z * ny * nx + y * nx + x;
}

int get_rank_from_coords(int x, int y, int z, int PX, int PY)
{
    return z * (PX * PY) + y * PX + x;
}

void halo_exchange_face_recv(void* buf, int face_size, int rank_Y, int rank_X, int rank_Z, int tag, int PX, int PY, MPI_Comm comm)
{
    int neigh_rank  = get_rank_from_coords(rank_X, rank_Y, rank_Z, PX, PY); //CHANGE
    MPI_Recv(buf, face_size, MPI_FLOAT, neigh_rank, tag, comm, MPI_STATUS_IGNORE);
}

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    // Formatting for the command line arguments.
    if (argc < 10)
    {
        if (rank == 0)
            printf("Usage: %s <input_file> <PX> <PY> <PZ> <NX> <NY> <NZ> <NC> <output_file>\n", argv[0]);
        MPI_Finalize();
        return -1;
    }

    // Reading command line arguments.
    char *input_filename = argv[1];
    int PX = atoi(argv[2]);
    int PY = atoi(argv[3]);
    int PZ = atoi(argv[4]);
    int NX = atoi(argv[5]);
    int NY = atoi(argv[6]);
    int NZ = atoi(argv[7]);
    int NC = atoi(argv[8]);
    char *output_filename = argv[9];

    // Ensure that number of processes in all directions add up to the size mentioned in mpi call statement.
    if (PX * PY * PZ != size)
    {
        if (rank == 0)
            printf("Error: PX*PY*PZ must equal the number of processes.\n");
        MPI_Finalize();
        return 1;
    }

    // Timers: T1: Init, T2: after file read & distribution, T3: after main code, T4: Finalize
    double t1, t2, t3, t4;

    t1 = MPI_Wtime();

    // ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
    // Reading the input file and distributing the data to all processes.

    // Find the dimension of the subdomain for each process.
    // Find the rank of the subdomain in the global domain.

    int total_points = NX * NY * NZ * NC;

    int sub_x = NX/PX;
    int extra_x = NX%PX;
    int last_x = sub_x + extra_x;

    int sub_y = NY/PY;
    int extra_y = NY%PY;
    int last_y = sub_y + extra_y;

    int sub_z = NZ/PZ;
    int extra_z = NZ%PZ;
    int last_z = sub_z + extra_z;

    int rank_Z = rank / (PX*PY);
    int twod_rank = rank % (PX*PY);
    int rank_X = twod_rank % PX;
    int rank_Y = twod_rank / PX;

    int xdim, ydim, zdim;

    if(rank_X == PX - 1) xdim = last_x;
    else xdim = sub_x;

    if(rank_Y == PY - 1) ydim = last_y;
    else ydim = sub_y;

    if(rank_Z == PZ - 1) zdim = last_z;
    else zdim = sub_z;

    int process_data_size = NC * xdim * ydim * zdim;

    float *data = NULL; // REVIEW : Why was it 4 stars?
    if (rank == 0)
    {
        data = (float *)malloc(sizeof(float) * total_points);
        FILE *in = fopen(input_filename, "r");
        for (int i = 0; i < total_points; i++)
        {
            if(fscanf(in, "%f ", &data[i]) != 1)
            {
                printf("Error reading input file");
                free(data);
                fclose(in);
                MPI_Finalize();
                return -1;
            }
        }
        fclose(in);
    }

    int per_process_starting_coords[4] = {rank_Z * sub_z , rank_Y * sub_y , rank_X * sub_x , 0};
    int per_process_dims[4] = {zdim, ydim, xdim, NC};
    int global_dims[4] = {NZ, NY, NX, NC};

    float *local_data = NULL;
    if(rank == 0)
    {
        for(int process_rank = size - 1; process_rank >= 1; process_rank--)
        {
            int rank_Z_extra = process_rank / (PX*PY);
            int twod_rank_extra = process_rank % (PX*PY);
            int rank_X_extra = twod_rank_extra % PX;
            int rank_Y_extra = twod_rank_extra / PX;

            int xdim_extra, ydim_extra, zdim_extra;

            if(rank_Y_extra == PY - 1) ydim_extra = last_y;
            else ydim_extra = sub_y;

            if(rank_X_extra == PX - 1) xdim_extra = last_x;
            else xdim_extra = sub_x;

            if(rank_Z_extra == PZ - 1) zdim_extra = last_z;
            else zdim_extra = sub_z;

            int start_cords[4] = {rank_Z_extra * sub_z , rank_Y_extra * sub_y , rank_X_extra * sub_x , 0};
            int dims[4] = {zdim_extra, ydim_extra, xdim_extra, NC};


            MPI_Datatype subdomain_vec;

            MPI_Type_create_subarray(4, global_dims, dims, start_cords, MPI_ORDER_C, MPI_FLOAT, &subdomain_vec);
            MPI_Type_commit(&subdomain_vec);
            MPI_Send(data, 1, subdomain_vec, process_rank, process_rank, MPI_COMM_WORLD);
            MPI_Type_free(&subdomain_vec);
        }

        local_data = (float *)malloc(sizeof(float) * process_data_size);
        int i = 0;
        for(int z = 0; z < zdim; z++)
        {
            for(int y = 0; y < ydim; y++)
            {
                for(int x = 0; x < xdim; x++)
                {
                    for(int t = 0; t < NC; t++)
                    {
                        int actual_pos = z * NY * NX * NC + y * NX * NC + x * NC + t;
                        local_data[i] = data[actual_pos];
                        i++;
                    }
                }
            }
        }
    }
    else
    {
        local_data = (float *)malloc(sizeof(float) * process_data_size);
        MPI_Status status;
        MPI_Recv(local_data, process_data_size, MPI_FLOAT, 0, rank, MPI_COMM_WORLD, &status);
        int count = 0;
        MPI_Get_count(&status, MPI_FLOAT, &count);
        if(count != process_data_size)
        {
            printf("Error: Received data size does not match expected size for rank %d\n", rank);
            free(local_data);
            MPI_Finalize();
            return -1;
        }
    } 

    t2 = MPI_Wtime();
    double io_time_local = t2 - t1;


    // check the sending part of the code
    // sleep(2*rank);
    // printf("Checking the sending part of the code for rank %d\n", rank);
    // int iter = 0;
    // for(int z=0; z<zdim; z++)
    // {
    //     for(int y=0; y<ydim; y++)
    //     {
    //         for(int x=0; x<xdim; x++)
    //         {
    //             for(int t=0;t<NC; t++)
    //             {
    //                 printf("%f ", local_data[iter]);
    //                 iter++;
    //             }
    //         }
    //         printf("\n");
    //     }
    // }

    // sleep(10);
    // exit(0);


    // ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
    // required computation for each process.

    int *local_min_count = (int *)malloc(NC * sizeof(int));
    int *local_max_count = (int *)malloc(NC * sizeof(int));
    // printf("done 1\n");
    // TODO : create the following two arrays for the leader processes only
    float *local_global_min = (float *)malloc(sizeof(float) * NC);
    float *local_global_max = (float *)malloc(sizeof(float) * NC);
    // printf("done 2\n");

    // initialize the arrays.
    for (int t = 0; t < NC; t++)
    {
        local_min_count[t] = 0;
        local_max_count[t] = 0;
        local_global_min[t] = FLT_MAX;
        local_global_max[t] = FLT_MIN;
    }

    // format local data and store it in 4d array

    float ****subdomain = (float ****)malloc(zdim * sizeof(float***));
    if(subdomain == NULL)
    {
        perror("Malloc failed for subdomain time steps.");
        exit(EXIT_FAILURE);
    }

    for(int z = 0; z < zdim; z++)
    {
        subdomain[z] =  (float ***) malloc(sizeof(float**) * ydim);
        if(subdomain[z] == NULL)
        {
            perror("Malloc failed for subdomain y-dimension.");
            exit(EXIT_FAILURE);
        }
        for(int y = 0; y < ydim; y++)
        {
            subdomain[z][y] = (float **) malloc(sizeof(float*) * xdim);
            if(subdomain[z][y] == NULL)
            {
                perror("Malloc failed for subdomain z-dimension.");
                exit(EXIT_FAILURE);
            }
            for(int x = 0; x < xdim; x++)
            {
                subdomain[z][y][x] = (float *) malloc(sizeof(float) * NC);
                if(subdomain[z][y][x] == NULL)
                {
                    perror("Malloc failed for subdomain z-dimension.");
                    exit(EXIT_FAILURE);
                }
            }
        }
    }

    int iter = 0;
    for(int z = 0; z < zdim; z++)
    {
        for(int y = 0; y < ydim; y++)
        {
            for(int x = 0; x < xdim; x++)
            {
                for(int t = 0; t < NC; t++)
                {
                    subdomain[z][y][x][t] = local_data[iter];
                    iter++;
                }
            }
        }
    }

    // halo exchange
    int top_face_size = xdim * zdim * NC;
    int bottom_face_size = top_face_size;
    int left_face_size = ydim * zdim * NC;
    int right_face_size = left_face_size;
    int front_face_size = xdim * ydim * NC;
    int back_face_size = front_face_size;

    float* top_face_data = NULL;
    float* bottom_face_data = NULL;
    float* left_face_data = NULL;
    float* right_face_data = NULL;
    float* front_face_data = NULL;
    float* back_face_data = NULL;

    float* top_face_data_to_send = malloc(sizeof(float) * top_face_size);

    for (int z = 0; z < zdim; z++) 
    {
        for (int x = 0; x < xdim; x++) 
        {
            for (int t = 0; t < NC; t++) 
            {
                top_face_data_to_send[z*xdim*NC + x*NC + t] = subdomain[z][0][x][t];  // first y-row
            }
        }
    }

    float* bottom_face_data_to_send = malloc(sizeof(float) * bottom_face_size);
    for (int z = 0; z < zdim; z++) 
    {
        for (int x = 0; x < xdim; x++) 
        {
            for (int t = 0; t < NC; t++) 
            {
                bottom_face_data_to_send[z*xdim*NC + x*NC + t] = subdomain[z][ydim - 1][x][t];
            }
        }
    }

    float* left_face_data_to_send = malloc(sizeof(float) * left_face_size);
    for (int z = 0; z < zdim; z++) 
    {
        for (int y = 0; y < ydim; y++) 
        {
            for (int t = 0; t < NC; t++) 
            {
                left_face_data_to_send[z*ydim*NC + y*NC + t] = subdomain[z][y][0][t]; 
            }
        }
    }

    float* right_face_data_to_send = malloc(sizeof(float) * right_face_size);
    for (int z = 0; z < zdim; z++) 
    {
        for (int y = 0; y < ydim; y++) 
        {
            for (int t = 0; t < NC; t++) 
            {
                right_face_data_to_send[z*ydim*NC + y*NC + t] = subdomain[z][y][xdim - 1][t]; 
            }
        }
    }

    float* front_face_data_to_send = malloc(sizeof(float) * front_face_size);
    for (int y = 0; y < ydim; y++) 
    {
        for (int x = 0; x < xdim; x++) 
        {
            for (int t = 0; t < NC; t++) 
            {
                front_face_data_to_send[y*xdim*NC + x*NC + t] = subdomain[0][y][x][t]; 
            }
        }
    }

    float*back_face_data_to_send = malloc(sizeof(float) * back_face_size);
    for (int y = 0; y < ydim; y++) 
    {
        for (int x = 0; x < xdim; x++) 
        {
            for (int t = 0; t < NC; t++) 
            {
                back_face_data_to_send[y*xdim*NC + x*NC + t] = subdomain[zdim - 1][y][x][t]; 
            }
        }
    }



    // everyone who needs top face data, will get so
    if(rank_Y % 2 == 0)
    {
        if(rank_Y != 0)
        {
            top_face_data = malloc(sizeof(float) * top_face_size);
            halo_exchange_face_recv(top_face_data, top_face_size, rank_Y - 1, rank_X, rank_Z, 1,PX, PY, MPI_COMM_WORLD);
        }
    }
    else
    {
        if(rank_Y != PY - 1)
        {
            int neigh_rank = get_rank_from_coords(rank_X, rank_Y + 1, rank_Z, PX, PY);
            MPI_Send(bottom_face_data_to_send, bottom_face_size, MPI_FLOAT, neigh_rank, 1, MPI_COMM_WORLD);
        }
    }

    if(rank_Y % 2 == 1)
    {
        if(rank_Y != 0)
        {
            top_face_data = malloc(sizeof(float) * top_face_size);
            halo_exchange_face_recv(top_face_data, top_face_size, rank_Y - 1, rank_X, rank_Z, 1,PX, PY, MPI_COMM_WORLD);
        }
    }
    else
    {
        if(rank_Y != PY - 1)
        {
            // send data to lower process
            int neigh_rank = get_rank_from_coords(rank_X, rank_Y + 1, rank_Z, PX, PY);
            MPI_Send(bottom_face_data_to_send, bottom_face_size, MPI_FLOAT, neigh_rank, 1, MPI_COMM_WORLD);
        }
    }




    // everyone who needs bottom face data, will get so
    if(rank_Y % 2 == 0)
    {
        if(rank_Y != PY - 1)
        {
            bottom_face_data = malloc(sizeof(float) * bottom_face_size);
            halo_exchange_face_recv(bottom_face_data, bottom_face_size, rank_Y + 1, rank_X, rank_Z, 2,PX, PY, MPI_COMM_WORLD);
        }
    }
    else
    {
        if (rank_Y != 0)
        {
            int neigh_rank = get_rank_from_coords(rank_X, rank_Y - 1, rank_Z, PX, PY);
            MPI_Send(top_face_data_to_send, top_face_size, MPI_FLOAT, neigh_rank, 2, MPI_COMM_WORLD);
        }
    }

    if(rank_Y % 2 == 1)
    {
        if(rank_Y != PY - 1)
        {
            bottom_face_data = malloc(sizeof(float) * bottom_face_size);
            halo_exchange_face_recv(bottom_face_data, bottom_face_size, rank_Y + 1, rank_X, rank_Z, 2,PX, PY, MPI_COMM_WORLD);
        }
    }
    else
    {
        if (rank_Y != 0)
        {
            int neigh_rank = get_rank_from_coords(rank_X, rank_Y - 1, rank_Z, PX, PY);
            MPI_Send(top_face_data_to_send, top_face_size, MPI_FLOAT, neigh_rank, 2, MPI_COMM_WORLD);
        }
    }




    // everyone who needs left face data, will get so
    if(rank_X % 2 == 0)
    {
        if(rank_X != 0)
        {
            left_face_data = malloc(sizeof(float) * left_face_size);
            halo_exchange_face_recv(left_face_data, left_face_size, rank_Y, rank_X - 1, rank_Z, 3,PX, PY, MPI_COMM_WORLD);
        }
    }
    else
    {
        if(rank_X != PX - 1)
        {
            int neigh_rank = get_rank_from_coords(rank_X + 1, rank_Y, rank_Z, PX, PY);
            MPI_Send(right_face_data_to_send, right_face_size, MPI_FLOAT, neigh_rank, 3, MPI_COMM_WORLD);
        }
    }

    if(rank_X % 2 == 1)
    {
        if(rank_X != 0)
        {
            left_face_data = malloc(sizeof(float) * left_face_size);
            halo_exchange_face_recv(left_face_data, left_face_size, rank_Y, rank_X - 1, rank_Z, 3,PX, PY, MPI_COMM_WORLD);
        }
    }
    else
    {
        if(rank_X != PX - 1)
        {
            int neigh_rank = get_rank_from_coords(rank_X + 1, rank_Y, rank_Z, PX, PY);
            MPI_Send(right_face_data_to_send, right_face_size, MPI_FLOAT, neigh_rank, 3, MPI_COMM_WORLD);
        }
    }




    // everyone who needs right face data, will get so
    if(rank_X % 2 == 0)
    {
        if(rank_X != PX - 1)
        {
            right_face_data = malloc(sizeof(float) * right_face_size);
            halo_exchange_face_recv(right_face_data, right_face_size, rank_Y, rank_X + 1, rank_Z, 4,PX, PY, MPI_COMM_WORLD);
        }
    }
    else
    {
        if(rank_X != 0)
        {
            int neigh_rank = get_rank_from_coords(rank_X - 1, rank_Y, rank_Z, PX, PY);
            MPI_Send(left_face_data_to_send, left_face_size, MPI_FLOAT, neigh_rank, 4, MPI_COMM_WORLD);
        }
    }

    if(rank_X % 2 == 1)
    {
        if(rank_X != PX - 1)
        {
            right_face_data = malloc(sizeof(float) * right_face_size);
            halo_exchange_face_recv(right_face_data, right_face_size, rank_Y, rank_X + 1, rank_Z, 4,PX, PY, MPI_COMM_WORLD);
        }
    }
    else
    {
        if(rank_X != 0)
        {
            int neigh_rank = get_rank_from_coords(rank_X - 1, rank_Y, rank_Z, PX, PY);
            MPI_Send(left_face_data_to_send, left_face_size, MPI_FLOAT, neigh_rank, 4, MPI_COMM_WORLD);
        }
    }



    // everyone who needs front face data, will get so
    if(rank_Z % 2 == 0)
    {
        if(rank_Z != 0)
        {
            front_face_data = malloc(sizeof(float) * front_face_size);
            halo_exchange_face_recv(front_face_data, front_face_size, rank_Y, rank_X, rank_Z - 1, 5,PX, PY, MPI_COMM_WORLD);
        }
    }
    else
    {
        if(rank_Z != PZ - 1)
        {
            int neigh_rank = get_rank_from_coords(rank_X, rank_Y, rank_Z + 1, PX, PY);
            MPI_Send(back_face_data_to_send, back_face_size, MPI_FLOAT, neigh_rank, 5, MPI_COMM_WORLD);
        }
    }

    if(rank_Z % 2 == 1)
    {
        if(rank_Z != 0)
        {
            front_face_data = malloc(sizeof(float) * front_face_size);
            halo_exchange_face_recv(front_face_data, front_face_size, rank_Y, rank_X, rank_Z - 1, 5,PX, PY, MPI_COMM_WORLD);
        }
    }
    else
    {
        if(rank_Z != PZ - 1)
        {
            int neigh_rank = get_rank_from_coords(rank_X, rank_Y, rank_Z + 1, PX, PY);
            MPI_Send(back_face_data_to_send, back_face_size, MPI_FLOAT, neigh_rank, 5, MPI_COMM_WORLD);
        }
    }





    // everyone who needs back face data, will get so
    if(rank_Z % 2 == 0)
    {
        if(rank_Z != PZ - 1)
        {
            back_face_data = malloc(sizeof(float) * back_face_size);
            halo_exchange_face_recv(back_face_data, back_face_size, rank_Y, rank_X, rank_Z + 1, 6,PX, PY, MPI_COMM_WORLD);
        }
    }
    else
    {
        if(rank_Z != 0)
        {
            int neigh_rank = get_rank_from_coords(rank_X, rank_Y, rank_Z - 1, PX, PY);
            MPI_Send(front_face_data_to_send, front_face_size, MPI_FLOAT, neigh_rank, 6, MPI_COMM_WORLD);
        }
    }

    if(rank_Z % 2 == 1)
    {
        if(rank_Z != PZ - 1)
        {
            back_face_data = malloc(sizeof(float) * back_face_size);
            halo_exchange_face_recv(back_face_data, back_face_size, rank_Y, rank_X, rank_Z + 1, 6,PX, PY, MPI_COMM_WORLD);
        }
    }
    else
    {
        if(rank_Z != 0)
        {
            int neigh_rank = get_rank_from_coords(rank_X, rank_Y, rank_Z - 1, PX, PY);
            MPI_Send(front_face_data_to_send, front_face_size, MPI_FLOAT, neigh_rank, 6, MPI_COMM_WORLD);
        }
    }

    // sleep(2*rank);

    // if(top_face_data != NULL)
    // {
    //     printf("Top face data for rank %d: ", rank);
    //     for(int i = 0; i < top_face_size; i++)
    //     {
    //         printf("%f ", top_face_data[i]);
    //     }
    //     printf("\n");
    // }  

    // if(bottom_face_data != NULL)
    // {
    //     printf("Bottom face data for rank %d: ", rank);
    //     for(int i = 0; i < bottom_face_size; i++)
    //     {
    //         printf("%f ", bottom_face_data[i]);
    //     }
    //     printf("\n");
    // }

    // if(left_face_data != NULL)
    // {
    //     printf("Left face data for rank %d: ", rank);
    //     for(int i = 0; i < left_face_size; i++)
    //     {
    //         printf("%f ", left_face_data[i]);
    //     }
    //     printf("\n");
    // }

    // if(right_face_data != NULL)
    // {
    //     printf("Right face data for rank %d: ", rank);
    //     for(int i = 0; i < right_face_size; i++)
    //     {
    //         printf("%f ", right_face_data[i]);
    //     }
    //     printf("\n");
    // }


    // if(front_face_data != NULL)
    // {
    //     printf("Front face data for rank %d: ", rank);
    //     for(int i = 0; i < front_face_size; i++)
    //     {
    //         printf("%f ", front_face_data[i]);
    //     }
    //     printf("\n");
    // }

    // if(back_face_data != NULL)
    // {
    //     printf("Back face data for rank %d: ", rank);
    //     for(int i = 0; i < back_face_size; i++)
    //     {
    //         printf("%f ", back_face_data[i]);
    //     }
    //     printf("\n");
    // }


    float ****subdomain_proper = (float ****)malloc((zdim + 2) * sizeof(float***));
    if(subdomain_proper == NULL)
    {
        perror("Malloc failed for subdomain time steps.");
        exit(EXIT_FAILURE);
    }

    for(int z = 0; z < zdim + 2; z++)
    {
        subdomain_proper[z] =  (float ***) malloc(sizeof(float**) * (ydim + 2));
        if(subdomain_proper[z] == NULL)
        {
            perror("Malloc failed for subdomain y-dimension.");
            exit(EXIT_FAILURE);
        }
        for(int y = 0; y < ydim + 2; y++)
        {
            subdomain_proper[z][y] = (float **) malloc(sizeof(float*) * (xdim + 2));
            if(subdomain_proper[z][y] == NULL)
            {
                perror("Malloc failed for subdomain z-dimension.");
                exit(EXIT_FAILURE);
            }
            for(int x = 0; x < xdim + 2; x++)
            {
                subdomain_proper[z][y][x] = (float *) malloc(sizeof(int) * (NC));
                if(subdomain_proper[z][y][x] == NULL)
                {
                    perror("Malloc failed for subdomain z-dimension.");
                    exit(EXIT_FAILURE);
                }
            }
        }
    }

    for(int z = 1; z <= zdim; z++)
    {
        for(int y = 1; y <= ydim; y++)
        {
            for(int x = 1; x <= xdim; x++)
            {
                for(int t = 0; t < NC; t++)
                {
                    subdomain_proper[z][y][x][t] = subdomain[z - 1][y - 1][x - 1][t];
                }
            }
        }
    }

    // for(int z = 0; z < zdim + 2; z++)
    // {
    //     for(int y = 0; y < ydim + 2; y++)
    //     {
    //         for(int x = 0; x < xdim + 2; x++)
    //         {
    //             for(int t = 0; t < NC; t++)
    //             {
    //                 if(x == 0 && left_face_data != NULL) subdomain_proper[z][y][x][t] = left_face_data[z*ydim*NC + y*NC + t];
    //                 if(x == xdim + 1 && right_face_data != NULL) subdomain_proper[z][y][x][t] = right_face_data[z*ydim*NC + y*NC + t];
    //                 if(y == 0 && top_face_data != NULL) subdomain_proper[z][y][x][t] = top_face_data[z*xdim*NC + x*NC + t];
    //                 if(y == ydim + 1 && bottom_face_data != NULL) subdomain_proper[z][y][x][t] = bottom_face_data[z*xdim*NC + x*NC + t];
    //                 if(z == 0 && front_face_data != NULL) subdomain_proper[z][y][x][t] = front_face_data[y*xdim*NC + x*NC + t];
    //                 if(z == zdim + 1 && back_face_data != NULL) subdomain_proper[z][y][x][t] = back_face_data[y*xdim*NC + x*NC + t];
    //             }
    //         }
    //     }
    // }

    for(int y = 1; y <= ydim; y++)
    {
        for(int x = 1; x <= xdim; x++)
        {
            for(int t = 0; t < NC; t++)
            {
                int z = 0;
                if(z == 0 && front_face_data != NULL) subdomain_proper[z][y][x][t] = front_face_data[(y-1)*xdim*NC + (x-1)*NC + t];
                z = zdim + 1;
                if(z == zdim + 1 && back_face_data != NULL) subdomain_proper[z][y][x][t] = back_face_data[(y-1)*xdim*NC + (x-1)*NC + t];
            }
        }
    }

    for(int z = 1; z <= zdim; z++)
    {
        for(int x = 1; x <= xdim; x++)
        {
            for(int t = 0; t < NC; t++)
            {
                int y = 0;
                if(y == 0 && top_face_data != NULL) subdomain_proper[z][y][x][t] = top_face_data[(z-1)*xdim*NC + (x-1)*NC + t];
                y = ydim + 1;
                if(y == ydim + 1 && bottom_face_data != NULL) subdomain_proper[z][y][x][t] = bottom_face_data[(z-1)*xdim*NC + (x-1)*NC + t];
            }
        }
    }

    for(int z = 1; z <= zdim; z++)
    {
        for(int y = 1; y <= ydim; y++)
        {
            for(int t = 0; t < NC; t++)
            {
                int x = 0;
                if(x == 0 && left_face_data != NULL) subdomain_proper[z][y][x][t] = left_face_data[(z-1)*ydim*NC + (y-1)*NC + t];
                x = xdim + 1;
                if(x == xdim + 1 && right_face_data != NULL) subdomain_proper[z][y][x][t] = right_face_data[(z-1)*ydim*NC + (y-1)*NC + t];
            }
        }
    }

    rank_Z = rank / (PX*PY);
    twod_rank = rank % (PX*PY);
    rank_X = twod_rank % PX;
    rank_Y = twod_rank / PX;

    //computation
    for(int t = 0; t < NC; t++)
    {
        for(int z = 1; z <= zdim; z++)
        {
            for(int y = 1; y <= ydim; y++)
            {
                for(int x = 1; x <= xdim; x++)
                {
                    int is_min = 1, is_max = 1;
                    if(!(rank_X == 0 && x== 1))
                    {
                        if(subdomain_proper[z][y][x][t] > subdomain_proper[z][y][x - 1][t]) is_min = 0;
                        if(subdomain_proper[z][y][x][t] < subdomain_proper[z][y][x - 1][t]) is_max = 0;
                    }
                    if(!(rank_X == PX - 1 && x == xdim))
                    {
                        if(subdomain_proper[z][y][x][t] > subdomain_proper[z][y][x + 1][t]) is_min = 0;
                        if(subdomain_proper[z][y][x][t] < subdomain_proper[z][y][x + 1][t]) is_max = 0;
                    }
                    if(!(rank_Y == 0 && y == 1))
                    {
                        if(subdomain_proper[z][y][x][t] > subdomain_proper[z][y - 1][x][t]) is_min = 0;
                        if(subdomain_proper[z][y][x][t] < subdomain_proper[z][y - 1][x][t]) is_max = 0;
                    }
                    if(!(rank_Y == PY - 1 && y == ydim))
                    {
                        if(subdomain_proper[z][y][x][t] > subdomain_proper[z][y + 1][x][t]) is_min = 0;
                        if(subdomain_proper[z][y][x][t] < subdomain_proper[z][y + 1][x][t]) is_max = 0;
                    }
                    if(!(rank_Z == 0 && z == 1))
                    {
                        if(subdomain_proper[z][y][x][t] > subdomain_proper[z - 1][y][x][t]) is_min = 0;
                        if(subdomain_proper[z][y][x][t] < subdomain_proper[z - 1][y][x][t]) is_max = 0;
                    }
                    if(!(rank_Z == PZ - 1 && z == zdim))
                    {
                        if(subdomain_proper[z][y][x][t] > subdomain_proper[z + 1][y][x][t]) is_min = 0;
                        if(subdomain_proper[z][y][x][t] < subdomain_proper[z + 1][y][x][t]) is_max = 0;
                    }
                    if(is_min)
                    {
                        // if(t == 1)
                        // {
                        //     int global_x = x + rank_X * sub_x;
                        //     int global_y = y + rank_Y * sub_y;
                        //     int global_z = z + rank_Z * sub_z;
                        //     // printf("%d %d %d %d %f\n", global_x, global_y, global_z, t, subdomain_proper[z][y][x][t]);
                        //     // printf("%d %d %d %d %f %f %f %f %f %f %f\n", global_x, global_y, global_z, t, subdomain_proper[z][y][x][t], subdomain_proper[z][y][x - 1][t], subdomain_proper[z][y][x + 1][t], subdomain_proper[z][y - 1][x][t], subdomain_proper[z][y + 1][x][t], subdomain_proper[z - 1][y][x][t], subdomain_proper[z + 1][y][x][t]);
                        // } 
                        local_min_count[t]++;
                    }
                    if(is_max)
                    {
                        local_max_count[t]++;
                    }
                    if(subdomain_proper[z][y][x][t] < local_global_min[t])
                    {
                        local_global_min[t] = subdomain_proper[z][y][x][t];
                    }
                    if(subdomain_proper[z][y][x][t] > local_global_max[t])
                    {
                        local_global_max[t] = subdomain_proper[z][y][x][t];
                    }
                }
            }
        }
    }
    t3 = MPI_Wtime();
    double main_time_local = t3 - t2;

    int *global_min_count = NULL, *global_max_count = NULL;
    float *global_global_min = NULL, *global_global_max = NULL;
    if (rank == 0)
    {
        global_min_count = (int *)malloc(sizeof(int) * NC);
        global_max_count = (int *)malloc(sizeof(int) * NC);
        global_global_min = (float *)malloc(sizeof(float) * NC);
        global_global_max = (float *)malloc(sizeof(float) * NC);
    }
    for (int t = 0; t < NC; t++)
    {
        MPI_Reduce(&local_min_count[t], &global_min_count[t], 1, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);
        MPI_Reduce(&local_max_count[t], &global_max_count[t], 1, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);
        MPI_Reduce(&local_global_min[t], &global_global_min[t], 1, MPI_FLOAT, MPI_MIN, 0, MPI_COMM_WORLD);
        MPI_Reduce(&local_global_max[t], &global_global_max[t], 1, MPI_FLOAT, MPI_MAX, 0, MPI_COMM_WORLD);
    }

    t4 = MPI_Wtime();
    double total_time_local = t4 - t1;

    double io_time, main_time, total_time;

    MPI_Reduce(&io_time_local, &io_time, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&main_time_local, &main_time, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&total_time_local, &total_time, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    if (rank == 0)
    {
        FILE *out = fopen(output_filename, "w");
        if (!out)
        {
            printf("Error opening output file: %s\n", output_filename);
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        // line 1: (local minima count, local maxima count) per time step.
        for (int t = 0; t < NC; t++)
        {
            fprintf(out, "(%d, %d)%s", global_min_count[t], global_max_count[t],
                    (t == NC - 1 ? "" : " "));
        }
        fprintf(out, "\n");
        // line 2: (global minimum, global maximum) per time step.
        for (int t = 0; t < NC; t++)
        {
            fprintf(out, "(%f, %f)%s", global_global_min[t], global_global_max[t],
                    (t == NC - 1 ? "" : " "));
        }
        fprintf(out, "\n");
        // line 3: Read Time, Main Code Time, Total Time.
        fprintf(out, "%lf %lf %lf\n", io_time, main_time, total_time);
        fclose(out);
    }

    // Cleanup.
    free(local_data);
    free(local_min_count);
    free(local_max_count);
    free(local_global_min);
    free(local_global_max);
    if (rank == 0)
    {
        free(global_min_count);
        free(global_max_count);
        free(global_global_min);
        free(global_global_max);
    }

    MPI_Finalize();
    return 0;
}
