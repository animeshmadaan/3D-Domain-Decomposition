#!/bin/bash
#SBATCH -N 2
#SBATCH --ntasks-per-node=32
#SBATCH --error=job.%J.err
#SBATCH --output=job.%J.out
#SBATCH --time=00:20:00		## wall-clock time limit
#SBATCH --partition=standard 	## can be "standard" or "cpu"

echo date
mpirun -np 64 ./src.x data_64_64_64_3.txt 4 4 4 64 64 64 3 outputs/output_p64_64_64_64_3.txt
echo date
