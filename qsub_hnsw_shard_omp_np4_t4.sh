#!/bin/sh
#PBS -N hnsw_omp_np4_t4
#PBS -e hnsw_omp_np4_t4.e
#PBS -o hnsw_omp_np4_t4.o
#PBS -l nodes=2:ppn=8

PROJECT=ann
EXEC=hnsw_mpi_shard_omp

export OMP_NUM_THREADS=4

NODES=$(cat $PBS_NODEFILE | sort | uniq)

for node in $NODES; do
    scp master_ubss1:/home/${USER}/${PROJECT}/${EXEC} ${node}:/home/${USER}/${EXEC} 1>&2
    scp -r master_ubss1:/home/${USER}/${PROJECT}/files ${node}:/home/${USER}/ 1>&2
done

/usr/local/bin/mpiexec -np 4 -machinefile $PBS_NODEFILE /home/${USER}/${EXEC}

scp -r /home/${USER}/files/ master_ubss1:/home/${USER}/${PROJECT}/ 2>&1