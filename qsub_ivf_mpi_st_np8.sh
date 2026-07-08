#!/bin/sh
#PBS -N ivf_mpi_st_np8
#PBS -e ivf_mpi_st_np8.e
#PBS -o ivf_mpi_st_np8.o
#PBS -l nodes=1:ppn=8

PROJECT=ann
EXEC=ivf_mpi_st

NODES=$(cat $PBS_NODEFILE | sort | uniq)

for node in $NODES; do
    scp master_ubss1:/home/${USER}/${PROJECT}/${EXEC} ${node}:/home/${USER}/${EXEC} 1>&2
    scp -r master_ubss1:/home/${USER}/${PROJECT}/files ${node}:/home/${USER}/ 1>&2
done

/usr/local/bin/mpiexec -np 8 -machinefile $PBS_NODEFILE /home/${USER}/${EXEC}

scp -r /home/${USER}/files/ master_ubss1:/home/${USER}/${PROJECT}/ 2>&1