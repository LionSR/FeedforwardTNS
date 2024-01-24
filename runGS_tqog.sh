#!/bin/bash

#SBATCH --partition=s.gpu
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH -t 0-48:00
#SBATCH -o /dev/null
#SBATCH -e /dev/null
#SBATCH --mem=40000
#SBATCH --open-mode=append

module purge
module load intel/2023.1.0.x anaconda/3/2023.03 impi/2021.9 mpi4py/3.1.4

export OMPI_MCA_mca_base_component_show_load_errors=0
export TASK_ID=$SLURM_ARRAY_TASK_ID
export JOB_ID=$SLURM_ARRAY_JOB_ID
export JID=$SLURM_JOB_ID

source ../../get_args.sh
set_problem_args
set_mode_pure_args
set_optimizer_args
set_sampler_pure_args
set_variation_state_pure_args
set_model_pure_args
set_output_filename

srun --export=ALL --output="${SLURM_JOB_OUTPUT}" --error="${SLURM_JOB_ERROR}" python ../../main_pure.py ${PROBLEM_ARGS} ${MODE_ARGS} ${OPTIMIZER_ARGS} ${SAMPLER_ARGS} ${VQS_ARGS} ${MODEL_ARGS}

wait