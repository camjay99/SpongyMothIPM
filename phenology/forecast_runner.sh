#!/bin/bash
#SBATCH --qos=standard
#SBATCH --partition=gpu
#SBATCH --gres=gpu:4
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --cpus-per-task=1
#SBATCH --gpus-per-task=1
#SBATCH --time=01:30:00
#SBATCH --output=forecast_output_%j
#SBATCH --array=1-176

cd $HOME/SpongyMothIPM/phenology

source "/usr/projects/hpcsoft/common/x86_64/anaconda/2023.03-python-3.10/etc/profile.d/conda.sh"
conda activate model_fitting

CMIP6_DIR=/lustre/scratch5/cscholl/cmip6/ACCESS-CM2/
START_YEAR=2086
NUM_FUTURE_YEARS=15

SSP245="${CMIP6_DIR}ssp245/"
srun --exclusive -n 1 --output=forecast_output_%j_0 python -u forecast_models_v1.py --device=cuda -H 200 -W 200 -n $((4*(SLURM_ARRAY_TASK_ID-1))) -c $SSP245 -s $START_YEAR -f $NUM_FUTURE_YEARS &
srun --exclusive -n 1 --output=forecast_output_%j_1 python -u forecast_models_v1.py --device=cuda -H 200 -W 200 -n $((4*(SLURM_ARRAY_TASK_ID-1)+1)) -c $SSP245 -s $START_YEAR -f $NUM_FUTURE_YEARS &
srun --exclusive -n 1 --output=forecast_output_%j_2 python -u forecast_models_v1.py --device=cuda -H 200 -W 200 -n $((4*(SLURM_ARRAY_TASK_ID-1)+2)) -c $SSP245 -s $START_YEAR -f $NUM_FUTURE_YEARS &
srun --exclusive -n 1 --output=forecast_output_%j_3 python -u forecast_models_v1.py --device=cuda -H 200 -W 200 -n $((4*(SLURM_ARRAY_TASK_ID-1)+3)) -c $SSP245 -s $START_YEAR -f $NUM_FUTURE_YEARS &
wait

SSP585="${CMIP6_DIR}ssp585/"
srun --exclusive -n 1 --output=forecast_output_%j_0 python -u forecast_models_v1.py --device=cuda -H 200 -W 200 -n $((4*(SLURM_ARRAY_TASK_ID-1))) -c $SSP585 -s $START_YEAR -f $NUM_FUTURE_YEARS &
srun --exclusive -n 1 --output=forecast_output_%j_1 python -u forecast_models_v1.py --device=cuda -H 200 -W 200 -n $((4*(SLURM_ARRAY_TASK_ID-1)+1)) -c $SSP585 -s $START_YEAR -f $NUM_FUTURE_YEARS &
srun --exclusive -n 1 --output=forecast_output_%j_2 python -u forecast_models_v1.py --device=cuda -H 200 -W 200 -n $((4*(SLURM_ARRAY_TASK_ID-1)+2)) -c $SSP585 -s $START_YEAR -f $NUM_FUTURE_YEARS &
srun --exclusive -n 1 --output=forecast_output_%j_3 python -u forecast_models_v1.py --device=cuda -H 200 -W 200 -n $((4*(SLURM_ARRAY_TASK_ID-1)+3)) -c $SSP585 -s $START_YEAR -f $NUM_FUTURE_YEARS &
wait
