#!/bin/bash
#SBATCH --job-name=STESF_bay
#SBATCH --output=STESF_bay_%j.out
#SBATCH --partition=gpu
#SBATCH --ntasks=1
#SBATCH --mem-per-cpu=50gb
#SBATCH --gres=gpu:a100:1
#SBATCH --time=167:00:00
echo "Date      = $(date)"
echo "host      = $(hostname -s)"
echo "Directory = $(pwd)"



export PATH=/blue/sgchen/ziboliu/.conda/envs/node/bin:$PATH

cd model



python train.py --rand_num=1 --seed=0 --dataset='PEMSBAY' --pretrain