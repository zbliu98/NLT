#!/bin/bash
#SBATCH --job-name=STESF_rb020_rp010
#SBATCH --output=STESF_rb020_rp010_%j.out
#SBATCH --partition=gpu
#SBATCH --ntasks=1
#SBATCH --mem-per-cpu=50gb
#SBATCH --gres=gpu:a100:1
#SBATCH --time=167:00:00
echo "Date      = $(date)"
echo "host      = $(hostname -s)"
echo "Directory = $(pwd)"



export PATH=/blue/sgchen/ziboliu/.conda/envs/node/bin:$PATH


export CUDA_LAUNCH_BLOCKING=1

cd model



python train.py --rb=0.20 --rp=0.10 --rand_num=1 --seed=0 --dataset='pems08' --pretrain