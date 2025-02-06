#!/bin/bash
#SBATCH --job-name=STESF_la_r1
#SBATCH --output=STESF_la_r1_%j.out
#SBATCH --partition=hpg-ai
#SBATCH --ntasks=1
#SBATCH --mem-per-cpu=50gb
#SBATCH --gres=gpu:a100:1
#SBATCH --time=167:00:00
echo "Date      = $(date)"
echo "host      = $(hostname -s)"
echo "Directory = $(pwd)"



export PATH=/blue/sgchen/ziboliu/.conda/envs/node/bin:$PATH

cd model



python train.py --rand_num=1 --seed=0 --dataset='METRLA' --pretrain