#!/bin/bash
#SBATCH --job-name=STESF_aqi_rb015_rp003
#SBATCH --output=STESF_aqi_rb015_rp003_%j.out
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



python train.py --rb=0.15 --rp=0.03 --rand_num=1 --seed=0 --dataset='aqi' --pretrain