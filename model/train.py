import argparse
import numpy as np
import pandas as pd
import os
import torch
import torch.nn as nn
import datetime
import time
import yaml
import sys
from easydict import EasyDict
import torch.nn.functional as F
sys.path.append("..")
from lib.utils import (
    MaskedMAELoss,
    printt,
    seed_everything,
    set_cpu_num,
    CustomJSONEncoder,
)
from lib.data_prepare import get_dataloaders_from_index_data, load_graph
from model.stsf import STSF
from model.stsf_base import STSF_base
from model.NLT_trainer import NLT_Trainer
from model.base_trainer import base_Trainer
from collections import defaultdict


if __name__ == "__main__":
    # -------------------------- set running environment ------------------------- #
    parser = argparse.ArgumentParser()
    parser.add_argument("-d", "--dataset", type=str, default="pems08")
    parser.add_argument("-g", "--gpu_num", type=int, default=1)
    parser.add_argument("--rand_num", type=int, default=1, help="number of elements for random regulation")
    parser.add_argument("--rb", type=float, default=0.08, help="pruning rate for nodes")
    parser.add_argument("--rp", type=float, default=0.04, help="pruning rate for dimensions of parameters")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--pretrain", action="store_true", help="Enable pretraining")
    args = parser.parse_args()
    seed_everything(args.seed)
    import subprocess


    def get_free_gpu():
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True
        )
        free_memories = [int(x) for x in result.stdout.strip().split("\n")]
        return free_memories.index(max(free_memories))

    GPU_ID = get_free_gpu()
    os.environ["CUDA_VISIBLE_DEVICES"] = f"{GPU_ID}"
    DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    dataset = args.dataset
    dataset = dataset.upper()


    data_path = f"../data/{dataset}"
    model_name = STSF.__name__

    with open(f"{model_name}.yaml", "r") as f:
        cfg = yaml.safe_load(f)
    cfg = cfg[dataset]

    args=vars(args)
    for key,value in args.items():
        cfg[key]=value
    args = EasyDict(cfg)
    args.update(args.model_args)

    if args.mask_num_1=='None':
        args.mask_num_1=None

    args.DEVICE=DEVICE
    if dataset=='AQI':
        args.adj = None
    else:
        pkl_filename = os.path.join(data_path,dataset+'.csv' )
        adj=load_graph(pkl_filename,args.num_nodes)
        adj = torch.Tensor(adj).to(args.DEVICE)
        args.adj=adj
    # ------------------------------- make log file ------------------------------ #

    now = datetime.datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
    printt(now)
    log_path = f"../logs/"
    log = None



    (
        trainset,
        trainset_loader,
        valset_loader,testset,
        testset_loader,
        SCALER,
    ) = get_dataloaders_from_index_data(
        args,
        data_path,
        tod=args.time_of_day,
        dow=args.day_of_week,
        batch_size=args.batch_size
    )


    save_path = f"../saved_models/"
    if not os.path.exists(save_path):
        os.makedirs(save_path)



    if dataset in ("METRLA", "AQI"):
        criterion = MaskedMAELoss()
    elif dataset in ("PEMS04", "PEMS08","PEMSBAY"):
        criterion = nn.HuberLoss()

    if args.pretrain:
        save = os.path.join(save_path, f"base-{dataset}-{now}.pt")
        net = STSF_base(args, **args.model_args).to(args.DEVICE)
        optimizer = torch.optim.Adam(
            net.parameters(),
            lr=args.lr,
            weight_decay=args.weight_decay,
            eps=1e-8,
        )

        trainer = base_Trainer(args, criterion, optimizer, net, trainset, trainset_loader, valset_loader, testset,
                          testset_loader, SCALER, log=log,
                          clip_grad=None,
                          max_epochs=args.max_epochs,
                          early_stop=args.early_stop,
                          verbose=1,
                          save=save)

        net = trainer.train()
        pretrain_dir = save
        printt('#################  pretrain  finished  #################')


    save = os.path.join(save_path, f"{model_name}-{dataset}-{now}.pt")
    net = STSF(args, **args.model_args).to(args.DEVICE)
    if args.pretrain:
        state_dict = torch.load(pretrain_dir)
        net.load_state_dict(state_dict,strict=False)
    optimizer = torch.optim.Adam(
        net.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
        eps=1e-8,
    )

    trainer=NLT_Trainer(args,criterion,optimizer,net, trainset,trainset_loader,valset_loader,testset,testset_loader,SCALER, log=log,
        clip_grad=None,
        max_epochs=args.max_epochs,
        early_stop=args.early_stop,
        verbose=1,
        save=save)


    net=trainer.train()




