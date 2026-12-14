import torch
import numpy as np
import os
from .utils import printt, StandardScaler, vrange, MinMaxScaler
from torch.utils.data import Dataset, DataLoader
import csv
# ! X shape: (B, T, N, C)


def load_graph(pkl_filename,num_locs):
    if ('BAY' in pkl_filename) or ('LA' in pkl_filename):
        n_vertex = num_locs
        id_list = []
        with open(pkl_filename, 'r') as fp:
            file = csv.reader(fp)
            for line in file:
                start = int(line[0])
                end = int(line[1])
                if start not in id_list:
                    id_list.append(start)
                if end not in id_list:
                    id_list.append(end)
        id_list.sort()
        convert_id = dict()
        for id, value in enumerate(id_list):
            convert_id[value] = id
        with open(pkl_filename, 'r') as fp:
            dist_matrix = np.zeros((n_vertex, n_vertex))
            file = csv.reader(fp)
            for line in file:
                start = convert_id[int(line[0])]
                end = convert_id[int(line[1])]

                dist_matrix[start][end] = float(line[2])
                dist_matrix[end][start] = float(line[2])
        dist_std = np.std(dist_matrix) or 1.0

        with open(pkl_filename, 'r') as fp:
            adj = np.zeros((n_vertex, n_vertex))
            file = csv.reader(fp)
            for line in file:
                start = convert_id[int(line[0])]
                end = convert_id[int(line[1])]
                adj[start][end] = np.exp(-(float(line[2]) ** 2) / (dist_std ** 2))
                adj[end][start] = np.exp(-(float(line[2]) ** 2) / (dist_std ** 2))
        for i in range(n_vertex):
            adj[i][i] = 1
        return torch.Tensor(adj)
    else:
        n_vertex = num_locs
        with open(pkl_filename, 'r') as fp:
            dist_matrix = np.zeros((n_vertex, n_vertex))
            file = csv.reader(fp)
            for line in file:
                break
            for line in file:
                start = int(line[0])
                end = int(line[1])
                dist_matrix[start][end] = float(line[2])
                dist_matrix[end][start] = float(line[2])
        dist_std = np.std(dist_matrix) or 1.0

        with open(pkl_filename, 'r') as fp:
            adj = np.zeros((n_vertex, n_vertex))
            file = csv.reader(fp)
            for line in file:
                break
            for line in file:
                start = int(line[0])
                end = int(line[1])
                adj[start][end] = np.exp(-(float(line[2]) ** 2) / (dist_std ** 2))
                adj[end][start] = np.exp(-(float(line[2]) ** 2) / (dist_std ** 2))
        for i in range(n_vertex):
            adj[i][i] = 1
        return torch.Tensor(adj)


def Add_Window_Horizon(data, window=3, horizon=1, single=False):
    '''
    :param data: shape [B, ...]
    :param window:
    :param horizon:
    :return: X is [B, W, ...], Y is [B, H, ...]
    '''
    length = len(data)
    end_index = length - horizon - window + 1
    X = []      #windows
    Y = []      #horizon
    index = 0
    if single:
        while index < end_index:
            X.append(data[index:index+window])
            Y.append(data[index+window+horizon-1:index+window+horizon])
            index = index + 1
    else:
        while index < end_index:
            X.append(data[index:index+window])
            Y.append(data[index+window:index+window+horizon,...,:1])
            index = index + 1
    X = np.array(X)
    Y = np.array(Y)
    return X, Y




def split_data_by_ratio(data, val_ratio, test_ratio):
    data_len = data.shape[0]
    test_data = data[-int(data_len*test_ratio):]
    val_data = data[-int(data_len*(test_ratio+val_ratio)):-int(data_len*test_ratio)]
    train_data = data[:-int(data_len*(test_ratio+val_ratio))]
    return train_data, val_data, test_data


def get_dataloaders_from_index_data(args,
    data_dir, tod=False, dow=False, batch_size=64,
):
    if getattr(args, "dataset", os.path.basename(data_dir).upper()) == "AQI":
        data = np.load(os.path.join(data_dir, "AQI.npy")).astype(np.float32)
        data=np.expand_dims(data,-1)
        feature_list = [data]
        # add_time_in_day:
        time_ind = np.arange(data.shape[0]) % 24
        time_in_day = np.tile(time_ind, [1, data.shape[1], 1]).transpose((2, 1, 0))
        feature_list.append(time_in_day/24)
        # add_day_in_week:
        dow = (np.arange(data.shape[0]) // 24) % 7
        dow_tiled = np.tile(dow, [1, data.shape[1], 1]).transpose((2, 1, 0))
        feature_list.append(dow_tiled)
        data = np.concatenate(feature_list, axis=-1)
    else:
        data = np.load(os.path.join(data_dir, "data.npz"))["data"].astype(np.float32)
        features = [0]
        if tod:
            features.append(1)
        if dow:
            features.append(2)


        data = data[..., features]

    data_train, data_val, data_test = split_data_by_ratio(data, args.val_size, 1-args.train_size-args.val_size)
    for split, label in ((data_train, "train"), (data_val, "validation"), (data_test, "test")):
        if len(split) < args.in_steps + args.out_steps:
            raise ValueError(f"The {label} split is too short for the configured forecast window.")
    # Add time windows separately so none straddle a split boundary.
    x_train, y_train = Add_Window_Horizon(data_train, args.in_steps, args.out_steps, False)

    x_val, y_val = Add_Window_Horizon(data_val, args.in_steps, args.out_steps, False)
    x_test, y_test = Add_Window_Horizon(data_test, args.in_steps, args.out_steps, False)


    scaler = StandardScaler(mean=data_train[..., 0].mean(), std=data_train[..., 0].std() or 1.0)
    x_train[..., 0] = scaler.transform(x_train[..., 0])
    x_val[..., 0] = scaler.transform(x_val[..., 0])
    x_test[..., 0] = scaler.transform(x_test[..., 0])

    printt(f"Trainset:\tx-{x_train.shape}\ty-{y_train.shape}")
    printt(f"Valset:  \tx-{x_val.shape}  \ty-{y_val.shape}")
    printt(f"Testset:\tx-{x_test.shape}\ty-{y_test.shape}")

    trainset = torch.utils.data.TensorDataset(
        torch.FloatTensor(x_train), torch.FloatTensor(y_train)
    )

    valset = torch.utils.data.TensorDataset(
        torch.FloatTensor(x_val), torch.FloatTensor(y_val)
    )

    testset = torch.utils.data.TensorDataset(
        torch.FloatTensor(x_test), torch.FloatTensor(y_test)
    )


    trainset_loader = torch.utils.data.DataLoader(
        trainset, batch_size=batch_size, shuffle=True
    )
    valset_loader = torch.utils.data.DataLoader(
        valset, batch_size=batch_size, shuffle=False,drop_last=False
    )
    testset_loader = torch.utils.data.DataLoader(
        testset, batch_size=batch_size, shuffle=False
    )

    return trainset,trainset_loader, valset_loader, testset,testset_loader, scaler
