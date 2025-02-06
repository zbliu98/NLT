import torch
import numpy as np
from lib.metrics import *
from lib.utils import printt
import copy
from collections import defaultdict
import time


class base_Trainer(object):
    def __init__(self, args,criterion,optimizer,model, trainset,trainset_loader,valset_loader,
                 testset,testset_loader,SCALER,log,clip_grad,max_epochs,early_stop,verbose,save):
        super(base_Trainer, self).__init__()
        self.args=args
        self.criterion = criterion
        self.optimizer = optimizer
        self.model = model
        self.trainset_loader=trainset_loader
        self.trainset = trainset
        self.valset_loader=valset_loader
        self.testset_loader=testset_loader
        self.testset= testset
        self.SCALER=SCALER
        self.log = log
        self.clip_grad=clip_grad
        self.max_epochs=max_epochs
        self.early_stop=early_stop
        self.verbose=verbose
        self.save=save

    @torch.no_grad()
    def eval_model(self,loader):
        self.model.eval()
        batch_loss_list = []
        for x_batch, y_batch in loader:
            x_batch = x_batch.to(self.args.DEVICE)
            y_batch = y_batch.to(self.args.DEVICE)
            out_batch = self.model(x_batch)
            out_batch = self.SCALER.inverse_transform(out_batch)
            loss = self.criterion(out_batch, y_batch[..., :1])
            batch_loss_list.append(loss.item())
        return np.mean(batch_loss_list)



    def train_one_epoch(
        self):
        self.model.train()

        total_loss=0
        id=0
        for id, batch in enumerate(self.trainset_loader):
            X, target = batch
            self.optimizer.zero_grad()
            X = X.to(self.args.DEVICE)
            target = target.to(self.args.DEVICE)
            label = target[..., :1]  # (..., 1)
            output = self.model(X)
            output = self.SCALER.inverse_transform(output)
            loss = self.criterion(output, label)
            loss.backward()
            self.optimizer.step()
            total_loss += loss.item()
        train_epoch_loss = total_loss / (id + 1)
        return train_epoch_loss



    def train(self):
        self.model = self.model.to(self.args.DEVICE)
        wait = 0
        min_val_loss = np.inf
        train_loss_list = []
        val_loss_list = []
        for epoch in range(1,self.max_epochs+1):
            train_loss = self.train_one_epoch()
            train_loss_list.append(train_loss)
            val_loss = self.eval_model(self.valset_loader)
            val_loss_list.append(val_loss)
            if (epoch) % self.verbose == 0:
                printt(
                    "Epoch",
                    epoch,
                    " \tTrain Loss = %.5f" % train_loss,
                    "Val Loss = %.5f" % val_loss)

            if val_loss < min_val_loss:
                wait = 0
                min_val_loss = val_loss
                best_epoch = epoch
                best_state_dict = copy.deepcopy(self.model.state_dict())
            else:
                wait += 1
                if wait >= self.early_stop:
                    break

        self.model.load_state_dict(best_state_dict)
        torch.save(best_state_dict, self.save)
        self.test_offline()

        return self.model

    def test_offline(self):
        self.model.eval()
        y_pred = []
        y_true = []
        with torch.no_grad():
            for x_batch, y_batch in self.testset_loader:
                x_batch = x_batch.to(self.args.DEVICE)
                y_batch = y_batch[..., :1].to(self.args.DEVICE)
                out_batch = self.model(x_batch)
                out_batch = self.SCALER.inverse_transform(out_batch)
                y_true.append(y_batch)
                y_pred.append(out_batch)
            y_true = torch.cat(y_true, dim=0)
            y_pred = torch.cat(y_pred, dim=0)
        for t in range(y_true.shape[1]):
            mae, rmse, mape, _ = All_Metrics(y_pred[:, t, ...], y_true[:, t, ...],
                                                self.args.mask_num_1, self.args.mask_num_2)
            printt("Horizon {:02d}, MAE: {:.2f}, RMSE: {:.2f}, MAPE: {:.4f}%".format(
                t + 1, mae, rmse, mape * 100))
        mae, rmse, mape, _ = All_Metrics(y_pred, y_true, self.args.mask_num_1, self.args.mask_num_2)
        printt("Average Horizon, MAE: {:.2f}, RMSE: {:.2f}, MAPE: {:.4f}%".format(
            mae, rmse, mape * 100))
