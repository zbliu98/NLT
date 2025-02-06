import torch
import numpy as np
from lib.metrics import *
from lib.utils import printt
from lib.utils import seed_everything
import copy
from collections import defaultdict
from model.stsf import SparseAttentionLayer


class PrioritizedReplayBuffer:


    def __init__(self, buffer_size=288 * 7, alpha=0.4):
        """
        Initialize the buffer.
        :param buffer_size: Maximum size of the buffer.
        :param alpha: Determines the level of prioritization (0 - uniform sampling, 1 - full prioritization).
        """
        self.buffer_size = buffer_size
        self.alpha = alpha
        self.num_seen_examples = 0

        # Buffers to store data
        self.x_list = []
        self.y_list = []
        self.indices_list = []
        self.param_indices_list = []
        self.priorities = []
        self.position = 0



    def add_data(self, x, y, indices, param_indices,priority=1.0):
        for i in range(len(x)):
            if len(self.x_list) < self.buffer_size:
                self.x_list.append(x[i])
                self.y_list.append(y[i])
                self.indices_list.append(indices[i])
                self.param_indices_list.append(param_indices[i])
                self.priorities.append(priority)
            else:
                idx = np.random.randint(0, self.buffer_size)
                self.x_list[idx] = x[i]
                self.y_list[idx] = y[i]
                self.indices_list[idx] = indices[i]
                self.param_indices_list[idx] = param_indices[i]
                self.priorities[idx] = priority

    def get_data(self, num):
        """
        Sample a batch of data based on their priorities.

        :param num: Number of samples to retrieve.
        :return: Tensors (x, y, indices).
        """
        if len(self.x_list) == 0:
            raise ValueError("Buffer is empty")

        # Calculate sampling probabilities
        priorities = np.array(self.priorities)
        probabilities = (1.0 / priorities) ** self.alpha
        probabilities /= probabilities.sum()

        sampled_indices = np.random.choice(len(self.x_list), size=num, replace=False, p=probabilities)
        # print(self.priorities[sampled_indices[0]],self.priorities[sampled_indices[1]],self.priorities[sampled_indices[2]])
        x = torch.stack([self.x_list[i] for i in sampled_indices])
        y = torch.stack([self.y_list[i] for i in sampled_indices])
        indices = torch.stack([self.indices_list[i] for i in sampled_indices])
        param_indices = torch.stack([self.param_indices_list[i] for i in sampled_indices])
        # Remove the sampled items from the buffer
        self.x_list = [self.x_list[i] for i in range(len(self.x_list)) if i not in sampled_indices]
        self.y_list = [self.y_list[i] for i in range(len(self.y_list)) if i not in sampled_indices]
        self.indices_list = [self.indices_list[i] for i in range(len(self.indices_list)) if i not in sampled_indices]
        self.param_indices_list = [self.param_indices_list[i] for i in range(len(self.param_indices_list)) if i not in sampled_indices]
        self.priorities = [self.priorities[i] for i in range(len(self.priorities)) if i not in sampled_indices]


        return x, y, indices,param_indices

    def update_priorities(self, indices, priorities):
        """
        Update priorities of specific samples.

        :param indices: Indices of the samples to update.
        :param priorities: New priorities for the samples.
        """
        for idx, priority in zip(indices, priorities):
            self.priorities[idx] = priority

    def is_empty(self):
        """
        Returns true if the buffer is empty, false otherwise.
        """
        return len(self.x_list) == 0

    def __len__(self):
        """
        Return the current size of the buffer.
        """
        return len(self.x_list)


class NLT_Trainer(object):
    def __init__(self, args,criterion,optimizer,model, trainset,trainset_loader,valset_loader,
                 testset,testset_loader,SCALER,log,clip_grad,max_epochs,early_stop,verbose,save):
        super(NLT_Trainer, self).__init__()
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
        self.ind_seed=0
        self.model_dim=self.args.input_embedding_dim+self.args.tod_embedding_dim+self.args.dow_embedding_dim\
                  +self.args.spatial_embedding_dim+self.args.adaptive_embedding_dim

    @torch.no_grad()
    def eval_model(self,available_indices,inter_loc_indices,available_param_indices,inter_param_indices):
        self.model.eval()
        batch_loss_list = []
        for x_batch, y_batch in self.valset_loader:
            x_batch = x_batch.to(self.args.DEVICE)
            y_batch = y_batch.to(self.args.DEVICE)
            out_batch,mask,_ = self.model(x_batch,available_indices,available_param_indices,inter_loc_indices,inter_param_indices)
            out_batch = self.SCALER.inverse_transform(out_batch)
            loss = self.criterion(out_batch, y_batch[..., :1])
            batch_loss_list.append(loss.item())

        return np.mean(batch_loss_list)


    def loc_decision(self, mask, available_indices):
        abs_param_matrix = torch.abs(mask)
        sorted_values, indices = torch.sort(abs_param_matrix)
        num_selected = max(1, int(self.args.rb * len(available_indices)))  #based on current available nodes
        selected_indices = indices[:num_selected]
        new_mask = torch.ones_like(abs_param_matrix)
        new_mask[selected_indices] = 0
        new_mask = new_mask.view_as(mask)
        indices = torch.nonzero(new_mask).squeeze(-1).long()
        real_indices=available_indices[indices]
        return real_indices

    def param_decision(self, mask, available_param_indices):
        abs_param_matrix = torch.abs(mask)
        num_selected = int(round(self.args.rp * len(available_param_indices))) #based on current available parameters
        if num_selected % self.args.num_heads != 0:
            num_selected = (num_selected // self.args.num_heads) * self.args.num_heads
        num_selected = max(num_selected, 1)
        sorted_values, sorted_indices = torch.sort(abs_param_matrix)
        selected_indices = sorted_indices[:num_selected]
        new_mask = torch.ones_like(abs_param_matrix)
        new_mask[selected_indices] = 0
        new_mask = new_mask.view_as(mask)
        indices = torch.nonzero(new_mask).squeeze(-1).long()
        real_indices=available_param_indices[indices]
        return real_indices


    def train_one_epoch(
        self,available_indices,available_param_indices):
        self.model.train()

        total_loss=0
        id=0
        last_param_indices=torch.ones_like(torch.arange(self.model_dim), dtype=torch.bool).to(self.args.DEVICE)
        last_indices=torch.ones_like(torch.arange(self.args.num_nodes), dtype=torch.bool).to(self.args.DEVICE)
        for param_name, param in self.model.named_parameters():
            if "data_mask" in param_name:
                param.requires_grad = True
        for module in self.model.modules():
            if isinstance(module, SparseAttentionLayer):
                if hasattr(module, "parameter_mask"):
                    if isinstance(module.parameter_mask, torch.nn.Parameter):
                        module.parameter_mask.requires_grad = True
        for id, batch in enumerate(self.trainset_loader):
            list_loc =torch.arange(self.args.num_nodes)
            X, target = batch
            self.optimizer.zero_grad()
            X = X.to(self.args.DEVICE)
            target = target.to(self.args.DEVICE)
            label = target[..., :1]
            output,inter_loc_mask,inter_param_masks = self.model(X,available_indices,available_param_indices)
            real_loc_indices = self.loc_decision(inter_loc_mask, available_indices)
            real_param_indices=[]
            for i in range(6):
                real_param_indices.append(self.param_decision(inter_param_masks[i],available_param_indices[i]))
            real_param_indices=torch.stack(real_param_indices,0)
            output = self.SCALER.inverse_transform(output)
            loss = self.criterion(output, label)  # main loss L_{main}

            #add to buffer
            self.buffer.add_data(X[:3], label[:3], inter_loc_mask.unsqueeze(0).repeat(X[:3].shape[0], 1),inter_param_masks.repeat(X[:3].shape[0], 1,1),loss.detach().cpu())

            self.ind_seed+=1
            seed_everything(self.ind_seed)
            random_idx = torch.randint(0, self.args.num_nodes, (self.args.rand_num,))
            param_random_idx = torch.randint(0, self.model_dim, (self.args.rand_num*2,))
            seed_everything(self.args.seed)

            # in practice, we only randomly optimize the learnable node vector when the selected nodes are same as the ones in the last batch
            if torch.equal(last_indices,real_loc_indices):
                rand_loss=sum(torch.abs(self.model.data_mask[list_loc[random_idx]]))
                loss += rand_loss
            count=0

            # only optimize the learnable parameter vector when the selected parameters are same as the ones in the last batch
            if torch.equal(last_param_indices, real_param_indices):
                # find all attention layers
                for module in self.model.modules():
                    if isinstance(module, SparseAttentionLayer):
                        if hasattr(module, "parameter_mask"):
                            count+=1
                            l1_loss = torch.sum(torch.abs(module.parameter_mask))
                loss += l1_loss/1000

            #Prioritized Ticket Replay (PTR)
            if (not self.buffer.is_empty()) and id >= 1:
                # replay from buffer
                buff_x, buff_y, buff_loc_masks,buff_param_masks= self.buffer.get_data(3)
                avg_buff_loc_mask=torch.mean(buff_loc_masks,0)
                real_buff_loc_indices=self.loc_decision(avg_buff_loc_mask,available_indices)
                avg_buff_param_mask = torch.mean(buff_param_masks, 0)
                real_buff_param_indices=[]
                for i in range(6):
                    real_buff_param_indices.append(self.param_decision(avg_buff_param_mask[i],available_param_indices[i]))
                real_buff_param_indices=torch.stack(real_buff_param_indices,0)
                out,_,_ = self.model(buff_x,available_indices,available_param_indices,real_buff_loc_indices,real_buff_param_indices)
                out = self.SCALER.inverse_transform(out)
                loss += 0.2* self.criterion(out, buff_y)

            last_indices = real_loc_indices
            last_param_indices = real_param_indices
            loss.backward()
            self.optimizer.step()
            total_loss += loss.item()


        train_epoch_loss = total_loss / (id + 1)
        return train_epoch_loss,real_loc_indices,real_param_indices


    def train_one_epoch_static(
        self,available_indices,available_param_indices,flag):
        self.model.train()
        total_loss=0
        id=0
        if flag is False:
            for param_name, param in self.model.named_parameters():
                if "data_mask" in param_name:
                    param.requires_grad = False
            for module in self.model.modules():
                if isinstance(module, SparseAttentionLayer):
                    if hasattr(module, "parameter_mask"):
                        if isinstance(module.parameter_mask, torch.nn.Parameter):
                            module.parameter_mask.requires_grad = False
        else:
            for param_name, param in self.model.named_parameters():
                if "data_mask" in param_name:
                    param.requires_grad = True
            for module in self.model.modules():
                if isinstance(module, SparseAttentionLayer):
                    if hasattr(module, "parameter_mask"):
                        if isinstance(module.parameter_mask, torch.nn.Parameter):
                            module.parameter_mask.requires_grad = True

        for id, batch in enumerate(self.trainset_loader):
            X, target = batch
            self.optimizer.zero_grad()
            X = X.to(self.args.DEVICE)
            target = target.to(self.args.DEVICE)
            label = target[..., :1]
            output,_,_ = self.model(X,available_indices,available_param_indices)
            output = self.SCALER.inverse_transform(output)
            loss = self.criterion(output, label)
            loss.backward()
            self.optimizer.step()
            total_loss += loss.item()
        train_epoch_loss = total_loss / (id + 1)
        return train_epoch_loss


    def train(self):
        self.model = self.model.to(self.args.DEVICE)
        available_indices = torch.arange(self.args.num_nodes).to(self.args.DEVICE)
        available_param_indices = torch.arange(self.model_dim).to(self.args.DEVICE)
        available_param_indices = available_param_indices.unsqueeze(0).repeat(6, 1)

        while True: # USS iteration
            wait = 0
            min_val_loss = np.inf
            self.buffer = PrioritizedReplayBuffer()
            for epoch in range(1, 2):  # increase the epoch if needed

                # available_indices: remained nodes for k-th iteration of USS
                # available_param_indices: remained dimensions of parameters for k-th iteration of USS
                train_loss, real_loc_indices, real_param_indices = self.train_one_epoch(available_indices,
                                                                                          available_param_indices)

                # freeze the learnable node and parameter vector might lead to a better performance
                train_loss = self.train_one_epoch_static(available_indices, available_param_indices,
                                                             False)

                val_loss = self.eval_model(available_indices, real_loc_indices, available_param_indices,
                                           real_param_indices)

                if val_loss < min_val_loss:
                    min_val_loss = val_loss
                    best_indices = real_loc_indices
                    best_param_indices = real_param_indices
                    best_state_dict = copy.deepcopy(self.model.state_dict())
                else:
                    wait += 1
                    if wait >= self.early_stop:
                        break

            self.model.load_state_dict(best_state_dict)
            torch.save(best_state_dict, self.save)
            self.test_offline(available_indices,best_indices,available_param_indices,best_param_indices)

            # obtain the selected node and parameters
            available_indices = copy.deepcopy(best_indices)
            available_param_indices = copy.deepcopy(best_param_indices)
            print("Node sparsity:", round(1-len(available_indices)/self.args.num_nodes,4))
            print("Param sparsity:", round(1 - len(available_param_indices[0]) / self.model_dim,4))

            # exit when the rest nodes less than 1
            if len(available_indices) <= 1:
                break

    def test_offline(self,available_indices,real_loc_indices,available_param_indices,real_param_indices):
        self.model.eval()
        y_pred = []
        y_true = []
        with torch.no_grad():
            for x_batch, y_batch in self.testset_loader:
                x_batch = x_batch.to(self.args.DEVICE)
                y_batch = y_batch[..., :1].to(self.args.DEVICE)
                out_batch,_,_ = self.model(x_batch,available_indices,available_param_indices,real_loc_indices,real_param_indices)
                out_batch = self.SCALER.inverse_transform(out_batch)
                y_true.append(y_batch)
                y_pred.append(out_batch)
            y_true = torch.cat(y_true, dim=0)
            y_pred = torch.cat(y_pred, dim=0)
        mae, rmse, mape, _ = All_Metrics(y_pred, y_true, self.args.mask_num_1, self.args.mask_num_2)
        printt("Average Horizon, MAE: {:.2f}, RMSE: {:.2f}, MAPE: {:.4f}%".format(
            mae, rmse, mape * 100))
