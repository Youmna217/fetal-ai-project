# Authors : Youmna Chalak, Miryam Harajly

# Step 3 : Our own training loop (zero_grad, backward, step), validation at every epoch,
#          best checkpoint saved, early stopping

import copy
import os
import time

import torch
from torch.utils.data import Dataset

from prenatal_ai.evaluation import Evaluator


#My 1st class

class TensorPairDataset(Dataset):
    '''
        TensorPairDataset class is a small Dataset that gives (x[i], y[i]) from two tensors.
        It is used for the tables and the small images of the baselines.
    '''

    def __init__(self, x, y):
        '''
            Constructor saves the inputs (N, ...) and the labels (N,).
        '''

        assert x.shape[0]==y.shape[0], "One label per sample"

        self.__x=x
        self.__y=y

    def __len__(self):
        return self.__y.shape[0]

    def __getitem__(self, i):
        return self.__x[i],self.__y[i]


#My 2nd class

class Trainer:
    '''
        Trainer class trains a PyTorch network for binary classification.
        At every epoch it trains on all the batches, then measures the validation loss.
        It keeps the weights of the best epoch (lowest validation loss) and stops early
        when the validation loss does not improve for "patience" epochs.
    '''

    def __init__(self, network, loss_function, optimizer, epochs, patience,
                 checkpoint_path=None, augment=None, device="cpu", verbose=False):
        '''
            Constructor saves the training settings.
            network is an nn.Module that returns one logit per sample, shape (N,).
            loss_function is for example nn.BCEWithLogitsLoss.
            optimizer is for example torch.optim.Adam(network.parameters()).
            epochs is the maximum number of epochs, patience the early-stopping patience.
            checkpoint_path is a .pt file for the best weights (or None).
            augment is a function applied to each training batch (or None).
            verbose=True prints one line per epoch (useful for the long CNN trainings).
        '''

        self.__network=network.to(device)
        self.__loss_function=loss_function
        self.__optimizer=optimizer
        self.__epochs=epochs
        self.__patience=patience
        self.__checkpoint_path=checkpoint_path
        self.__augment=augment
        self.__device=device
        self.__verbose=verbose

        #One dictionary per epoch: {"epoch", "train_loss", "val_loss", "val_balanced_accuracy"}
        self.__history=[]

    def fit(self, train_loader, val_loader):
        '''
            fit method runs the training loop and returns the history (list of dictionaries).
        '''

        bestLoss=float("inf")
        bestWeights=copy.deepcopy(self.__network.state_dict())
        waitNb=0
        self.__history=[]

        for epoch in range(1,self.__epochs+1):

            start=time.time()

            #First i train on every batch
            trainLoss=self.__train_one_epoch(train_loader)

            #Now i measure the validation loss and balanced accuracy
            valLoss,valBacc=self.__validate(val_loader)

            self.__history.append({"epoch":epoch,"train_loss":trainLoss,
                                   "val_loss":valLoss,"val_balanced_accuracy":valBacc})

            if self.__verbose:
                print(f"    epoch {epoch:2d}/{self.__epochs}  train loss {trainLoss:.3f}  "
                      f"val loss {valLoss:.3f}  val balanced acc {valBacc:.3f}  ({time.time()-start:.0f} s)",
                      flush=True)

            #I keep the best weights (lowest validation loss)
            if valLoss<bestLoss:
                bestLoss=valLoss
                bestWeights=copy.deepcopy(self.__network.state_dict())
                waitNb=0
                self.__save_checkpoint(bestWeights,epoch)
            else:
                waitNb=waitNb+1

                #Early stopping: no improvement for "patience" epochs
                if waitNb>=self.__patience:
                    break

        #At the end, the network gets back the best weights
        self.__network.load_state_dict(bestWeights)

        return self.get_history()

    def __train_one_epoch(self, loader):
        '''
            __train_one_epoch private method does one pass on the training data.
            It returns the mean training loss.
        '''

        self.__network.train()

        total=0.0
        count=0

        for x,y in loader:
            x=x.to(self.__device)
            y=y.to(self.__device).float()

            #Augmentation is only used during training
            if self.__augment is not None:
                x=self.__augment(x)

            #The 3 steps of the course: zero_grad, backward, step
            self.__optimizer.zero_grad()
            logits=self.__network(x)                                       # (B,)
            loss=self.__loss_function(logits,y)
            loss.backward()
            self.__optimizer.step()

            total=total+loss.item()*y.shape[0]
            count=count+y.shape[0]

        resultR=total/count

        return resultR

    def __validate(self, loader):
        '''
            __validate private method measures the loss and the balanced accuracy on the validation set.
            No gradient is needed, so i use torch.no_grad().
        '''

        self.__network.eval()

        total=0.0
        allLabels=[]
        allProbs=[]

        with torch.no_grad():
            for x,y in loader:
                x=x.to(self.__device)
                y=y.to(self.__device).float()

                logits=self.__network(x)
                total=total+self.__loss_function(logits,y).item()*y.shape[0]

                allLabels.append(y.long().cpu())
                allProbs.append(torch.sigmoid(logits).cpu())

        labels=torch.cat(allLabels)                                        # (N,)
        probs=torch.cat(allProbs)                                          # (N,)

        valLoss=total/labels.shape[0]
        valBacc=Evaluator().evaluate(labels,probs)["balanced_accuracy"]

        return valLoss,valBacc

    def __save_checkpoint(self, weights, epoch):
        '''
            __save_checkpoint private method saves the best weights in a file (if a path was given).
        '''

        if self.__checkpoint_path is None:
            return

        folder=os.path.dirname(self.__checkpoint_path)

        if folder!="":
            os.makedirs(folder,exist_ok=True)

        torch.save({"epoch":epoch,"weights":weights},self.__checkpoint_path)

    def get_history(self):
        '''
            get_history method returns a copy of the training history.
        '''

        return [dict(h) for h in self.__history]
