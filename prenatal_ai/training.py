# Step 3: Implementation of our own training loop.
# We explicitly implement the main training operations introduced
# in our course: zero_grad(), backward() and step().
# We also perform validation after each epoch, save the best
# model checkpoint and implement early stopping.

import copy
import os
import time

import torch
from torch.utils.data import Dataset

from prenatal_ai.evaluation import Evaluator


# Our custom tensor-based dataset

class TensorPairDataset(Dataset):
    '''
        We implement a simple PyTorch Dataset that allows us
        to retrieve input-label pairs (x[i], y[i]) from two tensors.

        We use this dataset for our tabular data and the small
        images used in our baseline experiments.
    '''

    def __init__(self, x, y):
        '''
            We initialize our dataset by storing the input tensor
            of shape (N, ...) and the corresponding labels
            of shape (N,).

            We ensure that each input sample has exactly one label.
        '''

        assert x.shape[0]==y.shape[0], "One label per sample"

        self.__x=x
        self.__y=y

    def __len__(self):
        return self.__y.shape[0]

    def __getitem__(self, i):
        return self.__x[i],self.__y[i]


# Our neural network training class

class Trainer:
    '''
        We implement our own training procedure for PyTorch
        neural networks performing binary classification.

        During each epoch, we train our network on all training
        batches and then evaluate its performance on the
        validation set.

        We retain the model weights corresponding to the lowest
        validation loss observed during training.

        We also implement early stopping to terminate training
        when the validation loss does not improve for a specified
        number of consecutive epochs, defined by patience.
    '''

    def __init__(self, network, loss_function, optimizer, epochs, patience,
                 checkpoint_path=None, augment=None, device="cpu", verbose=False):
        '''
            We initialize our trainer with the parameters required
            to control the training and validation procedures.

            - network: our PyTorch nn.Module, which returns one
              logit per sample with shape (N,).

            - loss_function: the loss function used to evaluate
              our predictions, such as nn.BCEWithLogitsLoss.

            - optimizer: the optimisation algorithm used to update
              our network parameters, such as torch.optim.Adam.

            - epochs: the maximum number of training epochs.

            - patience: the number of consecutive epochs without
              improvement allowed before we stop training.

            - checkpoint_path: the path of the .pt file where we
              save our best model weights, or None.

            - augment: an optional augmentation function that we
              apply exclusively to our training batches.

            - device: the device on which we perform our computations.

            - verbose: when enabled, we display the training results
              after each epoch, which is particularly useful during
              our longer CNN training experiments.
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

        # We store the results of each epoch in a dictionary containing
        # the epoch number, training loss, validation loss and
        # validation balanced accuracy.
        self.__history=[]

    def fit(self, train_loader, val_loader):
        '''
            We execute our complete training and validation procedure.

            Throughout training, we monitor the validation loss,
            retain the best model weights and apply early stopping
            when necessary.

            At the end, we return our training history as a list
            of dictionaries containing the results of each epoch.
        '''

        bestLoss=float("inf")
        bestWeights=copy.deepcopy(self.__network.state_dict())
        waitNb=0
        self.__history=[]

        for epoch in range(1,self.__epochs+1):

            start=time.time()

            # First, we train our network on every training batch.
            trainLoss=self.__train_one_epoch(train_loader)

            # We then evaluate the validation loss and balanced accuracy
            # to monitor our model's performance on the validation set.
            valLoss,valBacc=self.__validate(val_loader)

            self.__history.append({"epoch":epoch,"train_loss":trainLoss,
                                   "val_loss":valLoss,"val_balanced_accuracy":valBacc})

            if self.__verbose:
                print(f"    epoch {epoch:2d}/{self.__epochs}  train loss {trainLoss:.3f}  "
                      f"val loss {valLoss:.3f}  val balanced acc {valBacc:.3f}  ({time.time()-start:.0f} s)",
                      flush=True)

            # Whenever the validation loss improves, we retain
            # the corresponding model weights and save a checkpoint.
            # We also reset our early-stopping counter.
            if valLoss<bestLoss:
                bestLoss=valLoss
                bestWeights=copy.deepcopy(self.__network.state_dict())
                waitNb=0
                self.__save_checkpoint(bestWeights,epoch)
            else:
                waitNb=waitNb+1

                # We stop training when the validation loss has not
                # improved for the specified number of consecutive epochs.
                if waitNb>=self.__patience:
                    break

        # At the end of training, we restore the model weights
        # corresponding to the lowest observed validation loss,
        # rather than keeping the weights of the final epoch.
        self.__network.load_state_dict(bestWeights)

        return self.get_history()

    def __train_one_epoch(self, loader):
        '''
            We perform one complete pass through our training dataset.

            For each batch, we compute the predictions and loss,
            calculate the gradients through backpropagation and
            update our network parameters.

            We return the average training loss across all samples
            processed during the epoch.
        '''

        self.__network.train()

        total=0.0
        count=0

        for x,y in loader:
            x=x.to(self.__device)
            y=y.to(self.__device).float()

            # We apply data augmentation exclusively during training
            # when an augmentation function has been provided.
            if self.__augment is not None:
                x=self.__augment(x)

            # We explicitly implement the three main training operations
            # introduced in our course:
            #
            # 1. zero_grad(): reset the previously accumulated gradients.
            # 2. backward(): compute the gradients of the loss.
            # 3. step(): update the network parameters using the optimizer.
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
            We evaluate our network on the validation dataset
            by computing the validation loss and balanced accuracy.

            Since we do not update the network parameters during
            validation, we disable gradient computation using
            torch.no_grad().

            We convert the predicted logits into probabilities
            using the sigmoid function and pass these probabilities,
            together with the corresponding labels, to our Evaluator.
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
            We save our best model weights in a checkpoint file
            whenever the validation loss improves.

            We also store the corresponding epoch number so that
            we can identify when our model achieved its lowest
            validation loss.

            If no checkpoint path is provided, we skip this operation.
        '''

        if self.__checkpoint_path is None:
            return

        folder=os.path.dirname(self.__checkpoint_path)

        if folder!="":
            os.makedirs(folder,exist_ok=True)

        torch.save({"epoch":epoch,"weights":weights},self.__checkpoint_path)

    def get_history(self):
        '''
            We return a copy of our training history to prevent
            external modifications from affecting the stored results.

            We use this history to analyse the evolution of our
            training loss, validation loss and balanced accuracy
            throughout the training process.
        '''

        return [dict(h) for h in self.__history]
