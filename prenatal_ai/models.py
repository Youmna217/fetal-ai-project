# Authors : Youmna Chalak, Miryam Harajly

# Step 3 : The models. They all share the abstract class ScreeningModel, so the experiment code
#          only calls fit(), predict_proba() and get_name() and never needs to know which model it runs.

from abc import ABC, abstractmethod

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from prenatal_ai.augmentation import NoiseBlurAugmentation
from prenatal_ai.networks import PretrainedResNet18, SmallCNN
from prenatal_ai.preprocessing import Standardiser
from prenatal_ai.training import TensorPairDataset, Trainer


#My 1st class

class ScreeningModel(ABC):
    '''
        ScreeningModel is the abstract class shared by all the baselines and all the networks.
    '''

    def __init__(self, name):
        '''
            Constructor saves the name of the model (used in the result tables).
        '''

        self.__name=name

    def get_name(self):
        '''
            get_name method returns the name of the model.
        '''

        return self.__name

    @abstractmethod
    def fit(self, x_train, y_train, x_val, y_val):
        '''
            fit method learns from the training set.
            The validation set is only used to choose settings or keep the best epoch.
        '''

    @abstractmethod
    def predict_proba(self, x):
        '''
            predict_proba method returns a tensor (N,) with the probability of class 1.
        '''

    def get_history(self):
        '''
            get_history method returns the training history (empty for models without training).
        '''

        return []


#My 2nd class

class ZScoreRule(ScreeningModel):
    '''
        ZScoreRule class is the clinical rule of NIPT screening:
        a record is positive if the Z-score of chromosome 13, 18 or 21 is >= threshold (usually 3).
        It learns nothing: fit() does nothing.
    '''

    def __init__(self, column_indices, threshold):
        '''
            Constructor saves the positions of the Z-score columns and the threshold.
            column_indices are the positions of z13, z18 and z21 in the feature tensor.
        '''

        super().__init__(f"z-score rule (Z>={threshold})")

        self.__columns=list(column_indices)
        self.__threshold=threshold

    def fit(self, x_train, y_train, x_val, y_val):
        '''
            fit method does nothing: the rule is fixed by the doctors, not learned.
        '''

        pass

    def predict_proba(self, x):
        '''
            predict_proba method uses the largest of the 3 Z-scores.
            sigmoid(maxZ - threshold) is >= 0.5 exactly when maxZ >= threshold, so the rule
            gives the same decision, and the score can still be used for the AUC.
        '''

        z=x[:,self.__columns].float()                                     # (N, 3)
        z=torch.nan_to_num(z,nan=0.0)                                      #a missing Z-score counts as normal
        maxZ=z.max(dim=1).values                                           # (N,)

        resultR=torch.sigmoid(maxZ-self.__threshold)

        return resultR


#My 3rd class

class KNNClassifier(ScreeningModel):
    '''
        KNNClassifier class is the k-NN of our labs, rewritten with tensors (no Python loops):
        torch.cdist computes all the distances at once and topk finds the k nearest.
        Each neighbour votes with a weight 1 / (size of its class), so the big class does not win
        only because it is big (class balancing).
    '''

    def __init__(self, k):
        '''
            Constructor saves k, the number of neighbours.
        '''

        super().__init__(f"k-NN k={k}")

        self.__k=k
        self.__standardiser=Standardiser()
        self.__x=None
        self.__y=None
        self.__class_weight=None

    def fit(self, x_train, y_train, x_val, y_val):
        '''
            fit method stores the standardised training data (k-NN has no training).
        '''

        x=x_train.flatten(start_dim=1)                                    # (N, D): images become vectors

        self.__standardiser.fit(x)
        self.__x=self.__standardiser.transform(x)                         # (N, D)
        self.__y=y_train.long().clone()                                   # (N,)

        #Weight of each class = 1 / number of training samples of that class
        counts=torch.bincount(self.__y,minlength=2).float()               # (2,)
        self.__class_weight=1.0/counts.clamp(min=1)                       # (2,)

    def predict_proba(self, x):
        '''
            predict_proba method returns the weighted share of positive neighbours.
        '''

        assert self.__x is not None, "Call fit() first"

        q=self.__standardiser.transform(x.flatten(start_dim=1))          # (M, D)

        distances=torch.cdist(q,self.__x)                                 # (M, N): all distances at once
        k=min(self.__k,self.__x.shape[0])
        nearest=distances.topk(k,dim=1,largest=False).indices             # (M, k)

        labels=self.__y[nearest]                                          # (M, k)
        weights=self.__class_weight[labels]                               # (M, k)

        resultR=(weights*labels.float()).sum(dim=1)/weights.sum(dim=1)    # (M,)

        return resultR


#My 4th class

class LogisticNet(nn.Module):
    '''
        LogisticNet class is a logistic regression written as a PyTorch network:
        one linear layer that gives one logit per sample. The sigmoid is inside the loss.
    '''

    def __init__(self, n_features):
        '''
            Constructor creates the linear layer.
        '''

        super().__init__()

        self.linear=nn.Linear(n_features,1)

    def forward(self, x):
        '''
            forward method flattens the input and returns the logits, shape (N,).
        '''

        x=x.flatten(start_dim=1)                                          # (N, D)

        return self.linear(x).squeeze(1)                                  # (N,)


#My 5th class

class StandardisedNetwork(nn.Module):
    '''
        StandardisedNetwork class puts the normalisation INSIDE the network, as its first step.
        Why: the augmentation and the degradations work on the real values (pixels in [0, 1]),
        so the normalisation must come after them. It also means a saved checkpoint contains
        its own training statistics (useful for the demo).
        The statistics are buffers: they are saved with the weights but never trained.
    '''

    def __init__(self, standardiser, network):
        '''
            Constructor copies the training statistics of a fitted Standardiser and keeps the network.
        '''

        super().__init__()

        self.register_buffer("mean",standardiser.get_mean())
        self.register_buffer("std",standardiser.get_std())

        fill=standardiser.get_fill()
        self.register_buffer("fill",fill if fill is not None else torch.zeros_like(self.mean))

        self.network=network

    def forward(self, x):
        '''
            forward method: fill the missing values (tables only), standardise with broadcasting, run the network.
        '''

        x=x.float()

        if x.ndim==2:
            x=torch.where(torch.isnan(x),self.fill,x)

        x=(x-self.mean)/self.std                                          #broadcasting

        return self.network(x)


#My 6th class

class TorchClassifier(ScreeningModel):
    '''
        TorchClassifier class turns any PyTorch network into a ScreeningModel.
        It standardises the data with the training statistics (inside the network), uses class
        weights for the imbalance, and trains the network with our Trainer.
        The same class is used for the logistic regression, the MLP and the CNNs.
    '''

    def __init__(self, name, build_network, settings, checkpoint_path=None, augment=None):
        '''
            Constructor saves how to build the network and the training settings.
            build_network is a function: input shape of one sample -> nn.Module.
            settings is a dict: {"lr", "epochs", "patience", "batch_size", "weight_decay"}.
            augment is a function applied to each training batch (or None).
        '''

        super().__init__(name)

        self.__build_network=build_network
        self.__settings=dict(settings)
        self.__checkpoint_path=checkpoint_path
        self.__augment=augment
        self.__device="cuda" if torch.cuda.is_available() else "cpu"

        self.__network=None
        self.__standardiser=Standardiser()
        self.__history=[]

    def fit(self, x_train, y_train, x_val, y_val):
        '''
            fit method standardises the data, builds the network and trains it.
        '''

        settings=self.__settings

        #First i compute the statistics on the TRAINING set only
        self.__standardiser.fit(x_train)

        #Now i build the network for the shape of one sample, with the normalisation as first step
        network=self.__build_network(tuple(x_train.shape[1:]))
        self.__network=StandardisedNetwork(self.__standardiser,network)

        #The DataLoaders give the raw values: augmentation first, normalisation inside the network
        xTrain=x_train
        xVal=x_val

        #Class weight: a positive sample counts (number of negatives / number of positives) times
        positives=y_train.sum().clamp(min=1).float()
        negatives=(y_train.shape[0]-y_train.sum()).float()
        lossFunction=nn.BCEWithLogitsLoss(pos_weight=(negatives/positives).to(self.__device))

        optimizer=torch.optim.Adam(self.__network.parameters(),lr=settings["lr"],
                                   weight_decay=settings.get("weight_decay",0.0))

        #I create the DataLoaders (the training one is shuffled at every epoch)
        trainLoader=DataLoader(TensorPairDataset(xTrain,y_train),batch_size=settings["batch_size"],shuffle=True)
        valLoader=DataLoader(TensorPairDataset(xVal,y_val),batch_size=settings["batch_size"])

        trainer=Trainer(self.__network,lossFunction,optimizer,settings["epochs"],settings["patience"],
                        self.__checkpoint_path,self.__augment,self.__device,
                        verbose=settings.get("verbose",False))

        self.__history=trainer.fit(trainLoader,valLoader)

    def predict_proba(self, x):
        '''
            predict_proba method returns the sigmoid of the logits, shape (N,).
            x has the raw values (the network standardises them itself).
        '''

        assert self.__network is not None, "Call fit() first"

        batchSize=self.__settings["batch_size"]
        results=[]

        self.__network.eval()

        with torch.no_grad():
            for start in range(0,x.shape[0],batchSize):
                batch=x[start:start+batchSize].to(self.__device)
                results.append(torch.sigmoid(self.__network(batch)).cpu())

        resultR=torch.cat(results)                                        # (N,)

        return resultR

    def get_history(self):
        '''
            get_history method returns a copy of the training history (for the loss curves).
        '''

        return [dict(h) for h in self.__history]

    def get_network(self):
        '''
            get_network method returns the trained network (normalisation included).
        '''

        return self.__network


#My 1st function

def make_network(config, sample_shape):
    '''
        make_network function creates the (untrained) PyTorch network described by a JSON entry.
        sample_shape is the shape of one sample, for example (16,) for a table or (1, 224, 224) for an image.
    '''

    kind=config["type"]

    if kind=="logistic":
        #The number of inputs is the number of values in one sample
        n=1
        for d in sample_shape:
            n=n*d
        return LogisticNet(n)

    if kind=="small_cnn":
        return SmallCNN(in_channels=sample_shape[0])

    if kind=="resnet18":
        return PretrainedResNet18(pretrained=config.get("pretrained",True))

    raise ValueError(f"Unknown network type: {kind}")


#My 2nd function

def build_model(config, feature_names=None, checkpoint_path=None):
    '''
        build_model function creates a model from a JSON entry, for example
        {"type": "knn", "k": 5} or {"type": "resnet18", "name": "resnet18_aug", "augment": true, ...}.
        This way, a new model in an experiment is a new line in a JSON file (rule C9).
        feature_names is the list of the table columns (needed by the Z-score rule).
    '''

    kind=config["type"]

    if kind=="zscore_rule":
        #I find the positions of the Z-score columns in the feature list
        indices=[feature_names.index(name) for name in config["columns"]]
        return ZScoreRule(indices,config["threshold"])

    if kind=="knn":
        return KNNClassifier(config["k"])

    #All the other models are PyTorch networks trained by our Trainer
    settings={key:config[key] for key in ["lr","epochs","patience","batch_size"]}
    settings["weight_decay"]=config.get("weight_decay",0.0)
    settings["verbose"]=config.get("verbose",False)

    augment=NoiseBlurAugmentation(**config.get("augment_settings",{})) if config.get("augment",False) else None
    name=config.get("name","logistic regression" if kind=="logistic" else kind)

    return TorchClassifier(name,lambda shape:make_network(config,shape),settings,checkpoint_path,augment)


#My 3rd function

def load_network(config, checkpoint_path, sample_shape):
    '''
        load_network function rebuilds a trained network from its checkpoint file.
        It is used by the final evaluation and by the demo.
        The ImageNet weights are not downloaded again: all the weights come from the checkpoint.
    '''

    #First i build an empty network with the same architecture
    network=make_network({**config,"pretrained":False},sample_shape)

    #The normalisation buffers get their real values from the checkpoint (load_state_dict)
    dummy=Standardiser().fit(torch.zeros((2,)+tuple(sample_shape)))
    wrapped=StandardisedNetwork(dummy,network)

    saved=torch.load(checkpoint_path,map_location="cpu")
    wrapped.load_state_dict(saved["weights"])
    wrapped.eval()

    return wrapped
