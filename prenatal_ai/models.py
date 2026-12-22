# Step 3: Implementation of our classification models.
# We use a common abstract class, ScreeningModel, for all our models.
# This allows us to call fit(), predict_proba() and get_name()
# in our experiments independently of the model being used.

from abc import ABC, abstractmethod

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from prenatal_ai.augmentation import NoiseBlurAugmentation
from prenatal_ai.networks import PretrainedResNet18, SmallCNN
from prenatal_ai.preprocessing import Standardiser
from prenatal_ai.training import TensorPairDataset, Trainer


# Our abstract classification model

class ScreeningModel(ABC):
    '''
        We define a common abstract class shared by all our
        baseline models and neural networks.
    '''

    def __init__(self, name):
        '''
            We store the model name, which we later use
            in our experimental results and summary tables.
        '''

        self.__name=name

    def get_name(self):
        '''
            We return the name of the model.
        '''

        return self.__name

    @abstractmethod
    def fit(self, x_train, y_train, x_val, y_val):
        '''
            We train the model using the training set.

            We use the validation set only to select settings
            or retain the best training epoch.
        '''

    @abstractmethod
    def predict_proba(self, x):
        '''
            We return a tensor of shape (N,) containing
            the predicted probability of class 1 for each sample.
        '''

    def get_history(self):
        '''
            We return the training history.
            For models that do not require training, we return an empty list.
        '''

        return []


# Our Z-score baseline

class ZScoreRule(ScreeningModel):
    '''
        We implement the clinical Z-score rule as a baseline
        for our NIPT screening task.

        A record is classified as positive if the Z-score of
        chromosome 13, 18 or 21 reaches or exceeds the specified
        threshold, which is usually 3.

        Since this is a predefined rule, no training is required.
    '''

    def __init__(self, column_indices, threshold):
        '''
            We store the threshold and the positions of the
            Z-score columns corresponding to z13, z18 and z21
            in our feature tensor.
        '''

        super().__init__(f"z-score rule (Z>={threshold})")

        self.__columns=list(column_indices)
        self.__threshold=threshold

    def fit(self, x_train, y_train, x_val, y_val):
        '''
            We do not perform any training because this baseline
            relies on a predefined screening rule rather than
            parameters learned from the data.
        '''

        pass

    def predict_proba(self, x):
        '''
            We extract the maximum Z-score among the three chromosomes.

            We then apply sigmoid(maxZ - threshold) to obtain a score
            between 0 and 1.

            This score is greater than or equal to 0.5 exactly when
            maxZ is greater than or equal to the threshold.

            This allows us to preserve the original classification rule
            while obtaining a score that can also be used to compute AUC.
        '''

        z=x[:,self.__columns].float()                                     # (N, 3)
        z=torch.nan_to_num(z,nan=0.0)                                      # We replace missing Z-scores with zero
        maxZ=z.max(dim=1).values                                           # (N,)

        resultR=torch.sigmoid(maxZ-self.__threshold)

        return resultR


# Our k-nearest neighbours baseline

class KNNClassifier(ScreeningModel):
    '''
        We implement the k-NN algorithm studied during our laboratory
        sessions using tensor operations instead of Python loops.

        We use torch.cdist to compute the distances simultaneously
        and topk to identify the k nearest neighbours.

        To account for class imbalance, we assign each neighbour
        a weight inversely proportional to the size of its class.

        This prevents the majority class from dominating the prediction
        simply because it contains more training samples.
    '''

    def __init__(self, k):
        '''
            We initialize our classifier by storing k,
            the number of nearest neighbours to consider.
        '''

        super().__init__(f"k-NN k={k}")

        self.__k=k
        self.__standardiser=Standardiser()
        self.__x=None
        self.__y=None
        self.__class_weight=None

    def fit(self, x_train, y_train, x_val, y_val):
        '''
            Since k-NN does not require iterative training,
            we standardise and store our training data
            together with the corresponding labels.
        '''

        x=x_train.flatten(start_dim=1)                                    # (N, D): We convert images into vectors

        self.__standardiser.fit(x)
        self.__x=self.__standardiser.transform(x)                         # (N, D)
        self.__y=y_train.long().clone()                                   # (N,)

        # We assign each class a weight equal to the inverse
        # of its number of training samples.
        counts=torch.bincount(self.__y,minlength=2).float()               # (2,)
        self.__class_weight=1.0/counts.clamp(min=1)                       # (2,)

    def predict_proba(self, x):
        '''
            We calculate the predicted probability of the positive
            class as the weighted proportion of positive neighbours.
        '''

        assert self.__x is not None, "Call fit() first"

        q=self.__standardiser.transform(x.flatten(start_dim=1))          # (M, D)

        # We calculate all distances between the input samples
        # and our stored training samples.
        distances=torch.cdist(q,self.__x)                                 # (M, N): all distances at once
        k=min(self.__k,self.__x.shape[0])
        nearest=distances.topk(k,dim=1,largest=False).indices             # (M, k)

        labels=self.__y[nearest]                                          # (M, k)
        weights=self.__class_weight[labels]                               # (M, k)

        resultR=(weights*labels.float()).sum(dim=1)/weights.sum(dim=1)    # (M,)

        return resultR


# Our logistic regression network

class LogisticNet(nn.Module):
    '''
        We implement logistic regression as a simple PyTorch network
        containing a single linear layer.

        The network produces one logit per sample.
        During training, the sigmoid operation is handled directly
        by our loss function.
    '''

    def __init__(self, n_features):
        '''
            We initialize the linear layer using the number
            of input features.
        '''

        super().__init__()

        self.linear=nn.Linear(n_features,1)

    def forward(self, x):
        '''
            We flatten the input samples and pass them through
            the linear layer to obtain a tensor of logits
            with shape (N,).
        '''

        x=x.flatten(start_dim=1)                                          # (N, D)

        return self.linear(x).squeeze(1)                                  # (N,)


# Our network with integrated standardisation

class StandardisedNetwork(nn.Module):
    '''
        We integrate the standardisation procedure directly into
        our neural networks as their first processing step.

        We made this choice because our augmentations and degradations
        operate on the original input values, such as ultrasound
        pixel values between 0 and 1.

        Therefore, we need to apply standardisation after these operations.

        This approach also allows us to store the training statistics
        within each model checkpoint, which is particularly useful
        during our final evaluation and interactive demonstration.

        We register these statistics as buffers so that they are saved
        alongside the model weights without being trainable parameters.
    '''

    def __init__(self, standardiser, network):
        '''
            We retrieve the statistics from our fitted Standardiser
            and store the network that will process the standardised data.
        '''

        super().__init__()

        self.register_buffer("mean",standardiser.get_mean())
        self.register_buffer("std",standardiser.get_std())

        fill=standardiser.get_fill()
        self.register_buffer("fill",fill if fill is not None else torch.zeros_like(self.mean))

        self.network=network

    def forward(self, x):
        '''
            We first replace missing values when working with tabular data.

            We then standardise the input using broadcasting
            and pass the resulting tensor through our network.
        '''

        x=x.float()

        if x.ndim==2:
            x=torch.where(torch.isnan(x),self.fill,x)

        x=(x-self.mean)/self.std                                          # We standardise using broadcasting

        return self.network(x)


# Our general PyTorch classifier

class TorchClassifier(ScreeningModel):
    '''
        We use this class to integrate PyTorch networks into
        our common ScreeningModel interface.

        We standardise the input data using statistics computed
        exclusively from the training set.

        We also introduce class weights to account for class imbalance
        and train our networks using our Trainer class.

        This common implementation allows us to use the same
        training procedure for logistic regression, MLPs and CNNs.
    '''

    def __init__(self, name, build_network, settings, checkpoint_path=None, augment=None):
        '''
            We store the network construction function,
            training settings and optional augmentation procedure.

            The build_network function receives the shape of one sample
            and returns a PyTorch nn.Module.

            Our training settings include the learning rate,
            number of epochs, patience, batch size and weight decay.

            When augmentation is enabled, we apply it to the
            training batches.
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
            We prepare our training data, construct the network
            and train it using the specified configuration.
        '''

        settings=self.__settings

        # First, we compute the standardisation statistics using
        # only the training set to prevent data leakage.
        self.__standardiser.fit(x_train)

        # We construct the network according to the shape of one sample
        # and integrate standardisation as its first processing step.
        network=self.__build_network(tuple(x_train.shape[1:]))
        self.__network=StandardisedNetwork(self.__standardiser,network)

        # We provide the original values to our DataLoaders.
        # Augmentation is applied first, followed by standardisation
        # inside the network.
        xTrain=x_train
        xVal=x_val

        # To account for class imbalance, we calculate the positive
        # class weight as the ratio of negative to positive samples.
        positives=y_train.sum().clamp(min=1).float()
        negatives=(y_train.shape[0]-y_train.sum()).float()
        lossFunction=nn.BCEWithLogitsLoss(pos_weight=(negatives/positives).to(self.__device))

        optimizer=torch.optim.Adam(self.__network.parameters(),lr=settings["lr"],
                                   weight_decay=settings.get("weight_decay",0.0))

        # We create the training and validation DataLoaders.
        # We shuffle the training samples at each epoch while
        # keeping the validation samples in their original order.
        trainLoader=DataLoader(TensorPairDataset(xTrain,y_train),batch_size=settings["batch_size"],shuffle=True)
        valLoader=DataLoader(TensorPairDataset(xVal,y_val),batch_size=settings["batch_size"])

        trainer=Trainer(self.__network,lossFunction,optimizer,settings["epochs"],settings["patience"],
                        self.__checkpoint_path,self.__augment,self.__device,
                        verbose=settings.get("verbose",False))

        self.__history=trainer.fit(trainLoader,valLoader)

    def predict_proba(self, x):
        '''
            We obtain the predicted probabilities by applying
            the sigmoid function to the logits produced by our network.

            We process the samples in batches and return a tensor
            of shape (N,).

            We provide the original input values because
            standardisation is already integrated into our network.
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
            We return a copy of the training history so that
            we can generate our training and validation loss curves.
        '''

        return [dict(h) for h in self.__history]

    def get_network(self):
        '''
            We return the trained network, including its
            integrated standardisation procedure.
        '''

        return self.__network


# Constructing our neural network architectures

def make_network(config, sample_shape):
    '''
        We construct an untrained PyTorch network according to
        the architecture specified in our JSON configuration.

        The sample_shape parameter represents the dimensions
        of an individual input sample.

        For example, (16,) corresponds to a tabular sample
        with 16 features, while (1, 224, 224) corresponds
        to a grayscale ultrasound image.
    '''

    kind=config["type"]

    if kind=="logistic":
        # We calculate the total number of input features
        # by multiplying the dimensions of one sample.
        n=1
        for d in sample_shape:
            n=n*d
        return LogisticNet(n)

    if kind=="small_cnn":
        return SmallCNN(in_channels=sample_shape[0])

    if kind=="resnet18":
        return PretrainedResNet18(pretrained=config.get("pretrained",True))

    raise ValueError(f"Unknown network type: {kind}")


# Building our classification models from the configuration

def build_model(config, feature_names=None, checkpoint_path=None):
    '''
        We use this function to construct a classification model
        based on the parameters provided in our JSON configuration.

        For example:
        - {"type": "knn", "k": 5}
        - {"type": "resnet18", "name": "resnet18_aug", "augment": true, ...}

        This approach allows us to introduce new model configurations
        into our experiments without modifying the implementation,
        as required by rule C9.

        We also provide the feature names when working with tabular
        data, since they are needed to identify the Z-score columns.
    '''

    kind=config["type"]

    if kind=="zscore_rule":
        # We identify the positions of the required Z-score columns
        # within our list of selected features.
        indices=[feature_names.index(name) for name in config["columns"]]
        return ZScoreRule(indices,config["threshold"])

    if kind=="knn":
        return KNNClassifier(config["k"])

    # For the remaining models, we use PyTorch networks
    # trained through our common Trainer implementation.
    settings={key:config[key] for key in ["lr","epochs","patience","batch_size"]}
    settings["weight_decay"]=config.get("weight_decay",0.0)
    settings["verbose"]=config.get("verbose",False)

    augment=NoiseBlurAugmentation(**config.get("augment_settings",{})) if config.get("augment",False) else None
    name=config.get("name","logistic regression" if kind=="logistic" else kind)

    return TorchClassifier(name,lambda shape:make_network(config,shape),settings,checkpoint_path,augment)


# Loading our previously trained networks

def load_network(config, checkpoint_path, sample_shape):
    '''
        We reconstruct a previously trained network using
        its saved checkpoint.

        We use this function during our final evaluation
        and interactive demonstration.

        Since the checkpoint already contains the trained weights,
        we do not need to download the pretrained ImageNet weights again.
    '''

    # First, we construct an untrained network with the same
    # architecture as the previously trained model.
    network=make_network({**config,"pretrained":False},sample_shape)

    # We initialize temporary standardisation statistics.
    # Their actual values are restored from the saved checkpoint
    # when we call load_state_dict.
    dummy=Standardiser().fit(torch.zeros((2,)+tuple(sample_shape)))
    wrapped=StandardisedNetwork(dummy,network)

    saved=torch.load(checkpoint_path,map_location="cpu")
    wrapped.load_state_dict(saved["weights"])
    wrapped.eval()

    return wrapped
