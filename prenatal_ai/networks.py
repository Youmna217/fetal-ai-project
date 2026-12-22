
# Step 4: Implementation of our image classification networks.
# Both architectures inherit from nn.Module and return one logit per image.
#
# - SmallCNN: our own convolutional neural network, implemented from scratch.
# - PretrainedResNet18: we use the ResNet-18 architecture from torchvision
#   with pretrained ImageNet weights. We explicitly mention that we did
#   not train this architecture from scratch. We adapt its final layer
#   to our binary classification task.

import torch
import torch.nn as nn
import torchvision


# Our convolutional block

class ConvBlock(nn.Module):
    '''
        We define a convolutional block that consists of four operations:
        convolution, batch normalisation, ReLU activation and max pooling.

        We use max pooling to reduce the spatial dimensions of the
        feature maps by a factor of two.
    '''

    def __init__(self, in_channels, out_channels):
        '''
            We initialize the layers of our convolutional block
            according to the number of input and output channels.
        '''

        super().__init__()

        self.conv=nn.Conv2d(in_channels,out_channels,kernel_size=3,padding=1)
        self.norm=nn.BatchNorm2d(out_channels)
        self.relu=nn.ReLU()
        self.pool=nn.MaxPool2d(2)

    def forward(self, x):
        '''
            We pass the input through the convolution, normalisation,
            activation and pooling layers.

            Input shape:  (N, C_in, H, W)
            Output shape: (N, C_out, H/2, W/2)
        '''

        return self.pool(self.relu(self.norm(self.conv(x))))


# Our CNN architecture implemented from scratch

class SmallCNN(nn.Module):
    '''
        We design our own CNN using four convolutional blocks
        with 16, 32, 64 and 128 filters, respectively.

        We then apply global average pooling, dropout and a final
        linear layer that produces one logit per image.

        For an input image of size 224 x 224, the spatial dimensions
        progressively decrease as follows:

        224 -> 112 -> 56 -> 28 -> 14

        Finally, global average pooling gives us one value per filter.
    '''

    def __init__(self, in_channels=1, dropout=0.3):
        '''
            We initialize our convolutional blocks, pooling layer,
            dropout layer and final classifier.

            We use one input channel because our ultrasound images
            are grayscale.
        '''

        super().__init__()

        self.features=nn.Sequential(ConvBlock(in_channels,16),
                                    ConvBlock(16,32),
                                    ConvBlock(32,64),
                                    ConvBlock(64,128))
        self.pool=nn.AdaptiveAvgPool2d(1)                                  # We support different input image sizes
        self.dropout=nn.Dropout(dropout)
        self.classifier=nn.Linear(128,1)

    def forward(self, x):
        '''
            We extract features from our input images using the
            convolutional blocks, followed by global average pooling
            and dropout.

            We then pass the extracted features through the final
            linear layer to obtain one logit per image.

            Input shape:  (N, 1, H, W)
            Output shape: (N,)
        '''

        x=self.features(x)                                                # (N, 128, H/16, W/16)
        x=self.pool(x).flatten(start_dim=1)                               # (N, 128)
        x=self.dropout(x)

        return self.classifier(x).squeeze(1)                              # (N,)


# Our pretrained ResNet-18 architecture

class PretrainedResNet18(nn.Module):
    '''
        We use the ResNet-18 architecture available in torchvision,
        with weights pretrained on the ImageNet dataset.

        To adapt this architecture to our ultrasound classification
        task, we introduce two modifications:

        1. Since ImageNet images contain three colour channels and
           our ultrasound images are grayscale, we repeat the grayscale
           channel three times to match the expected input dimensions.

        2. We replace the original classification layer, which predicts
           1000 ImageNet classes, with a new linear layer that produces
           one logit for our binary classification task.
    '''

    def __init__(self, pretrained=True, dropout=0.3):
        '''
            We initialize ResNet-18 and replace its final classification
            layer to adapt it to our task.

            When pretrained=True, the ImageNet weights are downloaded
            during the first execution if they are not already available
            locally. These weights occupy approximately 45 MB.
        '''

        super().__init__()

        weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        self.backbone=torchvision.models.resnet18(weights=weights)

        # We replace the original classification layer with dropout
        # and a linear layer that maps 512 features to one logit.
        nFeatures=self.backbone.fc.in_features
        self.backbone.fc=nn.Sequential(nn.Dropout(dropout),nn.Linear(nFeatures,1))

    def forward(self, x):
        '''
            We adapt our grayscale images to the three-channel input
            expected by ResNet-18 and pass them through the network.

            The network returns one logit per image.

            Input shape:  (N, 1, H, W)
            Output shape: (N,)
        '''

        if x.shape[1]==1:
            x=x.expand(-1,3,-1,-1)                                        # (N, 3, H, W): We expand the grayscale channel to three channels

        return self.backbone(x).squeeze(1)                          # (N,)
