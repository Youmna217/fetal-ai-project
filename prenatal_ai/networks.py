# Authors : Youmna Chalak, Miryam Harajly

# Step 4 : The image networks. Both are subclasses of nn.Module and return one logit per image.
#          - SmallCNN: our own CNN, written from scratch
#          - PretrainedResNet18: ResNet-18 from torchvision, pretrained on ImageNet (DECLARED: we did
#            not train it from zero), with its final layer replaced for our 2 classes

import torch
import torch.nn as nn
import torchvision


#My 1st class

class ConvBlock(nn.Module):
    '''
        ConvBlock class is one block of our CNN: convolution -> batch normalisation -> ReLU -> max pooling.
        The max pooling divides the height and the width by 2.
    '''

    def __init__(self, in_channels, out_channels):
        '''
            Constructor creates the layers of the block.
        '''

        super().__init__()

        self.conv=nn.Conv2d(in_channels,out_channels,kernel_size=3,padding=1)
        self.norm=nn.BatchNorm2d(out_channels)
        self.relu=nn.ReLU()
        self.pool=nn.MaxPool2d(2)

    def forward(self, x):
        '''
            forward method: (N, C_in, H, W) -> (N, C_out, H/2, W/2)
        '''

        return self.pool(self.relu(self.norm(self.conv(x))))


#My 2nd class

class SmallCNN(nn.Module):
    '''
        SmallCNN class is our own CNN: 4 ConvBlocks (16, 32, 64, 128 filters),
        a global average pooling, a dropout and one linear layer that gives the logit.
        For a 224 x 224 image: 224 -> 112 -> 56 -> 28 -> 14, then the average gives one value per filter.
    '''

    def __init__(self, in_channels=1, dropout=0.3):
        '''
            Constructor creates the blocks and the classifier.
            in_channels is 1 because the ultrasound images are gray.
        '''

        super().__init__()

        self.features=nn.Sequential(ConvBlock(in_channels,16),
                                    ConvBlock(16,32),
                                    ConvBlock(32,64),
                                    ConvBlock(64,128))
        self.pool=nn.AdaptiveAvgPool2d(1)                                  #any image size works
        self.dropout=nn.Dropout(dropout)
        self.classifier=nn.Linear(128,1)

    def forward(self, x):
        '''
            forward method: (N, 1, H, W) -> (N,) logits
        '''

        x=self.features(x)                                                # (N, 128, H/16, W/16)
        x=self.pool(x).flatten(start_dim=1)                               # (N, 128)
        x=self.dropout(x)

        return self.classifier(x).squeeze(1)                              # (N,)


#My 3rd class

class PretrainedResNet18(nn.Module):
    '''
        PretrainedResNet18 class uses the ResNet-18 of torchvision, pretrained on ImageNet.
        Two changes:
        1. ImageNet images have 3 colour channels and ours are gray: the gray channel is repeated 3 times.
        2. The final layer (1000 ImageNet classes) is replaced by a new linear layer with 1 output.
    '''

    def __init__(self, pretrained=True, dropout=0.3):
        '''
            Constructor loads ResNet-18 and replaces its final layer.
            pretrained=True downloads the ImageNet weights the first time (about 45 MB).
        '''

        super().__init__()

        weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        self.backbone=torchvision.models.resnet18(weights=weights)

        #I replace the final layer: 512 features -> 1 logit
        nFeatures=self.backbone.fc.in_features
        self.backbone.fc=nn.Sequential(nn.Dropout(dropout),nn.Linear(nFeatures,1))

    def forward(self, x):
        '''
            forward method: (N, 1, H, W) -> (N,) logits
        '''

        if x.shape[1]==1:
            x=x.expand(-1,3,-1,-1)                                        # (N, 3, H, W): gray -> 3 channels

        return self.backbone(x).squeeze(1)                                # (N,)
