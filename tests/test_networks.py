# Authors : Youmna Chalak, Miryam Harajly
# Tests for the CNNs, the augmentation and the normalisation inside the network.

import torch

from prenatal_ai.augmentation import NoiseBlurAugmentation
from prenatal_ai.models import build_model
from prenatal_ai.networks import PretrainedResNet18, SmallCNN


def test_small_cnn_output_shape():
    net=SmallCNN()
    out=net(torch.rand(4,1,64,64))
    assert out.shape==(4,)


def test_resnet_final_layer_replaced_and_gray_input():
    net=PretrainedResNet18(pretrained=False)          #no download in the tests
    assert net.backbone.fc[1].out_features==1         #1 logit instead of 1000 ImageNet classes
    out=net(torch.rand(2,1,64,64))                    #gray images are accepted
    assert out.shape==(2,)


def test_augmentation_keeps_shape_and_range():
    torch.manual_seed(0)
    x=torch.rand(16,1,32,32)
    out=NoiseBlurAugmentation(probability=1.0)(x)
    assert out.shape==x.shape
    assert out.min()>=0 and out.max()<=1
    assert not torch.equal(out,x)                     #with probability 1 every image changes


def test_augmentation_probability_zero_changes_nothing():
    x=torch.rand(8,1,16,16)
    assert torch.equal(NoiseBlurAugmentation(probability=0.0)(x),x)


def test_small_cnn_learns_and_checkpoint_has_its_normalisation(tmp_path):
    torch.manual_seed(0)
    #Toy task: bright images (class 1) vs dark images (class 0)
    x=torch.cat([torch.rand(40,1,16,16)*0.4,0.6+torch.rand(40,1,16,16)*0.4])
    y=torch.cat([torch.zeros(40),torch.ones(40)]).long()
    order=torch.randperm(80)
    x,y=x[order],y[order]

    checkpoint=tmp_path/"cnn.pt"
    model=build_model({"type":"small_cnn","name":"toy","augment":True,"lr":0.01,"epochs":8,
                       "patience":8,"batch_size":16},checkpoint_path=str(checkpoint))
    model.fit(x[:60],y[:60],x[60:],y[60:])

    accuracy=((model.predict_proba(x[60:])>=0.5).long()==y[60:]).float().mean().item()
    assert accuracy>=0.9

    #The saved weights contain the training mean and std (needed by the demo)
    saved=torch.load(checkpoint)
    assert "mean" in saved["weights"] and "std" in saved["weights"]
