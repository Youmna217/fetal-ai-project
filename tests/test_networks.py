# We test our CNN architectures, data augmentation methods
# and the normalisation integrated into our neural networks.
# We use synthetic images to verify our implementations
# before training on the real ultrasound dataset.

import torch

from prenatal_ai.augmentation import NoiseBlurAugmentation
from prenatal_ai.models import build_model
from prenatal_ai.networks import PretrainedResNet18, SmallCNN


def test_small_cnn_output_shape():
    '''
        We verify that our SmallCNN produces one output logit
        per input image, as required for binary classification.

        For a batch of four grayscale images, we expect
        an output tensor of shape (4,).
    '''

    net=SmallCNN()
    out=net(torch.rand(4,1,64,64))
    assert out.shape==(4,)


def test_resnet_final_layer_replaced_and_gray_input():
    '''
        We verify that our ResNet18 architecture has been
        correctly adapted to our binary classification problem.

        We check that the final classification layer produces
        one logit instead of the original 1,000 ImageNet outputs.

        We also verify that our network accepts grayscale images.
    '''

    net=PretrainedResNet18(pretrained=False)          # We avoid downloading pretrained weights during testing
    assert net.backbone.fc[1].out_features==1         # We expect one logit for binary classification
    out=net(torch.rand(2,1,64,64))                    # We provide a batch of grayscale images
    assert out.shape==(2,)


def test_augmentation_keeps_shape_and_range():
    '''
        We verify that our augmentation method preserves
        the original tensor dimensions and keeps all pixel
        values within the expected interval [0, 1].

        We also check that the augmentation modifies the
        input tensor when its probability is set to 1.
    '''

    # We fix the random seed to make our test reproducible.
    torch.manual_seed(0)
    x=torch.rand(16,1,32,32)
    out=NoiseBlurAugmentation(probability=1.0)(x)

    assert out.shape==x.shape
    assert out.min()>=0 and out.max()<=1
    assert not torch.equal(out,x)                     # We expect the augmented tensor to differ from the original


def test_augmentation_probability_zero_changes_nothing():
    '''
        We verify that our augmentation method leaves
        the input images unchanged when the augmentation
        probability is set to zero.

        This allows us to check that augmentation can be
        completely disabled when required by our experiments.
    '''

    x=torch.rand(8,1,16,16)
    assert torch.equal(NoiseBlurAugmentation(probability=0.0)(x),x)


def test_small_cnn_learns_and_checkpoint_has_its_normalisation(tmp_path):
    '''
        We test whether our SmallCNN can successfully learn
        a simple synthetic image classification problem.

        We also verify that our saved model checkpoint contains
        the normalisation statistics computed from the training set.

        These statistics are necessary to reproduce the same
        preprocessing procedure during inference in our demo.
    '''

    torch.manual_seed(0)

    # We construct a simple binary classification problem:
    # dark images belong to class 0, while bright images
    # belong to class 1.
    x=torch.cat([torch.rand(40,1,16,16)*0.4,0.6+torch.rand(40,1,16,16)*0.4])
    y=torch.cat([torch.zeros(40),torch.ones(40)]).long()

    # We shuffle our synthetic images and their corresponding
    # labels together to avoid grouping samples by class.
    order=torch.randperm(80)
    x,y=x[order],y[order]

    # We define the checkpoint location and initialize our
    # SmallCNN with data augmentation enabled.
    checkpoint=tmp_path/"cnn.pt"
    model=build_model({"type":"small_cnn","name":"toy","augment":True,"lr":0.01,"epochs":8,
                       "patience":8,"batch_size":16},checkpoint_path=str(checkpoint))

    # We use 60 images for training and 20 images for validation.
    model.fit(x[:60],y[:60],x[60:],y[60:])

    # We evaluate our model using a classification threshold
    # of 0.5 and verify that its accuracy reaches at least 90%.
    accuracy=((model.predict_proba(x[60:])>=0.5).long()==y[60:]).float().mean().item()
    assert accuracy>=0.9

    # We load our saved checkpoint and verify that it contains
    # both the training mean and standard deviation.
    # We need these statistics to apply consistent normalisation
    # when loading our trained model in the interactive demo.
    saved=torch.load(checkpoint)
    assert "mean" in saved["weights"] and "std" in saved["weights"]