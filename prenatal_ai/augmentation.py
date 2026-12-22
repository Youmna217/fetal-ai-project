#Students : Youmna Chalak, Miryam Harajly

# Step 4: Training augmentation is the main idea behind our robustness experiment.
# During training, we randomly apply noise or blur to some images so that the network
# learns relevant patterns rather than relying too much on details affected by noise.
#
# We intentionally exclude contrast degradation from the training process.
# This allows us to evaluate whether the robustness learned during training
# also generalizes to an unseen type of degradation during testing.

import random

import torch

from prenatal_ai.degradations import GaussianBlur


# Our augmentation class

class NoiseBlurAugmentation:
    '''
        We use this class to randomly degrade a portion of each training batch:
        - Some images receive Gaussian noise with a random sigma between 0 and noise_max.
        - Some images receive Gaussian blur with a randomly selected kernel size.
        - The remaining images are kept unchanged.

        We work with batches of shape (N, C, H, W), with pixel values in [0, 1],
        using tensor operations and masks.
    '''

    def __init__(self, probability=0.5, noise_max=0.2, blur_kernels=(3,5,7)):
        '''
            We initialize and store the augmentation parameters.
            The probability determines the proportion of images to degrade,
            equally distributed between noise and blur in expectation.
        '''

        self.__probability=probability
        self.__noise_max=noise_max
        self.__blur_kernels=list(blur_kernels)

    def __call__(self, x):
        '''
            We return the augmented batch without modifying the original input batch.
        '''

        n=x.shape[0]

        # First, we generate one random number per image to determine
        # whether we apply noise, blur, or keep the image unchanged.
        r=torch.rand(n,device=x.device)                                   # (N,)
        noiseMask=r<self.__probability/2                                  # (N,) bool
        blurMask=(r>=self.__probability/2)&(r<self.__probability)         # (N,) bool

        # For Gaussian noise, we generate a random sigma for each image
        # and use broadcasting to apply it across the image dimensions.
        sigma=torch.rand(n,1,1,1,device=x.device)*self.__noise_max       # (N, 1, 1, 1)
        noisy=(x+sigma*torch.randn_like(x)).clamp(0.0,1.0)                # (N, C, H, W)
        out=torch.where(noiseMask[:,None,None,None],noisy,x)

        # For Gaussian blur, we randomly select one kernel size
        # and apply it to the selected images in the current batch.
        if blurMask.any():
            kernel=random.choice(self.__blur_kernels)
            out=out.clone()
            out[blurMask]=GaussianBlur(kernel)(out[blurMask])

        return out

    def describe(self):
        '''
            We return the augmentation parameters so that we can
            include them in our experiment results file.
        '''

        return {"probability":self.__probability,"noise_max":self.__noise_max,
                "blur_kernels":self.__blur_kernels[:]}