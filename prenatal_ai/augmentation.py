# Authors : Youmna Chalak, Miryam Harajly

# Step 4 : Training augmentation = our twist. During training, some images are randomly degraded
#          with noise or blur, so the network learns the real patterns and not the small details
#          that noise destroys.
#          Contrast is NOT used here on purpose: at test time, low contrast is a degradation the
#          network has never seen, which shows whether the robustness also works on unseen changes.

import random

import torch

from prenatal_ai.degradations import GaussianBlur


#My 1st class

class NoiseBlurAugmentation:
    '''
        NoiseBlurAugmentation class degrades a random part of each training batch:
        - some images get Gaussian noise with a random sigma between 0 and noise_max
        - some images get a Gaussian blur with a random kernel size
        - the others stay clean
        It works on a batch (N, C, H, W) of values in [0, 1], with tensor operations and masks.
    '''

    def __init__(self, probability=0.5, noise_max=0.2, blur_kernels=(3,5,7)):
        '''
            Constructor saves the settings.
            probability is the share of images that get a degradation (half noise, half blur).
        '''

        self.__probability=probability
        self.__noise_max=noise_max
        self.__blur_kernels=list(blur_kernels)

    def __call__(self, x):
        '''
            __call__ method returns the augmented batch (the input batch is not changed).
        '''

        n=x.shape[0]

        #First i choose what happens to each image with one random number per image
        r=torch.rand(n,device=x.device)                                   # (N,)
        noiseMask=r<self.__probability/2                                  # (N,) bool
        blurMask=(r>=self.__probability/2)&(r<self.__probability)         # (N,) bool

        #Noise: one random sigma per image, applied with broadcasting
        sigma=torch.rand(n,1,1,1,device=x.device)*self.__noise_max       # (N, 1, 1, 1)
        noisy=(x+sigma*torch.randn_like(x)).clamp(0.0,1.0)                # (N, C, H, W)
        out=torch.where(noiseMask[:,None,None,None],noisy,x)

        #Blur: one random kernel size for the blurred images of this batch
        if blurMask.any():
            kernel=random.choice(self.__blur_kernels)
            out=out.clone()
            out[blurMask]=GaussianBlur(kernel)(out[blurMask])

        return out

    def describe(self):
        '''
            describe method returns the settings (for the results file).
        '''

        return {"probability":self.__probability,"noise_max":self.__noise_max,
                "blur_kernels":self.__blur_kernels[:]}
