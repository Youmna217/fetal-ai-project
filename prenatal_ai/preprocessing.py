# Authors : Youmna Chalak, Miryam Harajly

# Step 3 : Normalisation with broadcasting, using statistics from the TRAINING set only

import torch


#My 1st class

class Standardiser:
    '''
        Standardiser class changes the data so that each feature (or each image channel)
        has mean 0 and standard deviation 1 on the training set.
        The statistics are computed ONCE on the training set, then applied to the other splits:
        this way the validation and test sets never leak into the training.
    '''

    def __init__(self):
        '''
            Constructor prepares empty statistics (they are filled by fit()).
        '''

        self.__mean=None
        self.__std=None
        self.__fill=None          #the training median of each feature, used for missing values

    def fit(self, x):
        '''
            fit method computes the statistics on the training data.
            x is a tensor (N, F) for tables or (N, C, H, W) for images.
            For a table, missing values (NaN) are first replaced by the training median of their column.
        '''

        x=x.float()

        #First i choose the dimensions to average over: every dimension except the feature / channel one
        if x.ndim==2:
            dims=(0,)                                                     # (N, F)    -> one value per feature
        else:
            dims=(0,)+tuple(range(2,x.ndim))                              # (N,C,H,W) -> one value per channel

        #For tables, i compute the median of each column without the NaN values
        if x.ndim==2:
            self.__fill=torch.nanmedian(x,dim=0,keepdim=True).values      # (1, F)
            self.__fill=torch.nan_to_num(self.__fill,nan=0.0)             #a column that is all NaN gets 0
            x=self.__fill_missing(x)

        #Now i compute the mean and the standard deviation (keepdim=True for broadcasting)
        self.__mean=x.mean(dim=dims,keepdim=True)                         # (1, F) or (1, C, 1, 1)
        self.__std=x.std(dim=dims,keepdim=True).clamp(min=1e-6)           #never divide by 0

        return self

    def __fill_missing(self, x):
        '''
            __fill_missing private method replaces NaN by the training median of the column.
            torch.where and broadcasting: (N, F) and (1, F) -> (N, F)
        '''

        return torch.where(torch.isnan(x),self.__fill,x)

    def transform(self, x):
        '''
            transform method applies the TRAINING statistics to any split.
            Broadcasting: (N, F) - (1, F) -> (N, F), and (N, C, H, W) - (1, C, 1, 1) -> (N, C, H, W)
        '''

        assert self.__mean is not None, "Call fit() first"

        x=x.float()

        if x.ndim==2:
            x=self.__fill_missing(x)

        resultR=(x-self.__mean)/self.__std

        return resultR

    def get_mean(self):
        '''
            get_mean method returns a copy of the training mean.
        '''

        return self.__mean.clone()

    def get_std(self):
        '''
            get_std method returns a copy of the training standard deviation.
        '''

        return self.__std.clone()

    def get_fill(self):
        '''
            get_fill method returns a copy of the values used for missing data (None for images).
        '''

        return None if self.__fill is None else self.__fill.clone()
