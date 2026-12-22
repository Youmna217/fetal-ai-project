
# Step 3: Standardisation of our data using broadcasting.
# We compute the statistics exclusively from the training set
# to prevent data leakage during validation and testing.

import torch


# Our data standardisation class

class Standardiser:
    '''
        We use this class to standardise our data so that each
        feature or image channel has a mean of 0 and a standard
        deviation of 1 on the training set.

        We compute the statistics once using the training set
        and reuse them for the validation and test sets.

        This ensures that information from the validation and
        test sets does not influence our training procedure.
    '''

    def __init__(self):
        '''
            We initialize the statistics as empty values.
            These values are computed when we call fit().
        '''

        self.__mean=None
        self.__std=None
        self.__fill=None          # We store the training median of each feature to handle missing values

    def fit(self, x):
        '''
            We compute the standardisation statistics using
            exclusively our training data.

            Depending on the dataset, our input tensor has
            one of the following shapes:

            - (N, F) for tabular data.
            - (N, C, H, W) for image data.

            For tabular data, we first replace missing values
            (NaN) with the training median of their corresponding
            feature before computing the mean and standard deviation.
        '''

        x=x.float()

        # We select the dimensions over which we compute our statistics.
        # We preserve the feature dimension for tabular data
        # and the channel dimension for image data.
        if x.ndim==2:
            dims=(0,)                                                     # (N, F)    -> one value per feature
        else:
            dims=(0,)+tuple(range(2,x.ndim))                              # (N,C,H,W) -> one value per channel

        # For tabular data, we compute the median of each feature
        # while ignoring missing values.
        if x.ndim==2:
            self.__fill=torch.nanmedian(x,dim=0,keepdim=True).values      # (1, F)
            self.__fill=torch.nan_to_num(self.__fill,nan=0.0)             # We use zero if an entire column contains NaN
            x=self.__fill_missing(x)

        # We compute the mean and standard deviation of our training data.
        # We use keepdim=True to preserve the dimensions required
        # for broadcasting during standardisation.
        self.__mean=x.mean(dim=dims,keepdim=True)                         # (1, F) or (1, C, 1, 1)
        self.__std=x.std(dim=dims,keepdim=True).clamp(min=1e-6)           # We prevent division by zero

        return self

    def __fill_missing(self, x):
        '''
            We replace missing values with the corresponding
            feature medians computed from our training set.

            We use torch.where and broadcasting to perform
            this operation without explicit loops.

            Broadcasting: (N, F) and (1, F) -> (N, F)
        '''

        return torch.where(torch.isnan(x),self.__fill,x)

    def transform(self, x):
        '''
            We standardise the input data using the statistics
            previously computed from our training set.

            We apply the same transformation to our training,
            validation and test sets without recomputing
            the mean or standard deviation.

            We use broadcasting to perform the transformation:

            - Tabular data:
              (N, F) - (1, F) -> (N, F)

            - Image data:
              (N, C, H, W) - (1, C, 1, 1) -> (N, C, H, W)
        '''

        assert self.__mean is not None, "Call fit() first"

        x=x.float()

        if x.ndim==2:
            x=self.__fill_missing(x)

        resultR=(x-self.__mean)/self.__std

        return resultR

    def get_mean(self):
        '''
            We return a copy of the mean computed from
            our training set.
        '''

        return self.__mean.clone()

    def get_std(self):
        '''
            We return a copy of the standard deviation
            computed from our training set.
        '''

        return self.__std.clone()

    def get_fill(self):
        '''
            We return a copy of the training medians used
            to replace missing values in our tabular data.

            For image data, we return None since this missing
            value replacement procedure is not applied.
        '''

        return None if self.__fill is None else self.__fill.clone()