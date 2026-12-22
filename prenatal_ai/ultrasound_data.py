
# Step 2: Loading and preparing our ultrasound images.
# We use the Dataset for Fetus Framework, available on Mendeley
# under the CC BY 4.0 licence.

import hashlib
import os
import warnings

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
from torchvision.io import ImageReadMode, decode_image


# We assign binary labels according to the class folder names:
# 1 represents a standard view and 0 represents a non-standard view.
CLASS_FOLDERS={"Non-standard":0,"Standard":1}

# We define the image file formats supported by our pipeline.
IMAGE_EXTENSIONS={".png",".jpg",".jpeg",".bmp"}


# Computing file fingerprints to identify duplicates

def file_hash(path):
    '''
        We compute the MD5 fingerprint of a file to identify
        duplicate images in our dataset.

        We use matching fingerprints to detect files that
        contain identical content.
    '''

    # We read the file in blocks to avoid loading large files
    # entirely into memory.
    md5=hashlib.md5()

    with open(path,"rb") as f:
        block=f.read(65536)

        while block:
            md5.update(block)
            block=f.read(65536)

    resultR=md5.hexdigest()

    return resultR


# Loading and resizing our ultrasound images

def load_square_image(path, size):
    '''
        We load an ultrasound image and return it as a uint8
        tensor of shape (1, size, size).

        Since our ultrasound images are grayscale, we use
        a single image channel.

        Before resizing, we apply black padding to obtain
        a square image while preserving its original aspect ratio.
        This allows us to avoid distorting the fetal structures.

        We also return the original height and width of the image
        for our exploratory data analysis.
    '''

    # First, we read the image file as bytes and decode it
    # as a grayscale image.
    data=torch.frombuffer(bytearray(open(path,"rb").read()),dtype=torch.uint8)

    # We suppress the deprecation warning related to the
    # torchvision image reader.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore",DeprecationWarning)
        image=decode_image(data,mode=ImageReadMode.GRAY)                    # (1, H, W) uint8

    height=image.shape[1]
    width=image.shape[2]

    # We apply black padding to the shorter spatial dimension
    # to obtain a square image without stretching its content.
    side=max(height,width)
    padTop=(side-height)//2
    padLeft=(side-width)//2

    square=F.pad(image,(padLeft,side-width-padLeft,padTop,side-height-padTop))   # (1, S, S)

    # We resize our image using tensor operations.
    # We temporarily add a batch dimension and convert the
    # pixel values to floating-point numbers for interpolation.
    x=square.float()[None]                                                  # (1, 1, S, S)
    x=F.interpolate(x,size=(size,size),mode="bilinear",antialias=True,align_corners=False)
    resultR=x[0].round().clamp(0,255).to(torch.uint8)                       # (1, size, size)

    return resultR,(height,width)


# Our ultrasound image catalog

class UltrasoundCatalog:
    '''
        We use this class to identify and organise all ultrasound
        images available in our dataset folders.

        For each image, we store its file path, classification
        label, source folder, unique identifier and MD5 fingerprint.

        We also use a dictionary of fingerprints to identify
        duplicate images and prevent data leakage between our
        training and test sets.
    '''

    def __init__(self, root, sources):
        '''
            We initialize our catalog with the dataset root folder
            and the different sources that we want to explore.

            The root parameter corresponds to the data/ultrasound folder.

            The sources parameter is a dictionary associating
            each shortened source name with its original folder name.

            For example:
            {"set1":"Set1-Training&Validation Sets CNN",
             "internal_test":"Internal Test Set"}.
        '''

        self.__root=root
        self.__sources=dict(sources)

        # We initialize our list of image records as empty
        # until the scan() method is called.
        self.__records=[]

    def scan(self):
        '''
            We explore each source folder and its corresponding
            class folders to create one record per ultrasound image.

            We return self so that we can directly initialize
            and scan our catalog using:

            UltrasoundCatalog(root, sources).scan()
        '''

        records=[]

        # We iterate through all the sources specified
        # in our configuration.
        for source in self.__sources:

            sourceFolder=os.path.join(self.__root,self.__sources[source])
            assert os.path.isdir(sourceFolder), f"Missing folder: {sourceFolder}"

            # We explore the class folders within each source.
            # We allow a class folder to be missing because
            # some sources, such as Set1, contain only standard views.
            for className in CLASS_FOLDERS:

                classFolder=os.path.join(sourceFolder,className)

                if not os.path.isdir(classFolder):
                    continue

                # We sort the file names to maintain a consistent
                # ordering across different computers and executions.
                for name in sorted(os.listdir(classFolder)):

                    extension=os.path.splitext(name)[1].lower()

                    if extension in IMAGE_EXTENSIONS:
                        path=os.path.join(classFolder,name)
                        records.append({"path":path,
                                        "label":CLASS_FOLDERS[className],
                                        "source":source,
                                        "image_id":f"{source}/{className}/{name}",
                                        "hash":file_hash(path)})

        self.__records=records

        return self

    def get_records(self, sources=None):
        '''
            We return a copy of the image records associated
            with the selected dataset sources.

            The sources parameter contains a list of shortened
            source names. If no sources are specified, we return
            all the records in our catalog.
        '''

        resultR=[]

        for r in self.__records:
            if sources is None or r["source"] in sources:
                resultR.append(dict(r))

        return resultR

    def find_duplicates(self):
        '''
            We identify duplicate images by grouping records
            that share the same MD5 fingerprint.

            We return a list of duplicate groups, where each
            group contains the identifiers of the corresponding images.
        '''

        # First, we group the image identifiers according
        # to their fingerprints using a dictionary.
        groups={}

        for r in self.__records:
            groups.setdefault(r["hash"],[]).append(r["image_id"])

        # We retain only the groups containing more than one image.
        resultR=[ids for ids in groups.values() if len(ids)>1]

        return resultR

    def remove_leaks(self, train_sources, test_sources):
        '''
            We remove images from our training pool when their
            fingerprints match those of images in our test sets.

            This step prevents the model from encountering
            identical test images during training, which could
            lead to overly optimistic evaluation results.

            We also remove duplicate copies within our training
            sources by retaining only the first occurrence
            of each fingerprint.
        '''

        # We collect the fingerprints of all test images in a set.
        testHashes=set()

        for r in self.get_records(test_sources):
            testHashes.add(r["hash"])

        # We retain each training image only once and exclude
        # images whose fingerprints are already present in a test set.
        seen=set()
        resultR=[]

        for r in self.get_records(train_sources):
            if r["hash"] in testHashes or r["hash"] in seen:
                continue
            seen.add(r["hash"])
            resultR.append(r)

        return resultR

    def summary(self):
        '''
            We generate descriptive statistics for our ultrasound
            dataset to include in our datasheet.

            We report the total number of images, the number of
            standard and non-standard views in each source,
            and the number of identified duplicate groups.
        '''

        countsNb={}

        for r in self.__records:
            key=r["source"]
            if key not in countsNb:
                countsNb[key]={"standard":0,"non_standard":0}
            if r["label"]==1:
                countsNb[key]["standard"]+=1
            else:
                countsNb[key]["non_standard"]+=1

        resultR={"images":len(self.__records),
                 "per_source":countsNb,
                 "duplicate_groups":len(self.find_duplicates())}

        return resultR


# Our ultrasound image loading and caching class

class UltrasoundImages:
    '''
        We use this class to load a collection of ultrasound
        images into a single uint8 PyTorch tensor of shape
        (N, 1, size, size).

        Since loading and resizing approximately 1,700 images
        can be time-consuming, we save the processed tensors
        in a cache file.

        This allows us to reuse the prepared images during
        subsequent experiments without repeating the entire
        loading and resizing procedure.
    '''

    def __init__(self, records, size, cache_path=None):
        '''
            We initialize our image loader with the image records,
            the target image size and an optional cache file path.

            The records parameter contains the image information
            retrieved from our UltrasoundCatalog.

            The size parameter specifies the spatial dimensions
            of our square images, for example 224 for ResNet.

            The cache_path parameter specifies the .pt file
            where we store our processed data. If it is None,
            we do not use a cache.
        '''

        self.__records=[dict(r) for r in records]
        self.__size=size
        self.__cache_path=cache_path

        self.__images=None              # (N, 1, size, size) uint8
        self.__labels=None              # (N,) int64
        self.__original_sizes=[]        # We store the original (height, width) of each image

    def load(self):
        '''
            We load all the ultrasound images and their labels.

            When a matching cache is available, we retrieve
            the previously processed tensors instead of
            loading and resizing every image again.

            We return self after completing the loading procedure.
        '''

        ids=[r["image_id"] for r in self.__records]

        # We first check whether a cache file is available.
        # We reuse it only when its image identifiers and
        # target image size match our current configuration.
        if self.__cache_path is not None and os.path.exists(self.__cache_path):
            cache=torch.load(self.__cache_path)

            if cache["image_ids"]==ids and cache["size"]==self.__size:
                self.__images=cache["images"]
                self.__labels=cache["labels"]
                self.__original_sizes=cache["original_sizes"]
                return self

        # If we cannot reuse the cache, we load and resize
        # each ultrasound image individually.
        images=[]
        sizes=[]

        for i,r in enumerate(self.__records):
            image,originalSize=load_square_image(r["path"],self.__size)
            images.append(image)
            sizes.append(originalSize)

            if (i+1)%200==0:
                print(f"  {i+1}/{len(self.__records)} images loaded")

        self.__images=torch.stack(images)                                        # (N, 1, size, size)
        self.__labels=torch.tensor([r["label"] for r in self.__records],dtype=torch.int64)   # (N,)
        self.__original_sizes=sizes

        # We save the processed images, labels, identifiers
        # and original dimensions for our subsequent experiments.
        if self.__cache_path is not None:
            os.makedirs(os.path.dirname(self.__cache_path) or ".",exist_ok=True)
            torch.save({"image_ids":ids,"size":self.__size,"images":self.__images,
                        "labels":self.__labels,"original_sizes":sizes},self.__cache_path)

        return self

    def __check_loaded(self):
        '''
            We verify that our images have been loaded before
            allowing access to the corresponding tensors.
        '''

        assert self.__images is not None, "Call load() first"

    def get_images(self):
        '''
            We return a copy of our ultrasound image tensor
            with shape (N, 1, size, size) and data type uint8.
        '''

        self.__check_loaded()

        return self.__images.clone()

    def get_labels(self):
        '''
            We return a copy of our classification labels
            as a tensor of shape (N,) and data type int64.
        '''

        self.__check_loaded()

        return self.__labels.clone()

    def get_image_ids(self):
        '''
            We return the list of unique image identifiers,
            with one identifier corresponding to each image.
        '''

        return [r["image_id"] for r in self.__records]

    def get_original_sizes(self):
        '''
            We return a copy of the original image dimensions
            before applying padding and resizing.

            Each element contains the original height and width
            of the corresponding ultrasound image.
        '''

        return self.__original_sizes[:]


# Our custom PyTorch dataset for ultrasound images

class UltrasoundDataset(Dataset):
    '''
        We implement our own PyTorch Dataset to manage the
        ultrasound images belonging to a particular dataset split.

        We convert the original uint8 pixel values into
        floating-point values within the interval [0, 1].

        We also support an optional transformation function,
        which allows us to apply data augmentation during
        training or image degradations during our robustness tests.
    '''

    def __init__(self, images, labels, indices, transform=None):
        '''
            We initialize our dataset using only the images
            and labels belonging to the selected split.

            The images parameter is a uint8 tensor of
            shape (N, 1, H, W).

            The labels parameter is a tensor of shape (N,).

            The indices parameter contains the positions of
            the images assigned to this dataset split.

            The transform parameter specifies an optional
            transformation applied to each retrieved image.
        '''

        assert images.ndim==4, f"images must be (N, C, H, W), got {tuple(images.shape)}"
        assert labels.shape==(images.shape[0],), "One label per image"

        idx=torch.tensor(indices,dtype=torch.int64)

        self.__images=images[idx].clone()                                       # (n, 1, H, W) uint8
        self.__labels=labels[idx].clone()                                       # (n,)
        self.__transform=transform

    def __len__(self):
        '''
            We return the total number of ultrasound images
            belonging to the selected dataset split.
        '''

        return self.__labels.shape[0]

    def __getitem__(self, i):
        '''
            We retrieve the ultrasound image at index i
            and its corresponding classification label.

            We convert the image into float32 values within
            the interval [0, 1] and apply the optional
            transformation when provided.
        '''

        image=self.__images[i].float()/255.0                                   # (1, H, W)

        if self.__transform is not None:
            # Our degradation functions operate on batches
            # of shape (N, C, H, W).
            # We temporarily add a batch dimension before
            # applying the transformation and remove it afterwards.
            image=self.__transform(image[None])[0]                             # (1, H, W)

        return image,self.__labels[i]

    def get_labels(self):
        '''
            We return a copy of all classification labels
            belonging to the selected dataset split.
        '''

        return self.__labels.clone()
