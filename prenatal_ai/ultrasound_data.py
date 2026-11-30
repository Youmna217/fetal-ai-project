# Authors : Youmna Chalak, Miryam Harajly
# E-mails : youmna.chalak@net.usj.edu.lb , miryam.harajly@net.usj.edu.lb
# Written with the help of a generative AI assistant (declared in the README)

# Step 2 : Importing the ultrasound images (Dataset for Fetus Framework, Mendeley, CC BY 4.0)

import hashlib
import os
import warnings

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
from torchvision.io import ImageReadMode, decode_image


#The folder name is the label: 1 = standard view, 0 = non-standard view
CLASS_FOLDERS={"Non-standard":0,"Standard":1}

#The image types we accept
IMAGE_EXTENSIONS={".png",".jpg",".jpeg",".bmp"}


#My 1st function

def file_hash(path):
    '''
        file_hash function returns the MD5 fingerprint of a file.
        Two files with the same fingerprint have exactly the same content (duplicates).
    '''

    #I read the file in blocks so a big file does not fill the memory
    md5=hashlib.md5()

    with open(path,"rb") as f:
        block=f.read(65536)

        while block:
            md5.update(block)
            block=f.read(65536)

    resultR=md5.hexdigest()

    return resultR


#My 2nd function

def load_square_image(path, size):
    '''
        load_square_image function reads one image and returns a uint8 tensor of shape (1, size, size).
        The image is converted to grayscale (ultrasound images are gray).
        It is first padded with black to a square, so the fetus is not stretched, then resized.
        It also returns the original (height, width).
    '''

    #First i read the file as bytes and decode it as a gray image
    data=torch.frombuffer(bytearray(open(path,"rb").read()),dtype=torch.uint8)
    #(torchvision warns that its image reader will move to another library one day: it still works)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore",DeprecationWarning)
        image=decode_image(data,mode=ImageReadMode.GRAY)                    # (1, H, W) uint8

    height=image.shape[1]
    width=image.shape[2]

    #Now i pad the short side with black pixels to get a square
    side=max(height,width)
    padTop=(side-height)//2
    padLeft=(side-width)//2

    square=F.pad(image,(padLeft,side-width-padLeft,padTop,side-height-padTop))   # (1, S, S)

    #I resize with a tensor operation (interpolate needs a batch and float values)
    x=square.float()[None]                                                  # (1, 1, S, S)
    x=F.interpolate(x,size=(size,size),mode="bilinear",antialias=True,align_corners=False)
    resultR=x[0].round().clamp(0,255).to(torch.uint8)                       # (1, size, size)

    return resultR,(height,width)


#My 1st class

class UltrasoundCatalog:
    '''
        UltrasoundCatalog class finds all the images in the dataset folders and remembers
        their path, their label and the folder they come from (source).
        It also finds duplicated files with a dictionary of fingerprints.
    '''

    def __init__(self, root, sources):
        '''
            Constructor saves the dataset folder and the sources to read.
            root is the folder data/ultrasound.
            sources is a dictionary: short name -> folder name,
            for example {"set1":"Set1-Training&Validation Sets CNN", "internal_test":"Internal Test Set"}.
        '''

        self.__root=root
        self.__sources=dict(sources)

        #The list of images is empty until scan() is called
        self.__records=[]

    def scan(self):
        '''
            scan method visits every source folder and every class folder and saves one record per image.
            It returns self, so i can write UltrasoundCatalog(root, sources).scan()
        '''

        records=[]

        #I want to visit each source folder
        for source in self.__sources:

            sourceFolder=os.path.join(self.__root,self.__sources[source])
            assert os.path.isdir(sourceFolder), f"Missing folder: {sourceFolder}"

            #Now i visit each class folder inside it (a missing class is allowed: Set1 has only Standard)
            for className in CLASS_FOLDERS:

                classFolder=os.path.join(sourceFolder,className)

                if not os.path.isdir(classFolder):
                    continue

                #I sort the names so the order is the same on every computer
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
            get_records method returns a copy of the records, only for the chosen sources.
            sources is a list of short names, or None for all of them.
        '''

        resultR=[]

        for r in self.__records:
            if sources is None or r["source"] in sources:
                resultR.append(dict(r))

        return resultR

    def find_duplicates(self):
        '''
            find_duplicates method groups the images that have exactly the same content.
            It returns a list of groups, each group is a list of image_id.
        '''

        #First i group the images by fingerprint with a dictionary
        groups={}

        for r in self.__records:
            groups.setdefault(r["hash"],[]).append(r["image_id"])

        #Now i keep only the fingerprints that appear more than once
        resultR=[ids for ids in groups.values() if len(ids)>1]

        return resultR

    def remove_leaks(self, train_sources, test_sources):
        '''
            remove_leaks method returns the training records WITHOUT the images that also appear
            in a test set (same file content). Otherwise the model would see test images while training.
            It also removes repeated copies inside the training sources (keeps the first one).
        '''

        #First i collect the fingerprints of all the test images in a set
        testHashes=set()

        for r in self.get_records(test_sources):
            testHashes.add(r["hash"])

        #Now i keep each training image once, and only if it is not in a test set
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
            summary method returns the number of images of each class in each source (for the data sheet).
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


#My 2nd class

class UltrasoundImages:
    '''
        UltrasoundImages class loads a list of records into ONE uint8 tensor of shape (N, 1, size, size).
        Loading 1,700 images takes time, so the tensor is saved in a cache file and reused next time.
    '''

    def __init__(self, records, size, cache_path=None):
        '''
            Constructor saves the records, the image size and the cache file.
            records comes from UltrasoundCatalog.
            size is the side of the square images (for example 224 for ResNet).
            cache_path is a .pt file, or None for no cache.
        '''

        self.__records=[dict(r) for r in records]
        self.__size=size
        self.__cache_path=cache_path

        self.__images=None              # (N, 1, size, size) uint8
        self.__labels=None              # (N,) int64
        self.__original_sizes=[]        # list of (height, width)

    def load(self):
        '''
            load method reads all the images (or the cache) and returns self.
        '''

        ids=[r["image_id"] for r in self.__records]

        #First i try the cache: it is valid only if it contains the same images with the same size
        if self.__cache_path is not None and os.path.exists(self.__cache_path):
            cache=torch.load(self.__cache_path)

            if cache["image_ids"]==ids and cache["size"]==self.__size:
                self.__images=cache["images"]
                self.__labels=cache["labels"]
                self.__original_sizes=cache["original_sizes"]
                return self

        #Now i read every image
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

        #I save the cache for next time
        if self.__cache_path is not None:
            os.makedirs(os.path.dirname(self.__cache_path) or ".",exist_ok=True)
            torch.save({"image_ids":ids,"size":self.__size,"images":self.__images,
                        "labels":self.__labels,"original_sizes":sizes},self.__cache_path)

        return self

    def __check_loaded(self):
        '''
            __check_loaded private method stops the program if load() was not called.
        '''

        assert self.__images is not None, "Call load() first"

    def get_images(self):
        '''
            get_images method returns a copy of the images, shape (N, 1, size, size), dtype uint8.
        '''

        self.__check_loaded()

        return self.__images.clone()

    def get_labels(self):
        '''
            get_labels method returns a copy of the labels, shape (N,), dtype int64.
        '''

        self.__check_loaded()

        return self.__labels.clone()

    def get_image_ids(self):
        '''
            get_image_ids method returns the list of image names, one per image.
        '''

        return [r["image_id"] for r in self.__records]

    def get_original_sizes(self):
        '''
            get_original_sizes method returns a copy of the list of (height, width) before resizing.
        '''

        return self.__original_sizes[:]


#My 3rd class

class UltrasoundDataset(Dataset):
    '''
        UltrasoundDataset class is our own PyTorch Dataset for the images of one split.
        It converts the uint8 images to float values in [0, 1] and can apply a transform
        (an augmentation during training, or a Degradation during the robustness tests).
    '''

    def __init__(self, images, labels, indices, transform=None):
        '''
            Constructor keeps only the images of one split.
            images is a uint8 tensor of shape (N, 1, H, W).
            labels is a tensor of shape (N,).
            indices contains the positions of the images of this split.
            transform is a function applied to one image (1, H, W), or None.
        '''

        assert images.ndim==4, f"images must be (N, C, H, W), got {tuple(images.shape)}"
        assert labels.shape==(images.shape[0],), "One label per image"

        idx=torch.tensor(indices,dtype=torch.int64)

        self.__images=images[idx].clone()                                       # (n, 1, H, W) uint8
        self.__labels=labels[idx].clone()                                       # (n,)
        self.__transform=transform

    def __len__(self):
        '''
            __len__ method returns the number of images in this split.
        '''

        return self.__labels.shape[0]

    def __getitem__(self, i):
        '''
            __getitem__ method returns image i as float32 in [0, 1] and its label.
        '''

        image=self.__images[i].float()/255.0                                   # (1, H, W)

        if self.__transform is not None:
            #The degradations work on batches (N, C, H, W), so i add and remove the batch dimension
            image=self.__transform(image[None])[0]                             # (1, H, W)

        return image,self.__labels[i]

    def get_labels(self):
        '''
            get_labels method returns a copy of the labels of this split.
        '''

        return self.__labels.clone()
