# Authors: Youmna Chalak, Miryam Harajly

# We test our ultrasound data import and preparation pipeline using
# a small synthetic folder that reproduces the real dataset structure.
#
# We include the particularities of our original dataset:
# - Set1 contains only Standard images.
# - Images have different original dimensions.
# - Both PNG and JPG formats are present.
# - One training image is duplicated in the internal test set
#   to verify our data leakage detection procedure.

import os
import shutil

import torch
from torchvision.io import write_jpeg, write_png

from prenatal_ai.preparation import UltrasoundPreparation
from prenatal_ai.ultrasound_data import (UltrasoundCatalog, UltrasoundDataset,
                                         UltrasoundImages, load_square_image)


# We reproduce the four original source folder names
# used in our ultrasound dataset.

SOURCES={"set1":"Set1-Training&Validation Sets CNN",
         "set2":"Set2-Training&Validation Sets ANN Scoring system",
         "internal_test":"Internal Test Set",
         "external_test":"External Test Set"}


def make_fake_folder(root):
    '''
        We create a synthetic ultrasound dataset containing
        four different sources with randomly generated images.

        We reproduce the folder organisation of our original
        dataset, including its class distribution, different
        image dimensions and supported file formats.

        We also introduce a duplicate image between the training
        and test sets to verify our data leakage detection.
    '''

    # We fix the random seed to make our synthetic dataset reproducible.
    torch.manual_seed(0)

    # We define the number of images belonging to each class
    # within each of our four data sources.
    plan={"set1":{"Standard":6},
          "set2":{"Standard":5,"Non-standard":7},
          "internal_test":{"Standard":2,"Non-standard":2},
          "external_test":{"Standard":2,"Non-standard":2}}
    number=0

    # We create the corresponding source and class folders.
    for source in plan:
        for className,count in plan[source].items():
            folder=os.path.join(root,SOURCES[source],className)
            os.makedirs(folder,exist_ok=True)

            # We generate random images with different heights
            # and widths to test our image resizing procedure.
            for _ in range(count):
                height=40+number%7*5
                width=60+number%5*6
                image=torch.randint(0,256,(3,height,width),dtype=torch.uint8)

                # We alternate between PNG and JPG formats
                # to reproduce the formats found in our real dataset.
                if number%2==0:
                    write_png(image,os.path.join(folder,f"{number}.png"))
                else:
                    write_jpeg(image,os.path.join(folder,f"{number}.jpg"))
                number+=1

    # We deliberately copy one training image into the internal
    # test set to introduce a case of data leakage.
    # We expect our catalog to detect this duplicate and remove
    # the corresponding image from the training pool.
    first=os.path.join(root,SOURCES["set2"],"Non-standard")
    name=sorted(os.listdir(first))[0]
    shutil.copy(os.path.join(first,name),os.path.join(root,SOURCES["internal_test"],"Non-standard","copy_"+name))

    return root


def test_square_image_shape(tmp_path):
    '''
        We verify that our image loading function correctly
        converts an original image into a square grayscale image.

        We also check that the original image dimensions
        are preserved separately for our exploratory analysis.
    '''

    root=make_fake_folder(tmp_path/"us")
    path=os.path.join(root,SOURCES["set1"],"Standard","0.png")
    image,(height,width)=load_square_image(path,32)

    # We expect a single-channel image of size 32 x 32
    # with unsigned 8-bit integer pixel values.
    assert image.shape==(1,32,32) and image.dtype==torch.uint8

    # We verify that the original image dimensions are correctly returned.
    assert (height,width)==(40,60)


def test_catalog_counts_and_leak(tmp_path):
    '''
        We verify that our UltrasoundCatalog correctly scans
        the dataset and identifies its images and class distribution.

        We also test our duplicate detection and data leakage
        removal procedures using the deliberately copied image.
    '''

    catalog=UltrasoundCatalog(make_fake_folder(tmp_path/"us"),SOURCES).scan()
    summary=catalog.summary()

    # We expect 27 images in total, including the duplicated image.
    assert summary["images"]==27

    # We verify that Set1 contains six Standard images
    # and no Non-standard images.
    assert summary["per_source"]["set1"]=={"standard":6,"non_standard":0}

    # We check that our catalog identifies one duplicate group.
    assert summary["duplicate_groups"]==1

    # We remove images from the training pool when their duplicates
    # are present in the test sets to prevent data leakage.
    pool=catalog.remove_leaks(["set1","set2"],["internal_test","external_test"])

    # We expect 17 training images after removing the leaked image.
    assert len(pool)==17


def test_images_dataset_and_cache(tmp_path):
    '''
        We test our image loading, caching and dataset
        construction procedures.

        We verify that our images are correctly resized and
        stored as tensors with the expected dimensions and data type.

        We also check that loading images from the cache produces
        the same results as loading them for the first time.

        Finally, we verify that our custom dataset correctly
        applies the specified transformation to individual images.
    '''

    catalog=UltrasoundCatalog(make_fake_folder(tmp_path/"us"),SOURCES).scan()

    # We select the records belonging to our second training source
    # and define the location of our temporary cache file.
    records=catalog.get_records(["set2"])
    cache=str(tmp_path/"cache"/"c.pt")

    # We load our images and retrieve the resulting tensor.
    images=UltrasoundImages(records,32,cache).load()
    x=images.get_images()

    # We expect 12 grayscale images of size 32 x 32.
    assert x.shape==(12,1,32,32) and x.dtype==torch.uint8

    # We verify that our cache file has been successfully created.
    assert os.path.exists(cache)

    # We load the same images a second time using our cache.
    # We expect the resulting tensor to be identical to the
    # tensor obtained during the first loading procedure.
    again=UltrasoundImages(records,32,cache).load()
    assert torch.equal(again.get_images(),x)

    # We construct a small dataset containing three selected images.
    # We apply a simple transformation that reduces pixel intensities
    # by a factor of 0.5 to verify our transformation mechanism.
    dataset=UltrasoundDataset(x,images.get_labels(),[0,1,2],transform=lambda b:b*0.5)
    image,label=dataset[0]

    # We verify that our dataset returns a grayscale image
    # with the expected dimensions and floating-point data type.
    assert image.shape==(1,32,32) and image.dtype==torch.float32

    # We check that the transformation has been correctly applied
    # and that the maximum pixel intensity does not exceed 0.5.
    assert image.max()<=0.5


def test_whole_preparation(tmp_path):
    '''
        We test our complete ultrasound data preparation pipeline
        using the synthetic dataset.

        We verify that our pipeline correctly scans the images,
        removes duplicates and data leakage, constructs the
        training and validation splits and generates the
        expected exploratory visualisations.

        This integration test allows us to verify that all
        components of our ultrasound preparation pipeline
        work together as expected.
    '''

    # We generate our synthetic ultrasound dataset.
    root=make_fake_folder(tmp_path/"us")

    # We define our preparation configuration, including
    # the training and test sources, image size, cache location,
    # random seed and dataset splitting ratios.
    config={"task":"ultrasound_data","root":str(root),"sources":SOURCES,
            "train_sources":["set1","set2"],"test_sources":["internal_test","external_test"],
            "image_size":32,"cache_path":str(tmp_path/"cache"/"us.pt"),
            "seed":42,"ratios":{"train":0.8,"val":0.2},"out_folder":str(tmp_path/"results")}

    # We execute our complete preparation pipeline
    # and retrieve the corresponding summary.
    summary=UltrasoundPreparation(config).run()

    # We verify that our training pool contains exactly 17 images
    # after removing duplicates and potential data leakage.
    assert summary["train_pool"]["images_after_removing_duplicates_and_leaks"]==17

    # We check that all remaining training pool images
    # are accounted for across our training and validation splits.
    assert sum(s["images"] for s in summary["splits"].values())==17

    # Finally, we verify that our preparation pipeline generates
    # all three expected exploratory data visualisations.
    assert len(summary["plots"])==3