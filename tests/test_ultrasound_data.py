# Authors : Youmna Chalak, Miryam Harajly
# Tests for the ultrasound import, on a small FAKE folder with the same structure as the real one:
# Set1 has only Standard, images of different sizes, PNG and JPG, one image copied in a test set.

import os
import shutil

import torch
from torchvision.io import write_jpeg, write_png

from prenatal_ai.preparation import UltrasoundPreparation
from prenatal_ai.ultrasound_data import (UltrasoundCatalog, UltrasoundDataset,
                                         UltrasoundImages, load_square_image)

SOURCES={"set1":"Set1-Training&Validation Sets CNN",
         "set2":"Set2-Training&Validation Sets ANN Scoring system",
         "internal_test":"Internal Test Set",
         "external_test":"External Test Set"}


def make_fake_folder(root):
    '''
        make_fake_folder function creates 4 sources with a few random images.
    '''

    torch.manual_seed(0)
    plan={"set1":{"Standard":6},
          "set2":{"Standard":5,"Non-standard":7},
          "internal_test":{"Standard":2,"Non-standard":2},
          "external_test":{"Standard":2,"Non-standard":2}}
    number=0

    for source in plan:
        for className,count in plan[source].items():
            folder=os.path.join(root,SOURCES[source],className)
            os.makedirs(folder,exist_ok=True)

            for _ in range(count):
                height=40+number%7*5
                width=60+number%5*6
                image=torch.randint(0,256,(3,height,width),dtype=torch.uint8)

                #Half PNG, half JPG, like the real dataset
                if number%2==0:
                    write_png(image,os.path.join(folder,f"{number}.png"))
                else:
                    write_jpeg(image,os.path.join(folder,f"{number}.jpg"))
                number+=1

    #I copy one training image into the internal test set (a leak to detect)
    first=os.path.join(root,SOURCES["set2"],"Non-standard")
    name=sorted(os.listdir(first))[0]
    shutil.copy(os.path.join(first,name),os.path.join(root,SOURCES["internal_test"],"Non-standard","copy_"+name))

    return root


def test_square_image_shape(tmp_path):
    root=make_fake_folder(tmp_path/"us")
    path=os.path.join(root,SOURCES["set1"],"Standard","0.png")
    image,(height,width)=load_square_image(path,32)
    assert image.shape==(1,32,32) and image.dtype==torch.uint8
    assert (height,width)==(40,60)


def test_catalog_counts_and_leak(tmp_path):
    catalog=UltrasoundCatalog(make_fake_folder(tmp_path/"us"),SOURCES).scan()
    summary=catalog.summary()
    assert summary["images"]==27
    assert summary["per_source"]["set1"]=={"standard":6,"non_standard":0}
    assert summary["duplicate_groups"]==1

    #The copied image must leave the training pool
    pool=catalog.remove_leaks(["set1","set2"],["internal_test","external_test"])
    assert len(pool)==17


def test_images_dataset_and_cache(tmp_path):
    catalog=UltrasoundCatalog(make_fake_folder(tmp_path/"us"),SOURCES).scan()
    records=catalog.get_records(["set2"])
    cache=str(tmp_path/"cache"/"c.pt")

    images=UltrasoundImages(records,32,cache).load()
    x=images.get_images()
    assert x.shape==(12,1,32,32) and x.dtype==torch.uint8
    assert os.path.exists(cache)

    #The second load uses the cache and gives the same tensor
    again=UltrasoundImages(records,32,cache).load()
    assert torch.equal(again.get_images(),x)

    dataset=UltrasoundDataset(x,images.get_labels(),[0,1,2],transform=lambda b:b*0.5)
    image,label=dataset[0]
    assert image.shape==(1,32,32) and image.dtype==torch.float32
    assert image.max()<=0.5


def test_whole_preparation(tmp_path):
    root=make_fake_folder(tmp_path/"us")
    config={"task":"ultrasound_data","root":str(root),"sources":SOURCES,
            "train_sources":["set1","set2"],"test_sources":["internal_test","external_test"],
            "image_size":32,"cache_path":str(tmp_path/"cache"/"us.pt"),
            "seed":42,"ratios":{"train":0.8,"val":0.2},"out_folder":str(tmp_path/"results")}
    summary=UltrasoundPreparation(config).run()

    assert summary["train_pool"]["images_after_removing_duplicates_and_leaks"]==17
    assert sum(s["images"] for s in summary["splits"].values())==17
    assert len(summary["plots"])==3
