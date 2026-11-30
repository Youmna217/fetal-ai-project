# Authors : Youmna Chalak, Miryam Harajly
# Written with the help of a generative AI assistant (declared in the README)

# Step 1 : The whole data preparation, driven by a JSON configuration file

import json
import os

from prenatal_ai.nipt_data import NIPTTable, download_nipt_csv
from prenatal_ai.nipt_plots import NIPTExplorer
from prenatal_ai.splitting import PatientSplitter
from prenatal_ai.ultrasound_data import UltrasoundCatalog, UltrasoundImages
from prenatal_ai.ultrasound_plots import UltrasoundExplorer


#My 1st class

class NIPTPreparation:
    '''
        NIPTPreparation class runs step 1 from a configuration dictionary:
        download -> load -> keep female fetuses -> summary -> patient-level split -> plots.
    '''

    def __init__(self, config):
        '''
            Constructor saves a copy of the configuration (read from configs/nipt_data.json).
        '''

        self.__config=dict(config)

    def run(self):
        '''
            run method does all the preparation and returns the summary dictionary.
        '''

        config=self.__config

        #First i download the file if it is missing
        csvPath=download_nipt_csv(config["csv_path"],config["url"])

        #Now i load the table and keep the female fetuses (trisomy labels exist only for them)
        table=NIPTTable(csvPath,config["encoding"]).load()
        females=table.female_only()

        summary={"all_records":table.summary()["records"],
                 "female":females.summary()}

        #I split the female records by patient
        splitter=PatientSplitter(config["ratios"],config["seed"])
        splits=splitter.split(females.get_patient_ids(),females.get_labels().tolist())

        #I count the records and the positives in each split
        labels=females.get_labels()
        summary["splits"]={}

        for name in splits:
            idx=splits[name]
            summary["splits"][name]={"records":len(idx),
                                     "positives":int(labels[idx].sum())}

        #Now i save the split, so every experiment uses the SAME split
        os.makedirs(config["out_folder"],exist_ok=True)

        with open(os.path.join(config["out_folder"],"nipt_split.json"),"w") as f:
            json.dump(splits,f)

        with open(os.path.join(config["out_folder"],"nipt_summary.json"),"w",encoding="utf-8") as f:
            json.dump(summary,f,indent=2,ensure_ascii=False)

        #I draw the plots of the data sheet
        explorer=NIPTExplorer(females,os.path.join(config["out_folder"],"plots"))
        summary["plots"]=explorer.plot_all()

        return summary


#My 2nd class

class UltrasoundPreparation:
    '''
        UltrasoundPreparation class runs the ultrasound data step from a configuration dictionary:
        find the images -> check duplicates -> remove test images from the training pool
        -> load the images as tensors (with a cache) -> split train / val -> plots.
    '''

    def __init__(self, config):
        '''
            Constructor saves a copy of the configuration (read from configs/ultrasound_data.json).
        '''

        self.__config=dict(config)

    def run(self):
        '''
            run method does all the preparation and returns the summary dictionary.
        '''

        config=self.__config

        #First i find all the images of all the folders
        catalog=UltrasoundCatalog(config["root"],config["sources"]).scan()
        summary=catalog.summary()

        #Now i keep the training images that are NOT also in a test set
        trainPool=catalog.remove_leaks(config["train_sources"],config["test_sources"])
        before=len(catalog.get_records(config["train_sources"]))
        summary["train_pool"]={"images_before":before,
                               "images_after_removing_duplicates_and_leaks":len(trainPool)}

        #I load the training pool as one tensor (the cache makes the next runs fast)
        print("Loading the training images...")
        images=UltrasoundImages(trainPool,config["image_size"],config["cache_path"]).load()

        x=images.get_images()
        summary["train_pool"]["tensor_shape"]=list(x.shape)
        summary["train_pool"]["tensor_dtype"]=str(x.dtype)

        #I split train / val by image (there is no patient identifier in this dataset)
        splitter=PatientSplitter(config["ratios"],config["seed"])
        splits=splitter.split(images.get_image_ids(),images.get_labels().tolist())

        labels=images.get_labels()
        summary["splits"]={}

        for name in splits:
            idx=splits[name]
            summary["splits"][name]={"images":len(idx),
                                     "standard":int(labels[idx].sum())}

        #Now i save the split and the summary
        os.makedirs(config["out_folder"],exist_ok=True)

        with open(os.path.join(config["out_folder"],"ultrasound_split.json"),"w") as f:
            json.dump({name:[images.get_image_ids()[i] for i in idx] for name,idx in splits.items()},f)

        with open(os.path.join(config["out_folder"],"ultrasound_summary.json"),"w") as f:
            json.dump(summary,f,indent=2)

        #I draw the plots of the data sheet
        explorer=UltrasoundExplorer(summary,images,os.path.join(config["out_folder"],"plots"))
        summary["plots"]=explorer.plot_all()

        return summary
