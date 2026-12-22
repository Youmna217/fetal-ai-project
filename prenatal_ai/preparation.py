
# Step 1: Our complete data preparation pipeline.
# We manage the preparation of both datasets through JSON configuration
# files to ensure consistency and reproducibility across our experiments.

import json
import os

from prenatal_ai.nipt_data import NIPTTable, download_nipt_csv
from prenatal_ai.nipt_plots import NIPTExplorer
from prenatal_ai.splitting import PatientSplitter
from prenatal_ai.ultrasound_data import UltrasoundCatalog, UltrasoundImages
from prenatal_ai.ultrasound_plots import UltrasoundExplorer


# Our NIPT data preparation class

class NIPTPreparation:
    '''
        We use this class to manage the complete preparation
        of our NIPT dataset based on a configuration dictionary.

        Our preparation pipeline consists of the following steps:

        1. Download the dataset.
        2. Load and clean the data.
        3. Select the records corresponding to female fetuses.
        4. Generate descriptive statistics.
        5. Perform a patient-level split.
        6. Generate exploratory plots for our datasheet.
    '''

    def __init__(self, config):
        '''
            We store a copy of the configuration dictionary,
            which we retrieve from configs/nipt_data.json.
        '''

        self.__config=dict(config)

    def run(self):
        '''
            We execute our complete NIPT data preparation pipeline
            and return a dictionary summarising the dataset,
            the generated splits and the exploratory plots.
        '''

        config=self.__config

        # First, we download the dataset if it is not already available locally.
        csvPath=download_nipt_csv(config["csv_path"],config["url"])

        # We load the dataset and select the records corresponding
        # to female fetuses, since trisomy labels are available
        # only for these records in our dataset.
        table=NIPTTable(csvPath,config["encoding"]).load()
        females=table.female_only()

        summary={"all_records":table.summary()["records"],
                 "female":females.summary()}

        # We perform a patient-level split to prevent records
        # belonging to the same patient from appearing in different sets.
        splitter=PatientSplitter(config["ratios"],config["seed"])
        splits=splitter.split(females.get_patient_ids(),females.get_labels().tolist())

        # We calculate the total number of records and the number
        # of positive cases in each dataset split.
        labels=females.get_labels()
        summary["splits"]={}

        for name in splits:
            idx=splits[name]
            summary["splits"][name]={"records":len(idx),
                                     "positives":int(labels[idx].sum())}

        # We save our dataset splits to ensure that all our experiments
        # use the same training, validation and test records.
        os.makedirs(config["out_folder"],exist_ok=True)

        with open(os.path.join(config["out_folder"],"nipt_split.json"),"w") as f:
            json.dump(splits,f)

        with open(os.path.join(config["out_folder"],"nipt_summary.json"),"w",encoding="utf-8") as f:
            json.dump(summary,f,indent=2,ensure_ascii=False)

        # Finally, we generate the exploratory plots for our datasheet.
        explorer=NIPTExplorer(females,os.path.join(config["out_folder"],"plots"))
        summary["plots"]=explorer.plot_all()

        return summary


# Our ultrasound data preparation class

class UltrasoundPreparation:
    '''
        We use this class to manage the complete preparation
        of our ultrasound dataset based on a configuration dictionary.

        Our preparation pipeline consists of the following steps:

        1. Identify the images available in the dataset folders.
        2. Identify duplicate images.
        3. Remove duplicates and images shared with the test sets
           from our training pool to prevent data leakage.
        4. Load the images as PyTorch tensors and use a cache
           to reduce loading time during subsequent executions.
        5. Divide the training pool into training and validation sets.
        6. Generate exploratory plots for our datasheet.
    '''

    def __init__(self, config):
        '''
            We store a copy of the configuration dictionary,
            which we retrieve from configs/ultrasound_data.json.
        '''

        self.__config=dict(config)

    def run(self):
        '''
            We execute our complete ultrasound data preparation
            pipeline and return a dictionary summarising the dataset,
            the training pool, the generated splits and the plots.
        '''

        config=self.__config

        # First, we scan all the specified dataset folders
        # to identify the available ultrasound images.
        catalog=UltrasoundCatalog(config["root"],config["sources"]).scan()
        summary=catalog.summary()

        # We remove duplicates and images that also appear in
        # the test sets from our training pool to prevent data leakage.
        # We record the number of images before and after this operation.
        trainPool=catalog.remove_leaks(config["train_sources"],config["test_sources"])
        before=len(catalog.get_records(config["train_sources"]))
        summary["train_pool"]={"images_before":before,
                               "images_after_removing_duplicates_and_leaks":len(trainPool)}

        # We load the images in our training pool into a single tensor.
        # We use a cache to reduce the loading time when running
        # our subsequent experiments.
        print("Loading the training images...")
        images=UltrasoundImages(trainPool,config["image_size"],config["cache_path"]).load()

        x=images.get_images()
        summary["train_pool"]["tensor_shape"]=list(x.shape)
        summary["train_pool"]["tensor_dtype"]=str(x.dtype)

        # We divide our training pool into training and validation sets
        # using image identifiers rather than patient identifiers,
        # since patient identifiers are not available in this dataset.
        splitter=PatientSplitter(config["ratios"],config["seed"])
        splits=splitter.split(images.get_image_ids(),images.get_labels().tolist())

        # We calculate the total number of images and the number
        # of standard ultrasound views in each split.
        labels=images.get_labels()
        summary["splits"]={}

        for name in splits:
            idx=splits[name]
            summary["splits"][name]={"images":len(idx),
                                     "standard":int(labels[idx].sum())}

        # We save our dataset splits and summary statistics
        # to maintain consistency across our experiments.
        os.makedirs(config["out_folder"],exist_ok=True)

        with open(os.path.join(config["out_folder"],"ultrasound_split.json"),"w") as f:
            json.dump({name:[images.get_image_ids()[i] for i in idx] for name,idx in splits.items()},f)

        with open(os.path.join(config["out_folder"],"ultrasound_summary.json"),"w") as f:
            json.dump(summary,f,indent=2)

        # Finally, we generate the exploratory ultrasound plots
        # that we include in our datasheet.
        explorer=UltrasoundExplorer(summary,images,os.path.join(config["out_folder"],"plots"))
        summary["plots"]=explorer.plot_all()

        return summary
