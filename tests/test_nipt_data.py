# Authors : Youmna Chalak, Miryam Harajly
# We test our NIPT data import and preparation pipeline using
# a small synthetic CSV file that reproduces the original dataset format.
# We preserve the original column names, including leading spaces,
# the GBK encoding and the duplicated column name to ensure
# that our implementation correctly handles these particularities.

import csv
import json

import torch

from prenatal_ai.nipt_data import (NIPTDataset, NIPTTable, aneuploidy_to_label,
                                   parse_gestational_week)
from prenatal_ai.preparation import NIPTPreparation


# We reproduce the original column names of our NIPT dataset
# to make our synthetic test file representative of the real data.

HEADER=["Proportion of Filtered Reads","Pregnant Woman Code","Age","Height","Weight",
        "Last Menstrual Period","IVF Pregnancy (IVF: In Vitro Fertilization)","Detection Date",
        "Number of Detection Blood Draws","Gestational Week at Detection",
        " Pregnant Woman's BMI (BMI: Body Mass Index)","Number of Raw Reads",
        "Proportion Aligned to Reference Genome","Proportion of Duplicate Reads",
        " Number of Uniquely Aligned Reads"," GC Content","Z-Score of Chromosome 13",
        "Z-Score of Chromosome 18","Z-Score of Chromosome 21"," Z-Score of Chromosome X",
        "Z-Score of Chromosome Y","Concentration of Chromosome Y","Concentration of Chromosome X",
        "GC Content of Chromosome 13"," GC Content of Chromosome 18"," GC Content of Chromosome 21",
        "Proportion of Filtered Reads",
        "Chromosomal Aneuploidy (e.g., T13, T18, T21 represent trisomy 13, 18, 21 respectively)",
        " Number of Pregnancies","Number of Deliveries"," Fetal Health Status (Yes/No)",
        " Fetal Type (e.g., Male Fetus)"]


def make_fake_csv(path):
    '''
        We generate a synthetic CSV file containing 30 NIPT records
        to test our data import and preparation procedures.

        Our synthetic dataset contains 10 records associated with
        male fetuses and 20 records associated with female fetuses.

        We include two records per patient and four positive
        trisomy records corresponding to two patients.

        This allows us to test our filtering, patient grouping
        and classification label extraction procedures using
        a dataset with known characteristics.
    '''

    rows=[]

    for i in range(30):
        female=i>=10
        patient=f"B{i//2:03d}"                       # We generate two records per patient
        sick=female and i>=26                         # We assign the last four records to two positive patients
        aneuploidy="T21" if sick else ""
        rows.append([i+1,patient,30,160,60,"2023-1-1","自然受孕","20230301",1+i%2,
                     f"{11+i%3}w+{i%7}",23.4,5000000,0.8,0.03,3000000,0.4,
                     0.1,-0.2,4.5 if sick else 0.3,0.5,
                     "" if female else 1.2,"" if female else 0.08,0.02,
                     0.38,0.39,0.40,0.02,aneuploidy,1,0,"否" if sick else "是",
                     "Female Fetus" if female else "Male Fetus"])

    # We use the same Chinese GBK encoding as the original dataset
    # to verify that our import procedure handles it correctly.
    with open(path,"w",newline="",encoding="gbk") as f:
        writer=csv.writer(f)
        writer.writerow(HEADER)
        writer.writerows(rows)

    return path


def test_small_functions():
    '''
        We test the auxiliary functions used during our
        NIPT data preprocessing procedure.

        We verify that gestational ages expressed in weeks
        and days are correctly converted into numerical values.

        We also check that chromosomal aneuploidy information
        is correctly converted into binary classification labels,
        including cases with missing or empty values.
    '''

    # We verify the conversion of gestational age into weeks.
    assert abs(parse_gestational_week("11w+6")-(11+6/7))<1e-9
    assert parse_gestational_week("13w")==13
    assert parse_gestational_week(None) is None

    # We verify the conversion of aneuploidy information
    # into positive and negative classification labels.
    assert aneuploidy_to_label("T13T18")==1
    assert aneuploidy_to_label("")==0
    assert aneuploidy_to_label(float("nan"))==0


def test_load_and_female_only(tmp_path):
    '''
        We verify that our NIPTTable correctly imports the
        synthetic CSV file and applies our column renaming procedure.

        We also test the filtering procedure used to retain
        records associated with female fetuses.

        Since we know the exact composition of our synthetic
        dataset, we can compare the resulting descriptive
        statistics with their expected values.
    '''

    table=NIPTTable(make_fake_csv(tmp_path/"fake.csv")).load()
    frame=table.get_frame()

    # We verify that our shortened column names are correctly
    # assigned and that the duplicated columns remain distinct.
    assert "row_number" in frame.columns and "filtered_prop" in frame.columns

    # We check that all 30 original records are successfully imported.
    assert table.summary()["records"]==30

    # We retain only the records associated with female fetuses
    # and retrieve the corresponding descriptive statistics.
    females=table.female_only()
    summary=females.summary()

    # We verify the expected number of records, patients,
    # positive patients and trisomy cases in our filtered dataset.
    assert summary["records"]==20
    assert summary["patients"]==10
    assert summary["positive_patients"]==2
    assert summary["aneuploidy_types"]=={"T21":4}


def test_tensors_shape_and_dtype(tmp_path):
    '''
        We verify that our NIPT data is correctly converted
        into PyTorch tensors with the expected shapes and data types.

        Our selected features are the Z-scores of chromosomes
        13, 18 and 21, together with the gestational age.

        We also test our custom NIPTDataset to ensure that
        it correctly retrieves individual samples and their labels.
    '''

    females=NIPTTable(make_fake_csv(tmp_path/"fake.csv")).load().female_only()
    x=females.get_features(["z13","z18","z21","gest_week"])
    y=females.get_labels()

    # We expect 20 samples with four numerical features per sample.
    # We use float32 for the features and int64 for the labels.
    assert x.shape==(20,4) and x.dtype==torch.float32
    assert y.shape==(20,) and y.dtype==torch.int64

    # We create a small dataset containing three selected records
    # and verify that its length and individual feature dimensions
    # correspond to our expectations.
    dataset=NIPTDataset(x,y,[0,1,2])
    assert len(dataset)==3
    features,label=dataset[0]
    assert features.shape==(4,)


def test_whole_preparation(tmp_path):
    '''
        We test our complete NIPT data preparation pipeline
        using the synthetic CSV file.

        We verify that our pipeline correctly imports and filters
        the dataset, performs patient-level splitting, generates
        the exploratory plots and saves the split information.

        This integration test allows us to check that the
        different components of our preparation pipeline
        work together as expected.
    '''

    # We define our data preparation configuration, including
    # the CSV encoding, random seed and dataset splitting ratios.
    config={"csv_path":str(make_fake_csv(tmp_path/"fake.csv")),"url":"not used",
            "encoding":"gbk","seed":42,
            "ratios":{"train":0.5,"val":0.25,"test":0.25},
            "out_folder":str(tmp_path/"results")}

    # We execute our complete preparation procedure
    # and retrieve the resulting dataset summary.
    summary=NIPTPreparation(config).run()

    # We verify that the total number of records across our
    # training, validation and test sets equals the expected
    # number of records in our filtered dataset.
    assert sum(s["records"] for s in summary["splits"].values())==20

    # We check that our pipeline generates all three
    # expected exploratory data visualisations.
    assert len(summary["plots"])==3

    # Finally, we load our saved JSON file and verify that
    # it contains the three expected dataset splits.
    with open(tmp_path/"results"/"nipt_split.json") as f:
        splits=json.load(f)
    assert set(splits)=={"train","val","test"}