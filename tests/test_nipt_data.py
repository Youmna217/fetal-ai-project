# Authors : Youmna Chalak, Miryam Harajly
# Tests for the NIPT import, on a small FAKE file that copies the real file format:
# same column names (with their spaces), GBK encoding, duplicated column name.

import csv
import json

import torch

from prenatal_ai.nipt_data import (NIPTDataset, NIPTTable, aneuploidy_to_label,
                                   parse_gestational_week)
from prenatal_ai.preparation import NIPTPreparation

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
        make_fake_csv function writes 30 fake records: 10 male, 20 female (4 women with trisomy).
    '''

    rows=[]

    for i in range(30):
        female=i>=10
        patient=f"B{i//2:03d}"                       #2 records per woman
        sick=female and i>=26                         #the last 4 records -> 2 women with trisomy
        aneuploidy="T21" if sick else ""
        rows.append([i+1,patient,30,160,60,"2023-1-1","自然受孕","20230301",1+i%2,
                     f"{11+i%3}w+{i%7}",23.4,5000000,0.8,0.03,3000000,0.4,
                     0.1,-0.2,4.5 if sick else 0.3,0.5,
                     "" if female else 1.2,"" if female else 0.08,0.02,
                     0.38,0.39,0.40,0.02,aneuploidy,1,0,"否" if sick else "是",
                     "Female Fetus" if female else "Male Fetus"])

    #The real file uses the Chinese GBK encoding
    with open(path,"w",newline="",encoding="gbk") as f:
        writer=csv.writer(f)
        writer.writerow(HEADER)
        writer.writerows(rows)

    return path


def test_small_functions():
    assert abs(parse_gestational_week("11w+6")-(11+6/7))<1e-9
    assert parse_gestational_week("13w")==13
    assert parse_gestational_week(None) is None
    assert aneuploidy_to_label("T13T18")==1
    assert aneuploidy_to_label("")==0
    assert aneuploidy_to_label(float("nan"))==0


def test_load_and_female_only(tmp_path):
    table=NIPTTable(make_fake_csv(tmp_path/"fake.csv")).load()
    frame=table.get_frame()

    #The short names are used and the duplicated column was kept apart
    assert "row_number" in frame.columns and "filtered_prop" in frame.columns
    assert table.summary()["records"]==30

    females=table.female_only()
    summary=females.summary()
    assert summary["records"]==20
    assert summary["patients"]==10
    assert summary["positive_patients"]==2
    assert summary["aneuploidy_types"]=={"T21":4}


def test_tensors_shape_and_dtype(tmp_path):
    females=NIPTTable(make_fake_csv(tmp_path/"fake.csv")).load().female_only()
    x=females.get_features(["z13","z18","z21","gest_week"])
    y=females.get_labels()
    assert x.shape==(20,4) and x.dtype==torch.float32
    assert y.shape==(20,) and y.dtype==torch.int64

    dataset=NIPTDataset(x,y,[0,1,2])
    assert len(dataset)==3
    features,label=dataset[0]
    assert features.shape==(4,)


def test_whole_preparation(tmp_path):
    config={"csv_path":str(make_fake_csv(tmp_path/"fake.csv")),"url":"not used",
            "encoding":"gbk","seed":42,
            "ratios":{"train":0.5,"val":0.25,"test":0.25},
            "out_folder":str(tmp_path/"results")}
    summary=NIPTPreparation(config).run()

    #Every female record is in exactly one split
    assert sum(s["records"] for s in summary["splits"].values())==20
    assert len(summary["plots"])==3

    with open(tmp_path/"results"/"nipt_split.json") as f:
        splits=json.load(f)
    assert set(splits)=={"train","val","test"}
