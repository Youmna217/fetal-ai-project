# Authors : Youmna Chalak, Miryam Harajly
# E-mails : youmna.chalak@net.usj.edu.lb , miryam.harajly@net.usj.edu.lb
# Written with the help of a generative AI assistant (declared in the README)

# Step 1 : Importing the NIPT data (CUMCM 2025 C dataset)

import os
import re
import urllib.request

import pandas as pd
import torch
from torch.utils.data import Dataset


#The file on Hugging Face (public dataset)
NIPT_URL="https://huggingface.co/datasets/cumcm-dataset/CUMCM-2025c-dataset/resolve/main/CUMCM-2025C.csv"

#The English column names are long, so i give each one a short name.
#Some original names start with a space: i remove it before using this dictionary.
#Note: the FIRST column is called "Proportion of Filtered Reads" but it is really the
#row number (1, 2, 3...). The real proportion is "Proportion of Filtered Reads.1".
SHORT_NAMES={
    "Proportion of Filtered Reads":"row_number",
    "Pregnant Woman Code":"patient_id",
    "Age":"age",
    "Height":"height",
    "Weight":"weight",
    "Last Menstrual Period":"last_period",
    "IVF Pregnancy (IVF: In Vitro Fertilization)":"ivf",
    "Detection Date":"test_date",
    "Number of Detection Blood Draws":"draw_number",
    "Gestational Week at Detection":"gest_week_text",
    "Pregnant Woman's BMI (BMI: Body Mass Index)":"bmi",
    "Number of Raw Reads":"raw_reads",
    "Proportion Aligned to Reference Genome":"aligned_prop",
    "Proportion of Duplicate Reads":"duplicate_prop",
    "Number of Uniquely Aligned Reads":"unique_reads",
    "GC Content":"gc_content",
    "Z-Score of Chromosome 13":"z13",
    "Z-Score of Chromosome 18":"z18",
    "Z-Score of Chromosome 21":"z21",
    "Z-Score of Chromosome X":"zx",
    "Z-Score of Chromosome Y":"zy",
    "Concentration of Chromosome Y":"y_conc",
    "Concentration of Chromosome X":"x_conc",
    "GC Content of Chromosome 13":"gc13",
    "GC Content of Chromosome 18":"gc18",
    "GC Content of Chromosome 21":"gc21",
    "Proportion of Filtered Reads.1":"filtered_prop",
    "Chromosomal Aneuploidy (e.g., T13, T18, T21 represent trisomy 13, 18, 21 respectively)":"aneuploidy",
    "Number of Pregnancies":"pregnancies",
    "Number of Deliveries":"deliveries",
    "Fetal Health Status (Yes/No)":"fetal_healthy",
    "Fetal Type (e.g., Male Fetus)":"fetal_type",
}

#Columns that must contain numbers
NUMERIC_COLUMNS=["age","height","weight","draw_number","bmi","raw_reads","aligned_prop",
                 "duplicate_prop","unique_reads","gc_content","z13","z18","z21","zx","zy",
                 "y_conc","x_conc","gc13","gc18","gc21","filtered_prop","pregnancies","deliveries"]


#My 1st function

def download_nipt_csv(path, url=NIPT_URL):
    '''
        download_nipt_csv function downloads the CSV file only if it is not already on the disk.
        path is where the file is saved (for example data/CUMCM-2025C.csv).
        url is the address of the file on Hugging Face.
    '''

    #First i check if the file already exists
    if os.path.exists(path):
        return path

    #Now i create the folder if it is missing
    folder=os.path.dirname(path)

    if folder!="":
        os.makedirs(folder,exist_ok=True)

    #I download the file
    print("Downloading",url)
    urllib.request.urlretrieve(url,path)

    return path


#My 2nd function

def parse_gestational_week(text):
    '''
        parse_gestational_week function converts a text like "11w+6" (11 weeks and 6 days) into weeks: 11.857.
        text is the value of the "Gestational Week at Detection" column.
        It returns None if the text cannot be read.
    '''

    #First i check if the value is missing
    if text is None or pd.isna(text):
        return None

    #Now i look for "<weeks>w" and an optional "+<days>"
    found=re.search(r"(\d+)\s*[wW]\s*(?:\+\s*(\d+))?",str(text))

    if found is None:
        return None

    weeks=int(found.group(1))

    #If there is no "+days" part, the number of days is 0
    if found.group(2) is None:
        days=0
    else:
        days=int(found.group(2))

    resultR=weeks+days/7

    return resultR


#My 3rd function

def aneuploidy_to_label(text):
    '''
        aneuploidy_to_label function returns 1 if the record has a trisomy (T13, T18 or T21) and 0 otherwise.
        text is the value of the aneuploidy column (empty for a normal record).
    '''

    #First i check if the value is empty
    if text is None or pd.isna(text) or str(text).strip()=="":
        return 0

    #Now i look for T13, T18 or T21 in the text (for example "T13T18")
    if re.search(r"T\s*(13|18|21)",str(text).upper()):
        return 1

    return 0


#My 1st class

class NIPTTable:
    '''
        NIPTTable class loads the NIPT CSV file, cleans it and gives the data as lists and tensors.
        All the attributes are private, the getters return copies.
    '''

    def __init__(self, csv_path, encoding="gbk"):
        '''
            Constructor saves the path of the CSV file and its encoding.
            csv_path is the path of CUMCM-2025C.csv.
            encoding is "gbk" because the file was written with a Chinese encoding (see the dataset README).
        '''

        self.__csv_path=csv_path
        self.__encoding=encoding

        #The table is empty until load() is called
        self.__frame=None

    def load(self):
        '''
            load method reads the CSV file, renames the columns and converts the values.
            It returns self, so i can write NIPTTable(path).load()
        '''

        #First i read the file with the Chinese encoding
        try:
            frame=pd.read_csv(self.__csv_path,encoding=self.__encoding)
        except UnicodeDecodeError:
            #If gbk does not work, i try utf-8
            frame=pd.read_csv(self.__csv_path,encoding="utf-8")

        #Now i remove the spaces around the column names
        cleanNames=[]

        for name in frame.columns:
            cleanNames.append(str(name).strip())

        frame.columns=cleanNames

        #I rename the columns with the short names
        frame=frame.rename(columns=SHORT_NAMES)

        #I check that the important columns are there
        for name in ["patient_id","z13","z18","z21","aneuploidy","fetal_type"]:
            assert name in frame.columns, f"Missing column: {name}"

        #Now i convert the numeric columns (a bad value becomes NaN)
        for name in NUMERIC_COLUMNS:
            if name in frame.columns:
                frame[name]=pd.to_numeric(frame[name],errors="coerce")

        #I convert "11w+6" into 11.857 weeks
        frame["gest_week"]=frame["gest_week_text"].apply(parse_gestational_week)

        #I create the trisomy label (1 = trisomy, 0 = normal)
        frame["label"]=frame["aneuploidy"].apply(aneuploidy_to_label)

        #I remove the spaces around the patient codes (for example " B134")
        frame["patient_id"]=frame["patient_id"].astype(str).str.strip()

        self.__frame=frame

        return self

    def __check_loaded(self):
        '''
            __check_loaded private method stops the program if load() was not called.
        '''

        assert self.__frame is not None, "Call load() first"

    def get_frame(self):
        '''
            get_frame method returns a copy of the cleaned table.
        '''

        self.__check_loaded()

        return self.__frame.copy()

    def female_only(self):
        '''
            female_only method returns a NEW NIPTTable with only the female-fetus records.
            The trisomy labels exist only for female fetuses in this dataset.
            We do not predict the fetal sex: we only use it to select the records.
        '''

        self.__check_loaded()

        #First i look at the fetal type text ("Female Fetus" or the Chinese word)
        fetalType=self.__frame["fetal_type"].astype(str)
        isFemale=fetalType.str.contains("female",case=False)|fetalType.str.contains("女")

        #If the text is not clear, female fetuses have no Y-chromosome concentration
        if isFemale.sum()==0 and "y_conc" in self.__frame.columns:
            isFemale=self.__frame["y_conc"].isna()

        #Now i create a new table that contains only these rows
        resultR=NIPTTable(self.__csv_path,self.__encoding)
        resultR.__frame=self.__frame[isFemale].reset_index(drop=True)

        return resultR

    def get_patient_ids(self):
        '''
            get_patient_ids method returns the list of patient codes, one per record.
        '''

        self.__check_loaded()

        return self.__frame["patient_id"].tolist()

    def get_labels(self):
        '''
            get_labels method returns the trisomy labels as a tensor of shape (N,) and dtype int64.
        '''

        self.__check_loaded()

        resultR=torch.tensor(self.__frame["label"].values,dtype=torch.int64)       # (N,)

        return resultR

    def get_features(self, feature_names):
        '''
            get_features method returns the chosen columns as a tensor of shape (N, F) and dtype float32.
            feature_names contains the short names of the columns (for example ["z13","z18","z21"]).
            Missing values stay NaN: they are filled later, using the training set only.
        '''

        self.__check_loaded()

        #First i check that every feature exists
        for name in feature_names:
            assert name in self.__frame.columns, f"Unknown feature: {name}"

        values=self.__frame[feature_names].astype("float32").values

        resultR=torch.tensor(values,dtype=torch.float32)                           # (N, F)

        return resultR

    def summary(self):
        '''
            summary method returns a dictionary with the main numbers of the table (for the data sheet).
        '''

        self.__check_loaded()

        frame=self.__frame

        #I count the records of each patient with a dictionary
        recordsPerPatient={}

        for pid in frame["patient_id"]:
            recordsPerPatient[pid]=recordsPerPatient.get(pid,0)+1

        #Now i count the positive patients with a set
        positivePatients=set(frame.loc[frame["label"]==1,"patient_id"])

        #I count every type of aneuploidy (T21, T18, T13T18...)
        typesNb={}

        for text in frame["aneuploidy"]:
            if aneuploidy_to_label(text)==1:
                key=str(text).strip()
                typesNb[key]=typesNb.get(key,0)+1

        resultR={
            "records":len(frame),
            "patients":len(recordsPerPatient),
            "max_records_per_patient":max(recordsPerPatient.values()) if recordsPerPatient else 0,
            "positive_records":int(frame["label"].sum()),
            "positive_patients":len(positivePatients),
            "aneuploidy_types":typesNb,
            "missing_values":{name:int(n) for name,n in frame.isna().sum().items() if n>0},
        }

        return resultR


#My 2nd class

class NIPTDataset(Dataset):
    '''
        NIPTDataset class is our own PyTorch Dataset for the NIPT values.
        It gives one (features, label) pair at a time, so a DataLoader can make batches.
    '''

    def __init__(self, features, labels, indices):
        '''
            Constructor keeps only the records of one split.
            features is a tensor of shape (N, F).
            labels is a tensor of shape (N,).
            indices contains the record positions of this split (from PatientSplitter).
        '''

        #First i check the shapes
        assert features.ndim==2, f"features must be (N, F), got {tuple(features.shape)}"
        assert labels.shape==(features.shape[0],), "One label per record"

        #Now i keep only the rows of this split
        idx=torch.tensor(indices,dtype=torch.int64)

        self.__features=features[idx].clone()                                    # (n, F)
        self.__labels=labels[idx].clone()                                        # (n,)

    def __len__(self):
        '''
            __len__ method returns the number of records in this split.
        '''

        return self.__labels.shape[0]

    def __getitem__(self, i):
        '''
            __getitem__ method returns the features and the label of record i.
        '''

        return self.__features[i],self.__labels[i]

    def get_features(self):
        '''
            get_features method returns a copy of all the features of this split, shape (n, F).
        '''

        return self.__features.clone()

    def get_labels(self):
        '''
            get_labels method returns a copy of all the labels of this split, shape (n,).
        '''

        return self.__labels.clone()
