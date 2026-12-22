# Step 1: Loading and preparing our NIPT data (CUMCM 2025 C dataset).

import os
import re
import urllib.request

import pandas as pd
import torch
from torch.utils.data import Dataset


# We retrieve our public NIPT dataset from Hugging Face.
NIPT_URL="https://huggingface.co/datasets/cumcm-dataset/CUMCM-2025c-dataset/resolve/main/CUMCM-2025C.csv"

# We assign shorter names to the original English column names
# to simplify data manipulation throughout our project.
# We also remove surrounding spaces before applying this mapping.
#
# We noticed that the first column, "Proportion of Filtered Reads",
# actually contains the row numbers (1, 2, 3, ...).
# The actual proportion is stored in "Proportion of Filtered Reads.1".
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

# We identify the columns that should contain numerical values.
NUMERIC_COLUMNS=["age","height","weight","draw_number","bmi","raw_reads","aligned_prop",
                 "duplicate_prop","unique_reads","gc_content","z13","z18","z21","zx","zy",
                 "y_conc","x_conc","gc13","gc18","gc21","filtered_prop","pregnancies","deliveries"]


# Downloading our NIPT dataset

def download_nipt_csv(path, url=NIPT_URL):
    '''
        We download the NIPT CSV file only if it is not already
        available locally.

        The path parameter specifies where we save the dataset,
        for example data/CUMCM-2025C.csv.

        The url parameter corresponds to the dataset's address
        on Hugging Face.
    '''

    # First, we check whether the dataset already exists locally.
    if os.path.exists(path):
        return path

    # We create the destination folder if it does not already exist.
    folder=os.path.dirname(path)

    if folder!="":
        os.makedirs(folder,exist_ok=True)

    # We download the dataset from the specified URL.
    print("Downloading",url)
    urllib.request.urlretrieve(url,path)

    return path


# Converting gestational weeks into numerical values

def parse_gestational_week(text):
    '''
        We convert gestational age from its original textual format
        into a numerical value expressed in weeks.

        For example, "11w+6" represents 11 weeks and 6 days,
        which corresponds to approximately 11.857 weeks.

        The input comes from the "Gestational Week at Detection" column.
        If the value cannot be interpreted, we return None.
    '''

    # First, we check whether the value is missing.
    if text is None or pd.isna(text):
        return None

    # We extract the number of weeks and the optional number of days.
    found=re.search(r"(\d+)\s*[wW]\s*(?:\+\s*(\d+))?",str(text))

    if found is None:
        return None

    weeks=int(found.group(1))

    # If the number of days is not specified, we set it to zero.
    if found.group(2) is None:
        days=0
    else:
        days=int(found.group(2))

    resultR=weeks+days/7

    return resultR


# Creating our binary classification labels

def aneuploidy_to_label(text):
    '''
        We convert the aneuploidy information into binary labels
        for our NIPT classification task.

        We assign:
        - 1 if the record contains T13, T18 or T21.
        - 0 otherwise.

        The input corresponds to the aneuploidy column,
        which is empty for records considered normal in our dataset.
    '''

    # We first check whether the value is empty or missing.
    if text is None or pd.isna(text) or str(text).strip()=="":
        return 0

    # We search for T13, T18 or T21, including combined cases
    # such as "T13T18".
    if re.search(r"T\s*(13|18|21)",str(text).upper()):
        return 1

    return 0


# Our NIPT data management class

class NIPTTable:
    '''
        We use this class to load, clean and prepare our NIPT dataset.

        It allows us to retrieve the processed data as lists
        and PyTorch tensors for our subsequent experiments.

        We keep the attributes private and return copies through
        the getter methods to protect the original data.
    '''

    def __init__(self, csv_path, encoding="gbk"):
        '''
            We initialize the class by storing the CSV file path
            and its corresponding encoding.

            We use "gbk" as the default encoding because the original
            dataset uses a Chinese encoding, as indicated in its README.
        '''

        self.__csv_path=csv_path
        self.__encoding=encoding

        # We initialize the table as empty until load() is called.
        self.__frame=None

    def load(self):
        '''
            We load the CSV file, simplify its column names
            and convert the values into appropriate formats.

            We return self so that we can directly write:
            NIPTTable(path).load()
        '''

        # First, we attempt to read the dataset using its original encoding.
        try:
            frame=pd.read_csv(self.__csv_path,encoding=self.__encoding)
        except UnicodeDecodeError:
            # If the original encoding fails, we try UTF-8.
            frame=pd.read_csv(self.__csv_path,encoding="utf-8")

        # We remove unnecessary spaces surrounding the column names.
        cleanNames=[]

        for name in frame.columns:
            cleanNames.append(str(name).strip())

        frame.columns=cleanNames

        # We replace the original column names with our shorter names.
        frame=frame.rename(columns=SHORT_NAMES)

        # We verify that the essential columns for our task are present.
        for name in ["patient_id","z13","z18","z21","aneuploidy","fetal_type"]:
            assert name in frame.columns, f"Missing column: {name}"

        # We convert the numerical columns into numeric values.
        # Invalid values are converted into NaN.
        for name in NUMERIC_COLUMNS:
            if name in frame.columns:
                frame[name]=pd.to_numeric(frame[name],errors="coerce")

        # We convert gestational age into a numerical value in weeks.
        frame["gest_week"]=frame["gest_week_text"].apply(parse_gestational_week)

        # We create our binary labels: 1 for trisomy and 0 otherwise.
        frame["label"]=frame["aneuploidy"].apply(aneuploidy_to_label)

        # We remove surrounding spaces from the patient identifiers
        # to ensure consistent identification of each patient.
        frame["patient_id"]=frame["patient_id"].astype(str).str.strip()

        self.__frame=frame

        return self

    def __check_loaded(self):
        '''
            We verify that the dataset has been loaded before
            accessing or processing its contents.
        '''

        assert self.__frame is not None, "Call load() first"

    def get_frame(self):
        '''
            We return a copy of our cleaned NIPT table.
        '''

        self.__check_loaded()

        return self.__frame.copy()

    def female_only(self):
        '''
            We create a new NIPTTable containing only the records
            corresponding to female fetuses.

            We make this selection because the trisomy labels
            in our dataset are available only for female fetuses.

            Our objective is not to predict fetal sex.
            We use this information exclusively to select
            the relevant records for our classification task.
        '''

        self.__check_loaded()

        # We first identify female fetuses using the English
        # or Chinese descriptions in the fetal type column.
        fetalType=self.__frame["fetal_type"].astype(str)
        isFemale=fetalType.str.contains("female",case=False)|fetalType.str.contains("女")

        # If no female records are identified through the text,
        # we use missing Y-chromosome concentration as a fallback.
        if isFemale.sum()==0 and "y_conc" in self.__frame.columns:
            isFemale=self.__frame["y_conc"].isna()

        # We create a separate table containing only the selected records.
        resultR=NIPTTable(self.__csv_path,self.__encoding)
        resultR.__frame=self.__frame[isFemale].reset_index(drop=True)

        return resultR

    def get_patient_ids(self):
        '''
            We return the list of patient identifiers,
            with one identifier corresponding to each record.
        '''

        self.__check_loaded()

        return self.__frame["patient_id"].tolist()

    def get_labels(self):
        '''
            We retrieve our binary trisomy labels as a PyTorch
            tensor of shape (N,) and data type int64.
        '''

        self.__check_loaded()

        resultR=torch.tensor(self.__frame["label"].values,dtype=torch.int64)       # (N,)

        return resultR

    def get_features(self, feature_names):
        '''
            We extract the selected features and return them
            as a PyTorch tensor of shape (N, F) and type float32.

            The feature_names parameter contains the shortened
            column names, for example ["z13","z18","z21"].

            At this stage, we preserve missing values as NaN.
            We handle them later using statistics computed
            exclusively from the training set.
        '''

        self.__check_loaded()

        # We verify that every requested feature exists in our dataset.
        for name in feature_names:
            assert name in self.__frame.columns, f"Unknown feature: {name}"

        values=self.__frame[feature_names].astype("float32").values

        resultR=torch.tensor(values,dtype=torch.float32)                           # (N, F)

        return resultR

    def summary(self):
        '''
            We generate a dictionary containing the main descriptive
            statistics of our NIPT dataset for our datasheet.

            These statistics help us understand the dataset composition,
            the distribution of positive cases and the missing values.
        '''

        self.__check_loaded()

        frame=self.__frame

        # We count the number of records associated with each patient.
        recordsPerPatient={}

        for pid in frame["patient_id"]:
            recordsPerPatient[pid]=recordsPerPatient.get(pid,0)+1

        # We use a set to identify the distinct patients
        # with at least one positive record.
        positivePatients=set(frame.loc[frame["label"]==1,"patient_id"])

        # We count the occurrences of each aneuploidy type,
        # including combined cases such as T13T18.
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


# Our custom PyTorch dataset for NIPT data

class NIPTDataset(Dataset):
    '''
        We implement our own PyTorch Dataset to manage the NIPT records.

        Each sample consists of a pair containing its features
        and corresponding classification label.

        This structure allows us to use a DataLoader to organise
        our samples into batches during training and evaluation.
    '''

    def __init__(self, features, labels, indices):
        '''
            We initialize our dataset using only the records
            belonging to a particular split.

            The features tensor has shape (N, F), while the
            labels tensor has shape (N,).

            The indices parameter contains the positions of the
            records assigned to this split by our PatientSplitter.
        '''

        # We verify that the features and labels have the expected shapes.
        assert features.ndim==2, f"features must be (N, F), got {tuple(features.shape)}"
        assert labels.shape==(features.shape[0],), "One label per record"

        # We select and store only the records belonging to this split.
        idx=torch.tensor(indices,dtype=torch.int64)

        self.__features=features[idx].clone()                                    # (n, F)
        self.__labels=labels[idx].clone()                                        # (n,)

    def __len__(self):
        '''
            We return the total number of records contained
            in the selected dataset split.
        '''

        return self.__labels.shape[0]

    def __getitem__(self, i):
        '''
            We return the features and corresponding label
            of the record at index i.
        '''

        return self.__features[i],self.__labels[i]

    def get_features(self):
        '''
            We return a copy of all the features belonging
            to this split as a tensor of shape (n, F).
        '''

        return self.__features.clone()

    def get_labels(self):
        '''
            We return a copy of all the labels belonging
            to this split as a tensor of shape (n,).
        '''

        return self.__labels.clone()