# Data sheet 


1. NIPT Dataset (Trisomy Screening)

- Source and Licence:

Source: CUMCM 2025 Problem C dataset, available on Hugging Face under cumcm-dataset/CUMCM-2025c-dataset.

File: CUMCM-2025C.csv, using GBK encoding.

Licence: To be verified on the dataset card. The dataset is publicly available and de-identified.

- Dataset Description:

The original dataset contains 1,687 records, including 1,082 records corresponding to male fetuses and 605 corresponding to female fetuses.

For our study, we decided to use only the 605 female-fetus records, since trisomy labels are available only for this subset. These records correspond to 147 women, with between one and nine records per woman.

Among the selected records, 67 (approximately 11%) are associated with at least one trisomy, corresponding to 44 women.

The distribution of trisomy cases is as follows:

T18: 33 records
T13: 10 records
T21: 9 records
T13 + T18: 11 records
T18 + T21: 2 records
T13 + T21: 2 records

- Data Splitting:

Since several records can belong to the same woman, we perform the split at the patient level rather than at the record level. This prevents records from the same patient from appearing in different subsets and reduces the risk of data leakage.

We use a fixed random seed of 42 to ensure reproducibility. The resulting split is:

Training set: 424 records, including 51 trisomy records.

Validation set: 91 records, including 9 trisomy records.

Test set: 90 records, including 7 trisomy records.

- Labelling and Data Quality

We define our binary classification labels based on the Chromosomal Aneuploidy column:

Label 1: the record contains T13, T18, or T21.

Label 0: none of these trisomies is indicated.

During our exploratory data analysis, we identified several inconsistencies that raise concerns regarding the biological reliability of the provided labels.

First, 43 out of the 44 women associated with trisomy records also have records labelled as normal. For example, patient B004 has four records with the following labels: normal, normal, T21, and T13.

We also observed that the Z-scores do not clearly distinguish between the two classes. The conventional rule Z ≥ 3 identifies only 3 out of the 67 trisomy records, while the AUC of each individual Z-score is approximately 0.5.

Furthermore, the Fetal Health Status column contains the value "Yes" for all records.

Based on these observations, we consider this part of our project primarily as a data audit rather than the development of a clinically reliable trisomy screening model.

- Known Limitations:

We identified the following limitations in the NIPT dataset:

The number of positive trisomy cases is relatively small, particularly in the test set, which contains only seven positive records. Consequently, the evaluation metrics may be sensitive to individual predictions.

T21 is underrepresented in the dataset, although it is the most common of the three trisomies in real-life populations.

Multiple records can belong to the same woman, making patient-level splitting necessary to avoid data leakage.

The first column in the English version of the dataset is named Proportion of Filtered Reads, although it actually represents the row number.

The inconsistencies between the provided labels and the Z-scores limit the clinical interpretation of our results.

2. Ultrasound Dataset (View Classification)

- Source and Licence

Source: "Dataset for Fetus Framework", available on Mendeley Data and provided by Shenzhen People's Hospital.

DOI: 10.17632/n2rbrb9t4f.1.

Licence: Creative Commons Attribution 4.0 International (CC BY 4.0).

- Dataset Description

The dataset contains a total of 1,684 ultrasound images. Among these, 1,528 images were collected from 1,519 women at Shenzhen People's Hospital, while the remaining 156 images were collected from its Longhua branch and constitute the external test set.

The images are organized into four folders:

Set1: Contains 812 standard images and no non-standard images. We use this folder for training and validation.

Set2: Contains 249 standard images and 311 non-standard images. We also use this folder for training and validation.

Internal Test Set: Contains 72 standard images and 84 non-standard images. We reserve this folder for the final evaluation.

External Test Set: Contains 64 standard images and 92 non-standard images collected from another hospital branch. We use this folder to evaluate the generalization ability of our models on external data.

- Data Cleaning and Preprocessing

Before training our models, we performed a duplicate detection and data leakage check.

We identified three groups of identical files. To avoid biased evaluation results, we removed training images that also appeared in either test set, as well as repeated copies within the training pool.

After this cleaning process, our training and validation pool contains 1,369 images.

All images are represented as grayscale tensors of size 224 × 224 pixels and stored using the uint8 data type. The resulting tensor has the following shape:

(1369, 1, 224, 224)

- Data Splitting

We perform a stratified image-level split using a fixed random seed of 42. Stratification allows us to preserve approximately the same class proportions in the training and validation subsets.

The resulting split is:

Training set: 1,095 images, including 848 standard and 247 non-standard images.

Validation set: 274 images, including 212 standard and 62 non-standard images.

Overall, our training and validation pool contains 1,060 standard images and 309 non-standard images.

We keep both the internal and external test sets separate from the training process and reserve them exclusively for the final evaluation.

- Labelling

The ultrasound images were classified by medical professionals into two categories:

Standard: Ultrasound views considered suitable for NT measurement.

Non-standard: Ultrasound views that do not meet the required criteria for NT measurement.

We assign the classification labels according to the folder in which each image is stored.

- Known Limitations

During our analysis, we identified two main limitations:

Absence of patient identifiers: The dataset does not provide patient or scan identifiers, and the image files are identified only by numbers. Since the dataset contains approximately one image per woman, we perform an image-level split. However, without patient identifiers, we cannot completely guarantee patient-level independence between the subsets.

Class imbalance: Approximately 77% of the images in our training pool belong to the standard class, compared with approximately 45% in the test sets. To account for this imbalance, we use class weights during training and balanced accuracy as one of our main evaluation metrics.

We will take these limitations into consideration when interpreting and discussing our final experimental results.
