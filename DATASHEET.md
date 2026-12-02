# Data sheet (draft — to complete after running step 1)

## NIPT data (trisomy task)
1. **Source:** CUMCM 2025 problem C dataset, Hugging Face `cumcm-dataset/CUMCM-2025c-dataset` (file `CUMCM-2025C.csv`, GBK encoding).
2. **Licence:** TO CHECK on the dataset card. Public and de-identified.
3. **Size:** 1,687 records (1,082 male fetuses, 605 female fetuses). We use only the 605 female-fetus records (147 women, 1 to 9 records each), because the trisomy labels exist only for them. 67 records (11%) from 44 women have a trisomy: T18 33, T13 10, T21 9, T13+T18 11, T18+T21 2, T13+T21 2.
   **Split (patient level, seed 42):** train 424 records (51 trisomy), validation 91 (9), test 90 (7).
4. **Labelling:** label = 1 if the "Chromosomal Aneuploidy" column contains T13, T18 or T21, otherwise 0. **Our check shows the labels are not biologically reliable:** 43 of the 44 trisomy women also have normal tests (e.g. B004: normal, normal, T21, T13); the Z-scores do not separate the classes (rule Z >= 3 finds 3 of 67 trisomy records, AUC of each Z-score about 0.5); "Fetal Health Status" is "Yes" for all records.
5. **Known limitation:** few trisomy cases (only 7 in the test set, so test results will vary a lot); T21 is rare here although it is the most common trisomy in real life; several records per woman (patient-level split needed); in the English version, the first column is named "Proportion of Filtered Reads" but it is really the row number.

## Ultrasound data (view classification task)
1. **Source:** "Dataset for Fetus Framework", Mendeley Data, DOI 10.17632/n2rbrb9t4f.1 (Shenzhen People's Hospital).
2. **Licence:** CC BY 4.0.
3. **Size:** 1,684 images: 1,528 from Shenzhen People's Hospital (1,519 women) + 156 external test images (Longhua branch).

   | Folder | Standard | Non-standard | Use |
   |---|---|---|---|
   | Set1 | 812 | 0 | train / val |
   | Set2 | 249 | 311 | train / val |
   | Internal Test Set | 72 | 84 | final test |
   | External Test Set | 64 | 92 | extra test (another hospital branch) |

   3 groups of identical files were found; after removing training images that are also in a test set (and repeated copies), the training pool has 1,369 images (tensor (1369, 1, 224, 224), uint8). Split by image, stratified, seed 42: train 1,095 (848 standard), validation 274 (212 standard).
4. **Labelling:** Standard / Non-standard, labelled by doctors (folder name = label).
5. **Known limitation:** no patient or scan identifier (files are numbered); almost one image per woman, so we split by image. The training pool is 77% standard while the test sets are about 45% standard: we use class weights and balanced accuracy.
