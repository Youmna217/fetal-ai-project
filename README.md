# Trisomy screening (NIPT) and robust ultrasound view classification

Students : Youmna Chalak and Miryam Harajly
Course : Programming for Ai

## Project idea

1. Our main objective is to classify first-trimester ultrasound images into standard and non-standard views for nuchal translucency (NT) measurement.

2. As a secondary task, we aim to analyze NIPT data for trisomy screening (T13, T18, and T21) and compare the performance of machine learning models with the conventional Z-score rule.

3. We also want to investigate how model accuracy and prediction confidence are affected when data quality decreases due to noise, blur, or low contrast.

4. To evaluate model robustness, we compare models trained with and without noise and blur augmentation using three different random seeds.

5. Our goal is to show that models trained with augmentation experience a drop in balanced accuracy that is at least 5 percentage points smaller than that of models trained without augmentation when evaluated on degraded data.

## Results

We tested all models on the internal test set (156 images), using the mean over 3 random seeds.

On clean images, our ResNet-18 reaches a balanced accuracy of 0.924, while our best baseline (logistic regression) reaches 0.772. The version trained with noise and blur augmentation also reaches 0.924, so the augmentation costs nothing on clean images.

On degraded images (noise and blur), the normal ResNet-18 loses 32.6 points of balanced accuracy, while the augmented ResNet-18 loses only 2.5 points. Our hypothesis is therefore confirmed: the augmentation reduces the drop by 30.1 points, and we only asked for at least 5 points.

The two pictures below show the same standard image with light noise (sigma = 0.05). The normal network answers "Non-standard" with full confidence, which is wrong. The augmented network answers "Standard", which is correct.

![Normal ResNet-18 with noise](report/demo_resnet18_noise.png)

![Augmented ResNet-18 with noise](report/demo_resnet18_aug_noise.png)

## Installation

We used Python 3.12. First, download the project, open its folder and install the dependencies:


git clone https://github.com/Youmna217/fetal-ai-project.git
cd fetal-ai-project
pip install -r requirements.txt


All the commands below must be run from this folder.

## How to run

The steps must be run in this order: data preparation, baselines, training, final evaluation, then the demo. Each step uses the files created by the step before it.

## Data Preparation (Steps 1 and 2)

*NIPT Dataset*


python main.py configs/nipt_data.json


- The NIPT dataset (CUMCM-2025C.csv, 461 kB) is automatically downloaded into the data/ directory during the first execution.

- If an internet connection is unavailable, the dataset can be manually downloaded from the "Files and versions" section of the Hugging Face page and placed in data/.

- This step generates the dataset summary (results/nipt_summary.json), the saved data split (results/nipt_split.json), and three visualization plots in results/plots/.

*Ultrasound Dataset*


python main.py configs/ultrasound_data.json


- The ultrasound dataset is available on Mendeley Data (DOI: 10.17632/n2rbrb9t4f.1). The four folders (Set1, Set2, Internal Test Set, and External Test Set) should be downloaded and placed in data/ultrasound/.

- During the first execution, all images are processed and stored in data/cache/. This takes a few minutes but allows subsequent executions to be much faster.

- The generated outputs include results/ultrasound_summary.json, results/ultrasound_split.json, and three visualization plots.

## Baseline Models (Step 3)


python main.py configs/baselines_nipt.json
python main.py configs/baselines_ultrasound.json


We use three different random seeds to train the models and evaluate their performance on the validation set. We keep the test sets unchanged and separate from the training and validation processes to ensure a fair final evaluation.

The results are saved in results/baselines_*/ and include results.json, a performance table (table.md) reporting the mean and standard deviation, and the corresponding loss curves.

*NIPT Baseline Results*

The validation set contains 91 records, including 9 positive trisomy cases.

We obtained the following results on the validation set:

- Z-score rule (Z ≥ 3): Balanced accuracy of 0.568 and AUC of 0.619.
- k-NN (k = 5): Balanced accuracy of 0.508 and AUC of 0.556.
- k-NN (k = 15): Balanced accuracy of 0.564 and AUC of 0.565.
- Logistic regression (PyTorch): Balanced accuracy of 0.701 ± 0.008 and AUC of 0.841 ± 0.003.

Among the baseline models, logistic regression achieves the highest balanced accuracy and AUC. However, we observed that its predictions rely mainly on the X-chromosome concentration rather than the Z-scores.

This observation is consistent with the findings of our data audit, where we noticed that the trisomy labels do not consistently follow the Z-score rule. Nevertheless, since our validation set contains only nine positive cases, these results should be interpreted with caution.

## CNN Training (Step 4)


python main.py configs/train_cnn_quick.json
python main.py configs/train_cnn.json


We provide two training configurations:

- Quick training: We use one random seed and two epochs per network to verify that the training pipeline works correctly and estimate the execution time per epoch.

- Full training: We train four network configurations using three different random seeds, resulting in a total of 12 training runs.

The two architectures considered in our project are:

- A small CNN that we implemented from scratch.

- A ResNet-18 pretrained on ImageNet using torchvision, with its final classification layer replaced to match our task.

For each architecture, we consider two training scenarios: with and without noise and blur augmentation. This allows us to investigate the contribution of data augmentation to model robustness.

The complete training process takes a few hours when running on a laptop CPU. The pretrained ResNet-18 weights (approximately 45 MB) are automatically downloaded during the first execution. If the training stops (for example, if the laptop goes to sleep), running the same command again continues from where it stopped.

The results are stored in results/train_cnn/, including results.json, table.md, the training loss curves, and the best model checkpoints.

## Final Evaluation (Step 5)


python main.py configs/final_evaluation.json


At this stage, we use the test sets for the first time to evaluate the final performance of our models.

We evaluate the 12 trained networks and the baseline models on both the Internal and External Test Sets. The evaluation is performed on clean ultrasound images as well as on seven degradation configurations defined before training.

To ensure a fair comparison, we apply the same noise realizations to the images evaluated by each model.

Our main hypothesis is that networks trained with augmentation experience a drop in balanced accuracy that is at least 5 percentage points smaller than that of networks trained without augmentation.

We distinguish between two types of degradation:

- Seen degradations: Noise and blur, which are introduced during training through data augmentation.

- Unseen degradation: Contrast degradation, which is not introduced during training and allows us to investigate whether the models generalize to unfamiliar image quality changes.

We also evaluate the NIPT models once on their dedicated test set to complete our data audit.

All final evaluation results are saved in results/final/:

- tables.md: Performance comparison tables.
- results.json: Detailed numerical results.
- robustness_curves.png: Model performance under different degradation conditions.
- confidence_curves.png: Changes in prediction confidence.
- mistakes.png and mistakes.json: Visualization and analysis of classification errors.
- nipt_test.json: Final NIPT test results.

## Interactive Demonstration


python main.py configs/demo.json


Note: the demo needs the trained networks, which are not on GitHub because they are too large. Run the CNN training (Step 4) first.

To illustrate the behavior of our trained models, we developed an interactive demonstration using Matplotlib.

The user can select an ultrasound image and adjust three sliders corresponding to noise, blur, and contrast. These transformations are implemented using our own Degradation classes.

The demonstration also allows the user to switch between networks trained with and without augmentation and observe how both the predicted class and prediction confidence change as image quality decreases.

This demonstration is intended for educational and experimental purposes only and should not be used as a medical diagnosis tool.

## Unit Testing


pytest


We use Pytest to verify the correctness of the tested components of our implementation.

