# Steps 3 and 4: Training our baseline models and CNNs using JSON configurations.
# We train each model with every specified seed, store the individual results,
# and calculate the mean and standard deviation across the seeds.

import json
import os
import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F

from prenatal_ai.evaluation import Evaluator
from prenatal_ai.models import build_model
from prenatal_ai.nipt_data import NIPTTable
from prenatal_ai.splitting import PatientSplitter
from prenatal_ai.ultrasound_data import UltrasoundCatalog, UltrasoundImages


# Our function for reproducibility

def set_seed(seed):
    '''
        We set the seeds of the random generators to improve
        the reproducibility of our experiments.
    '''

    random.seed(seed)
    torch.manual_seed(seed)


# Loading our NIPT dataset

def load_nipt(data_config):
    '''
        We load the NIPT records corresponding to female fetuses
        and return a dictionary containing:
        - x: feature tensor of shape (N, F), float32.
        - y: label tensor of shape (N,), int64.
        - splits: indices of the training, validation and test sets.
        - feature_names: names of the selected features.

        We use the same patient-level splitting procedure and seed
        as in Step 1 to maintain consistency across our experiments.
    '''

    females=NIPTTable(data_config["csv_path"],data_config["encoding"]).load().female_only()

    x=females.get_features(data_config["features"])                     # (N, F)
    y=females.get_labels()                                              # (N,)

    splitter=PatientSplitter(data_config["ratios"],data_config["seed"])
    splits=splitter.split(females.get_patient_ids(),y.tolist())

    resultR={"x":x,"y":y,"splits":splits,"feature_names":list(data_config["features"])}

    return resultR


# Loading our ultrasound dataset

def load_ultrasound(data_config, size):
    '''
        We load the ultrasound training pool and return its contents
        in a dictionary, following the same structure as load_nipt.

        We retrieve the images from the cache created in Step 2.
        For our baseline models, we reduce the image dimensions
        to avoid unnecessary computational costs.

        For example, applying k-NN directly to 224 x 224 images
        would require processing 50,176 pixel features per image.
    '''

    catalog=UltrasoundCatalog(data_config["root"],data_config["sources"]).scan()
    pool=catalog.remove_leaks(data_config["train_sources"],data_config["test_sources"])
    images=UltrasoundImages(pool,data_config["image_size"],data_config["cache_path"]).load()

    x=images.get_images().float()/255.0                                  # (N, 1, 224, 224) in [0, 1]

    # We reduce the image dimensions using average pooling,
    # which allows us to perform the resizing through tensor operations.
    if size is not None and size<x.shape[-1]:
        x=F.adaptive_avg_pool2d(x,(size,size))                           # (N, 1, size, size)

    y=images.get_labels()

    splitter=PatientSplitter(data_config["ratios"],data_config["seed"])
    splits=splitter.split(images.get_image_ids(),y.tolist())

    resultR={"x":x,"y":y,"splits":splits,"feature_names":None}

    return resultR


# Our training experiment class

class TrainingExperiment:
    '''
        We use this class to train and evaluate all the models
        specified in our configuration file with different random seeds.

        We also save the evaluation results, summary table,
        loss curves and model checkpoints.

        We use the same class for our baseline models in Step 3
        and our CNN architectures in Step 4.

        We intentionally exclude the test sets from this process
        and reserve them for the final evaluation.
    '''

    def __init__(self, config):
        '''
            We initialize the experiment by storing a copy of
            the provided configuration, such as configs/train_cnn.json.
        '''

        self.__config=dict(config)

        # We store one dictionary of results for each model and seed combination.
        self.__results=[]

    def run(self):
        '''
            We execute the complete training experiment and return
            a dictionary summarizing the obtained results.
        '''

        config=self.__config

        # First, we load the dataset configuration.
        with open(config["data_config"]) as f:
            dataConfig=json.load(f)

        if config["data"]=="nipt":
            data=load_nipt(dataConfig)
        else:
            size=config.get("image_size",config.get("baseline_image_size"))
            data=load_ultrasound(dataConfig,size)

        x=data["x"]
        y=data["y"]
        train=data["splits"]["train"]
        val=data["splits"]["val"]

        print(f"Data: x {tuple(x.shape)} {x.dtype}, train {len(train)}, val {len(val)}")

        outFolder=config["out_folder"]
        os.makedirs(outFolder,exist_ok=True)

        # We save a copy of our configuration alongside the results.
        # This allows us to reconstruct the models during the final evaluation.
        with open(os.path.join(outFolder,"config.json"),"w") as f:
            json.dump(config,f,indent=2)

        evaluator=Evaluator()
        histories={}
        resultsPath=os.path.join(outFolder,"results.json")

        # We allow interrupted experiments to resume without repeating
        # training runs that have already been completed.
        self.__results=[]

        if config.get("resume",False) and os.path.exists(resultsPath):
            with open(resultsPath) as f:
                self.__results=json.load(f)
            print(f"Resuming: {len(self.__results)} finished runs found",flush=True)

        for r in self.__results:
            if "history" in r:
                histories[r["model"]]=r["history"]

        # We train and evaluate each model using every seed
        # specified in our configuration.
        for modelConfig in config["models"]:
            for seed in config["seeds"]:

                set_seed(seed)

                modelName=modelConfig.get("name",modelConfig["type"])
                checkpoint=os.path.join(outFolder,"checkpoints",f"{modelName}_seed{seed}.pt")

                # When resuming an experiment, we skip combinations
                # of models and seeds that have already been completed.
                done=[r for r in self.__results if r.get("config_name",r["model"])==modelName and r["seed"]==seed]

                if done:
                    print(f"{modelName}, seed {seed}: already done, skipped",flush=True)
                    continue

                print(f"Training {modelName}, seed {seed}...",flush=True)
                model=build_model(modelConfig,data["feature_names"],checkpoint)
                model.fit(x[train],y[train],x[val],y[val])

                # We evaluate our trained model on the validation set only.
                # The test sets remain reserved for the final evaluation.
                metrics=evaluator.evaluate(y[val],model.predict_proba(x[val]))

                result={"model":model.get_name(),"config_name":modelName,"seed":seed,"split":"val",
                        "balanced_accuracy":metrics["balanced_accuracy"],
                        "auc":metrics["auc"],
                        "confidence":metrics["confidence"],
                        "confusion_matrix":metrics["confusion_matrix"]}
                self.__results.append(result)

                print(f"  {model.get_name():28s} seed {seed}: "
                      f"balanced acc {metrics['balanced_accuracy']:.3f}  AUC {metrics['auc']:.3f}",flush=True)

                # We keep the training history of the first seed
                # to generate the training and validation loss curves.
                if seed==config["seeds"][0] and len(model.get_history())>0:
                    histories[model.get_name()]=model.get_history()
                    result["history"]=model.get_history()

                # We save our results after every completed run
                # to preserve our progress if training is interrupted.
                with open(resultsPath,"w") as f:
                    json.dump(self.__results,f,indent=2)

        table=self.summary_table()

        # Once all runs are completed, we save the summary table.
        # The individual results have already been saved during training.
        with open(os.path.join(outFolder,"table.md"),"w") as f:
            f.write(self.table_to_markdown(table))

        plots=[self.__plot_loss_curves(name,h,outFolder) for name,h in histories.items()]

        resultR={"table":table,"plots":plots}

        return resultR

    def summary_table(self):
        '''
            We group the experimental results according to the model.

            For each model, we use tensor operations to calculate
            the mean and standard deviation of balanced accuracy
            and AUC across the different seeds.

            This allows us to compare both the performance
            and the variability of our models.
        '''

        groups={}

        for r in self.__results:
            groups.setdefault(r["model"],[]).append(r)

        table=[]

        for name,rows in groups.items():
            bacc=torch.tensor([r["balanced_accuracy"] for r in rows])
            auc=torch.tensor([r["auc"] for r in rows])

            # We use unbiased=False to obtain a standard deviation
            # of zero instead of NaN when only one seed is available.
            table.append({"model":name,"seeds":len(rows),
                          "balanced_accuracy_mean":bacc.mean().item(),
                          "balanced_accuracy_std":bacc.std(unbiased=False).item(),
                          "auc_mean":auc.mean().item(),
                          "auc_std":auc.std(unbiased=False).item()})

        return table

    @staticmethod
    def table_to_markdown(table):
        '''
            We convert our summary table into Markdown format
            so that we can easily include the results in our
            README file or final report.
        '''

        lines=["| Model | Seeds | Balanced accuracy (val) | AUC (val) |",
               "|---|---|---|---|"]

        for row in table:
            lines.append(f"| {row['model']} | {row['seeds']} | "
                         f"{row['balanced_accuracy_mean']:.3f} ± {row['balanced_accuracy_std']:.3f} | "
                         f"{row['auc_mean']:.3f} ± {row['auc_std']:.3f} |")

        return "\n".join(lines)+"\n"

    @staticmethod
    def __plot_loss_curves(name, history, out_folder):
        '''
            We plot the training and validation loss curves
            of a given model across the epochs.

            These plots help us observe the learning behaviour
            of our models and identify possible signs of overfitting.
        '''

        epochs=[h["epoch"] for h in history]

        plt.figure(figsize=(5,4))
        plt.plot(epochs,[h["train_loss"] for h in history],label="Training loss")
        plt.plot(epochs,[h["val_loss"] for h in history],label="Validation loss")
        plt.xlabel("Epoch")
        plt.ylabel("Weighted BCE loss")
        plt.title(f"Loss curves: {name}")
        plt.legend()
        plt.tight_layout()

        path=os.path.join(out_folder,f"loss_{name.replace(' ','_')}.png")
        plt.savefig(path,dpi=120)
        plt.close()

        return path

    def get_results(self):
        '''
            We return a copy of the results list with a copy
            of each individual results dictionary.
        '''

        return [dict(r) for r in self.__results]


# We reuse the same experiment class for our baseline models in Step 3.
BaselineExperiment=TrainingExperiment
