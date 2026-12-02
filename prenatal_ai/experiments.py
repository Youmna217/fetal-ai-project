# Authors : Youmna Chalak, Miryam Harajly

# Step 3 and 4 : Training models from a JSON file (baselines and CNNs): every model x every seed,
#                results stored in a list of dictionaries, then a table (mean +- std over the seeds)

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


#My 1st function

def set_seed(seed):
    '''
        set_seed function fixes all the random generators, so a run can be repeated exactly.
    '''

    random.seed(seed)
    torch.manual_seed(seed)


#My 2nd function

def load_nipt(data_config):
    '''
        load_nipt function returns the NIPT data of the female fetuses as a dictionary:
        {"x": (N, F) float32, "y": (N,) int64, "splits": {"train": [...], ...}, "feature_names": [...]}
        The split is the same patient-level split as in step 1 (same seed).
    '''

    females=NIPTTable(data_config["csv_path"],data_config["encoding"]).load().female_only()

    x=females.get_features(data_config["features"])                     # (N, F)
    y=females.get_labels()                                              # (N,)

    splitter=PatientSplitter(data_config["ratios"],data_config["seed"])
    splits=splitter.split(females.get_patient_ids(),y.tolist())

    resultR={"x":x,"y":y,"splits":splits,"feature_names":list(data_config["features"])}

    return resultR


#My 3rd function

def load_ultrasound(data_config, size):
    '''
        load_ultrasound function returns the ultrasound training pool as a dictionary, like load_nipt.
        The images come from the cache of step 2 and are made smaller (size x size) for the baselines:
        a k-NN on 224 x 224 = 50,176 pixels would be slow and not better.
    '''

    catalog=UltrasoundCatalog(data_config["root"],data_config["sources"]).scan()
    pool=catalog.remove_leaks(data_config["train_sources"],data_config["test_sources"])
    images=UltrasoundImages(pool,data_config["image_size"],data_config["cache_path"]).load()

    x=images.get_images().float()/255.0                                  # (N, 1, 224, 224) in [0, 1]

    #I make the images smaller with an average pooling (a tensor operation)
    if size is not None and size<x.shape[-1]:
        x=F.adaptive_avg_pool2d(x,(size,size))                           # (N, 1, size, size)

    y=images.get_labels()

    splitter=PatientSplitter(data_config["ratios"],data_config["seed"])
    splits=splitter.split(images.get_image_ids(),y.tolist())

    resultR={"x":x,"y":y,"splits":splits,"feature_names":None}

    return resultR


#My 1st class

class TrainingExperiment:
    '''
        TrainingExperiment class trains and evaluates every model of the configuration
        with every seed, and saves the results, the table, the loss curves and the checkpoints.
        It is used for the baselines (step 3) and for the CNNs (step 4).
        The test set is NOT used here: it stays frozen until the final evaluation.
    '''

    def __init__(self, config):
        '''
            Constructor saves a copy of the configuration (for example configs/train_cnn.json).
        '''

        self.__config=dict(config)

        #The results: one dictionary per (model, seed)
        self.__results=[]

    def run(self):
        '''
            run method does all the experiment and returns a summary dictionary.
        '''

        config=self.__config

        #First i load the data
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

        #I keep a copy of the configuration next to the results (the final evaluation rebuilds the models from it)
        with open(os.path.join(outFolder,"config.json"),"w") as f:
            json.dump(config,f,indent=2)

        evaluator=Evaluator()
        histories={}
        self.__results=[]

        #Now i train and evaluate every model with every seed
        for modelConfig in config["models"]:
            for seed in config["seeds"]:

                set_seed(seed)

                modelName=modelConfig.get("name",modelConfig["type"])
                checkpoint=os.path.join(outFolder,"checkpoints",f"{modelName}_seed{seed}.pt")

                print(f"Training {modelName}, seed {seed}...",flush=True)
                model=build_model(modelConfig,data["feature_names"],checkpoint)
                model.fit(x[train],y[train],x[val],y[val])

                #I evaluate on the validation set (the test set stays frozen)
                metrics=evaluator.evaluate(y[val],model.predict_proba(x[val]))

                result={"model":model.get_name(),"seed":seed,"split":"val",
                        "balanced_accuracy":metrics["balanced_accuracy"],
                        "auc":metrics["auc"],
                        "confidence":metrics["confidence"],
                        "confusion_matrix":metrics["confusion_matrix"]}
                self.__results.append(result)

                print(f"  {model.get_name():28s} seed {seed}: "
                      f"balanced acc {metrics['balanced_accuracy']:.3f}  AUC {metrics['auc']:.3f}",flush=True)

                #I keep the history of the first seed for the loss curves
                if seed==config["seeds"][0] and len(model.get_history())>0:
                    histories[model.get_name()]=model.get_history()

        table=self.summary_table()

        #I save everything
        with open(os.path.join(outFolder,"results.json"),"w") as f:
            json.dump(self.__results,f,indent=2)

        with open(os.path.join(outFolder,"table.md"),"w") as f:
            f.write(self.table_to_markdown(table))

        plots=[self.__plot_loss_curves(name,h,outFolder) for name,h in histories.items()]

        resultR={"table":table,"plots":plots}

        return resultR

    def summary_table(self):
        '''
            summary_table method groups the results by model (dictionary) and computes
            the mean and the standard deviation over the seeds (tensors).
        '''

        groups={}

        for r in self.__results:
            groups.setdefault(r["model"],[]).append(r)

        table=[]

        for name,rows in groups.items():
            bacc=torch.tensor([r["balanced_accuracy"] for r in rows])
            auc=torch.tensor([r["auc"] for r in rows])

            #With one seed the standard deviation is 0 (unbiased=False avoids NaN)
            table.append({"model":name,"seeds":len(rows),
                          "balanced_accuracy_mean":bacc.mean().item(),
                          "balanced_accuracy_std":bacc.std(unbiased=False).item(),
                          "auc_mean":auc.mean().item(),
                          "auc_std":auc.std(unbiased=False).item()})

        return table

    @staticmethod
    def table_to_markdown(table):
        '''
            table_to_markdown function writes the table in Markdown, ready for the README or the report.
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
            __plot_loss_curves private method draws the training and validation loss of one model.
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
            get_results method returns a copy of the list of results.
        '''

        return [dict(r) for r in self.__results]


#The baselines of step 3 use the same class
BaselineExperiment=TrainingExperiment
