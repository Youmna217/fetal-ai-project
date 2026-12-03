# Authors : Youmna Chalak, Miryam Harajly

# Step 5 : The FINAL evaluation. The test sets are used here for the first and only time.
#          - every trained network (4 networks x 3 seeds) and the baselines
#          - on the Internal Test Set and on the External Test Set (another hospital branch)
#          - on clean images and on the 7 degradations fixed before training
#          Then: the hypothesis check, the result tables, the robustness plots and the error analysis.

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F

from prenatal_ai.degradations import build_degradation
from prenatal_ai.evaluation import Evaluator
from prenatal_ai.experiments import load_nipt, set_seed
from prenatal_ai.models import build_model, load_network
from prenatal_ai.splitting import PatientSplitter
from prenatal_ai.ultrasound_data import UltrasoundCatalog, UltrasoundImages

#The noise of the degradations is always drawn with this seed, so every model sees the SAME degraded images
DEGRADATION_SEED=1234


#My 1st function

def predict_with_network(network, x, batch_size=32):
    '''
        predict_with_network function returns the probabilities of a trained network, shape (N,).
        x has the raw values (the network standardises them itself).
    '''

    results=[]

    with torch.no_grad():
        for start in range(0,x.shape[0],batch_size):
            results.append(torch.sigmoid(network(x[start:start+batch_size])))

    resultR=torch.cat(results)

    return resultR


#My 2nd function

def mean_std(values):
    '''
        mean_std function returns the mean and the standard deviation of a list of numbers (tensors).
    '''

    t=torch.tensor(values,dtype=torch.float32)

    return t.mean().item(),t.std(unbiased=False).item()


#My 3rd function

def column_name(info):
    '''
        column_name function gives the table column of a degradation: "clean", "noise 0.1", "blur 5"...
    '''

    return "clean" if info["type"]=="clean" else f"{info['type']} {info['level']}"


#My 1st class

class FinalEvaluation:
    '''
        FinalEvaluation class runs the final evaluation of the project from a JSON configuration
        (configs/final_evaluation.json) and saves all the tables and plots in one folder.
    '''

    def __init__(self, config):
        '''
            Constructor saves a copy of the configuration.
        '''

        self.__config=dict(config)

        #One dictionary per (model, seed, test set, degradation)
        self.__results=[]

    # ------------------------------------------------------------------ main steps
    def run(self):
        '''
            run method does the whole final evaluation and returns a summary dictionary.
        '''

        config=self.__config
        outFolder=config["out_folder"]
        os.makedirs(outFolder,exist_ok=True)

        with open(config["data_config"]) as f:
            dataConfig=json.load(f)

        with open(config["degradations_config"]) as f:
            degradations=[build_degradation(d) for d in json.load(f)["images"]]

        with open(os.path.join(config["train_folder"],"config.json")) as f:
            trainConfig=json.load(f)

        #First i load the training pool (for the baselines) and the test sets
        print("Loading the images...",flush=True)
        train,testSets=self.__load_images(dataConfig)

        #Now i evaluate every trained network
        self.__results=[]

        for modelConfig in trainConfig["models"]:
            for seed in trainConfig["seeds"]:

                name=modelConfig.get("name",modelConfig["type"])
                checkpoint=os.path.join(config["train_folder"],"checkpoints",f"{name}_seed{seed}.pt")

                if not os.path.exists(checkpoint):
                    print(f"  missing checkpoint, skipped: {checkpoint}")
                    continue

                print(f"Evaluating {name}, seed {seed}...",flush=True)
                network=load_network(modelConfig,checkpoint,tuple(train["x"].shape[1:]))
                self.__evaluate(name,seed,lambda x:predict_with_network(network,x),testSets,degradations)

        #I retrain the image baselines (they are fast) and evaluate them the same way
        size=config.get("baseline_image_size",32)

        for modelConfig in config.get("baselines",[]):
            for seed in trainConfig["seeds"]:

                set_seed(seed)
                model=build_model(modelConfig)
                xSmall=F.adaptive_avg_pool2d(train["x"],(size,size))
                model.fit(xSmall[train["train"]],train["y"][train["train"]],
                          xSmall[train["val"]],train["y"][train["val"]])

                print(f"Evaluating baseline {model.get_name()}, seed {seed}...",flush=True)
                predictor=lambda x,m=model:m.predict_proba(F.adaptive_avg_pool2d(x,(size,size)))
                self.__evaluate(model.get_name(),seed,predictor,testSets,degradations)

        #I save the raw results, then build the tables, the plots and the error analysis
        with open(os.path.join(outFolder,"results.json"),"w") as f:
            json.dump(self.__results,f,indent=2)

        summary={"clean_table":self.clean_table(),
                 "robustness_table":self.robustness_table(degradations),
                 "hypothesis":self.hypothesis_check(config["pairs"],degradations)}

        with open(os.path.join(outFolder,"tables.md"),"w",encoding="utf-8") as f:
            f.write(self.tables_to_markdown(summary,degradations))

        summary["plots"]=[self.__plot_robustness(degradations,outFolder),
                          self.__plot_confidence(degradations,outFolder)]

        if "error_analysis" in config:
            summary["plots"].append(self.__error_analysis(config["error_analysis"],trainConfig,
                                                          train,testSets,outFolder))

        if "nipt" in config:
            summary["nipt_test"]=self.__nipt_test(config["nipt"],outFolder)

        return summary

    def __load_images(self, data_config):
        '''
            __load_images private method returns the training pool (with its train / val split)
            and a dictionary of the test sets: name -> {"x", "y", "ids"}.
            The images are float values in [0, 1], shape (N, 1, 224, 224).
        '''

        catalog=UltrasoundCatalog(data_config["root"],data_config["sources"]).scan()
        size=data_config["image_size"]
        cacheFolder=os.path.dirname(data_config["cache_path"])

        #The training pool: same images, same cache and same split as in the training
        pool=catalog.remove_leaks(data_config["train_sources"],data_config["test_sources"])
        poolImages=UltrasoundImages(pool,size,data_config["cache_path"]).load()
        y=poolImages.get_labels()
        splits=PatientSplitter(data_config["ratios"],data_config["seed"]).split(poolImages.get_image_ids(),y.tolist())

        train={"x":poolImages.get_images().float()/255.0,"y":y,
               "train":splits["train"],"val":splits["val"]}

        #The test sets: each one gets its own cache file
        testSets={}

        for name in data_config["test_sources"]:
            images=UltrasoundImages(catalog.get_records([name]),size,
                                    os.path.join(cacheFolder,f"{name}_{size}.pt")).load()
            testSets[name]={"x":images.get_images().float()/255.0,
                            "y":images.get_labels(),
                            "ids":images.get_image_ids()}

        return train,testSets

    def __evaluate(self, name, seed, predictor, test_sets, degradations):
        '''
            __evaluate private method evaluates one model on every test set and every degradation,
            and adds one dictionary per case to the results list.
        '''

        evaluator=Evaluator()

        for testName,test in test_sets.items():
            for degradation in degradations:

                #Same seed for every model: they all see exactly the same degraded images
                torch.manual_seed(DEGRADATION_SEED)
                x=degradation(test["x"])

                metrics=evaluator.evaluate(test["y"],predictor(x))

                self.__results.append({"model":name,"seed":seed,"test_set":testName,
                                       **degradation.describe(),
                                       "balanced_accuracy":metrics["balanced_accuracy"],
                                       "auc":metrics["auc"],
                                       "confidence":metrics["confidence"],
                                       "confusion_matrix":metrics["confusion_matrix"]})

    # ------------------------------------------------------------------ tables
    def __select(self, **conditions):
        '''
            __select private method returns the results that match all the conditions,
            for example __select(model="resnet18", type="clean").
        '''

        return [r for r in self.__results if all(r[k]==v for k,v in conditions.items())]

    def __model_names(self):
        '''
            __model_names private method returns the model names in their first order of appearance.
        '''

        names=[]

        for r in self.__results:
            if r["model"] not in names:
                names.append(r["model"])

        return names

    def clean_table(self):
        '''
            clean_table method: one row per model with the mean and std over the seeds,
            on clean images, for each test set.
        '''

        table=[]

        for name in self.__model_names():
            row={"model":name}

            for testName in sorted({r["test_set"] for r in self.__results}):
                rows=self.__select(model=name,test_set=testName,type="clean")
                row[testName]={"balanced_accuracy":mean_std([r["balanced_accuracy"] for r in rows]),
                               "auc":mean_std([r["auc"] for r in rows])}

            table.append(row)

        return table

    def robustness_table(self, degradations, test_set="internal_test"):
        '''
            robustness_table method: one row per model, one column per degradation
            (mean balanced accuracy over the seeds), on the internal test set.
        '''

        table=[]

        for name in self.__model_names():
            row={"model":name}

            for d in degradations:
                info=d.describe()
                rows=self.__select(model=name,test_set=test_set,type=info["type"],level=info["level"])
                row[column_name(info)]=mean_std([r["balanced_accuracy"] for r in rows])[0]

            table.append(row)

        return table

    def hypothesis_check(self, pairs, degradations, test_set="internal_test"):
        '''
            hypothesis_check method tests the hypothesis written before the experiments:
            "the augmented model loses at least 5 points less balanced accuracy on degraded data".
            Drop = clean balanced accuracy - mean balanced accuracy on the degraded images,
            computed for each seed, then averaged.
            "seen" = noise and blur (used in the training augmentation),
            "unseen" = contrast (never used in training).
        '''

        seenTypes={"noise","blur"}
        resultR=[]

        for normal,augmented in pairs:
            row={"pair":f"{normal} vs {augmented}"}

            for group,types in [("seen",seenTypes),("unseen",{"contrast"})]:
                drops={}

                for name in (normal,augmented):
                    seedDrops=[]

                    for seed in sorted({r["seed"] for r in self.__select(model=name)}):
                        clean=self.__select(model=name,seed=seed,test_set=test_set,type="clean")
                        degraded=[r["balanced_accuracy"] for r in self.__select(model=name,seed=seed,test_set=test_set)
                                  if r["type"] in types]

                        if clean and degraded:
                            seedDrops.append(clean[0]["balanced_accuracy"]-sum(degraded)/len(degraded))

                    drops[name]=mean_std(seedDrops) if seedDrops else (float("nan"),float("nan"))

                #The difference in percentage points: positive = the augmented model loses less
                difference=100*(drops[normal][0]-drops[augmented][0])
                row[group]={"drop_normal":drops[normal],"drop_augmented":drops[augmented],
                            "difference_points":difference,
                            "hypothesis_confirmed":bool(difference>=5)}

            resultR.append(row)

        return resultR

    @staticmethod
    def tables_to_markdown(summary, degradations):
        '''
            tables_to_markdown function writes the 3 tables in Markdown, ready for the README and the report.
        '''

        lines=["## Clean test images (mean ± std over the seeds)","",
               "| Model | Internal bal. acc. | Internal AUC | External bal. acc. | External AUC |",
               "|---|---|---|---|---|"]

        for row in summary["clean_table"]:
            cells=[]

            for testName in ["internal_test","external_test"]:
                if testName in row:
                    b=row[testName]["balanced_accuracy"]
                    a=row[testName]["auc"]
                    cells+= [f"{b[0]:.3f} ± {b[1]:.3f}",f"{a[0]:.3f} ± {a[1]:.3f}"]
                else:
                    cells+=["-","-"]

            lines.append(f"| {row['model']} | "+" | ".join(cells)+" |")

        names=[column_name(d.describe()) for d in degradations]

        lines+=["","## Robustness: balanced accuracy on the internal test set (mean over the seeds)","",
                "| Model | "+" | ".join(names)+" |",
                "|---|"+"---|"*len(names)]

        for row in summary["robustness_table"]:
            lines.append(f"| {row['model']} | "+" | ".join(f"{row[n]:.3f}" for n in names)+" |")

        lines+=["","## Hypothesis check (drop = clean - degraded balanced accuracy, internal test set)","",
                "| Pair | Degradations | Drop normal | Drop augmented | Difference (points) | ≥ 5 points? |",
                "|---|---|---|---|---|---|"]

        for row in summary["hypothesis"]:
            for group,label in [("seen","noise + blur (seen)"),("unseen","contrast (unseen)")]:
                h=row[group]
                lines.append(f"| {row['pair']} | {label} | {100*h['drop_normal'][0]:.1f} ± {100*h['drop_normal'][1]:.1f} | "
                             f"{100*h['drop_augmented'][0]:.1f} ± {100*h['drop_augmented'][1]:.1f} | "
                             f"{h['difference_points']:.1f} | {'yes' if h['hypothesis_confirmed'] else 'no'} |")

        return "\n".join(lines)+"\n"

    # ------------------------------------------------------------------ plots
    def __curve(self, name, kind, levels, metric, test_set="internal_test"):
        '''
            __curve private method returns the mean and std of a metric for each level of one degradation type.
            The first point is always the clean images.
        '''

        means=[]
        stds=[]

        for level in levels:
            if level is None:
                rows=self.__select(model=name,test_set=test_set,type="clean")
            else:
                rows=self.__select(model=name,test_set=test_set,type=kind,level=level)

            m,s=mean_std([r[metric] for r in rows])
            means.append(m)
            stds.append(s)

        return means,stds

    def __plot_by_type(self, degradations, metric, ylabel, title, filename, out_folder):
        '''
            __plot_by_type private method draws one subplot per degradation type, one line per model.
        '''

        types=[]

        for d in degradations:
            t=d.describe()["type"]
            if t!="clean" and t not in types:
                types.append(t)

        fig,axes=plt.subplots(1,len(types),figsize=(4.5*len(types),4),squeeze=False)

        for ax,kind in zip(axes[0],types):
            levels=[d.describe()["level"] for d in degradations if d.describe()["type"]==kind]
            labels=["clean"]+[str(level) for level in levels]

            for name in self.__model_names():
                means,stds=self.__curve(name,kind,[None]+levels,metric)
                ax.errorbar(range(len(labels)),means,yerr=stds,marker="o",capsize=3,label=name)

            ax.set_xticks(range(len(labels)))
            ax.set_xticklabels(labels)
            ax.set_xlabel(f"{kind} level")
            ax.set_ylabel(ylabel)
            ax.set_title(kind)

        axes[0][0].legend(fontsize=7)
        fig.suptitle(title)
        plt.tight_layout()

        path=os.path.join(out_folder,filename)
        plt.savefig(path,dpi=120)
        plt.close()

        return path

    def __plot_robustness(self, degradations, out_folder):
        '''
            __plot_robustness private method: balanced accuracy against the degradation level.
        '''

        return self.__plot_by_type(degradations,"balanced_accuracy","Balanced accuracy",
                                   "Robustness on the internal test set (mean ± std over 3 seeds)",
                                   "robustness_curves.png",out_folder)

    def __plot_confidence(self, degradations, out_folder):
        '''
            __plot_confidence private method: confidence (mean probability of the chosen class)
            against the degradation level.
        '''

        return self.__plot_by_type(degradations,"confidence","Mean confidence",
                                   "Confidence on the internal test set (mean ± std over 3 seeds)",
                                   "confidence_curves.png",out_folder)

    # ------------------------------------------------------------------ error analysis
    def __error_analysis(self, settings, train_config, train, test_sets, out_folder):
        '''
            __error_analysis private method shows the wrong predictions of one model on the
            internal test set (clean images), with the true class and the predicted probability.
            We look at these images to see WHY the model is wrong (for example text or small
            insets on the image: shortcut learning).
        '''

        modelConfig=[m for m in train_config["models"] if m.get("name",m["type"])==settings["model"]][0]
        checkpoint=os.path.join(self.__config["train_folder"],"checkpoints",
                                f"{settings['model']}_seed{settings['seed']}.pt")
        network=load_network(modelConfig,checkpoint,tuple(train["x"].shape[1:]))

        test=test_sets["internal_test"]
        probs=predict_with_network(network,test["x"])
        wrong=((probs>=0.5).long()!=test["y"]).nonzero().view(-1)        #positions of the mistakes

        #I save the list of mistakes (for the report)
        mistakes=[{"image":test["ids"][i],"true":"standard" if test["y"][i]==1 else "non-standard",
                   "prob_standard":round(probs[i].item(),3)} for i in wrong.tolist()]

        with open(os.path.join(out_folder,"mistakes.json"),"w") as f:
            json.dump(mistakes,f,indent=2)

        #Now i draw up to 16 wrong images
        shown=wrong[:16].tolist()
        columns=4
        rows=max(1,(len(shown)+columns-1)//columns)
        fig,axes=plt.subplots(rows,columns,figsize=(3*columns,3.3*rows),squeeze=False)

        for k,ax in enumerate(axes.flatten()):
            ax.axis("off")

            if k<len(shown):
                i=shown[k]
                ax.imshow(test["x"][i,0].numpy(),cmap="gray",vmin=0,vmax=1)
                truth="standard" if test["y"][i]==1 else "non-standard"
                ax.set_title(f"true: {truth}\nP(standard) = {probs[i]:.2f}",fontsize=8)

        fig.suptitle(f"Mistakes of {settings['model']} (seed {settings['seed']}) on the internal test set: "
                     f"{len(mistakes)} of {len(test['y'])}")
        plt.tight_layout()

        path=os.path.join(out_folder,"mistakes.png")
        plt.savefig(path,dpi=110)
        plt.close()

        return path

    # ------------------------------------------------------------------ NIPT audit
    def __nipt_test(self, settings, out_folder):
        '''
            __nipt_test private method evaluates the NIPT models ONCE on the NIPT test set
            (the last step of the data audit).
        '''

        with open(settings["data_config"]) as f:
            dataConfig=json.load(f)

        data=load_nipt(dataConfig)
        x,y,s=data["x"],data["y"],data["splits"]
        evaluator=Evaluator()
        rows=[]

        for modelConfig in settings["models"]:
            for seed in settings["seeds"]:
                set_seed(seed)
                model=build_model(modelConfig,data["feature_names"])
                model.fit(x[s["train"]],y[s["train"]],x[s["val"]],y[s["val"]])
                metrics=evaluator.evaluate(y[s["test"]],model.predict_proba(x[s["test"]]))
                rows.append({"model":model.get_name(),"seed":seed,
                             "balanced_accuracy":metrics["balanced_accuracy"],"auc":metrics["auc"]})

        #I group by model (dictionary) and compute mean and std
        groups={}

        for r in rows:
            groups.setdefault(r["model"],[]).append(r)

        table=[{"model":name,
                "balanced_accuracy":mean_std([r["balanced_accuracy"] for r in g]),
                "auc":mean_std([r["auc"] for r in g])} for name,g in groups.items()]

        with open(os.path.join(out_folder,"nipt_test.json"),"w") as f:
            json.dump({"rows":rows,"table":table},f,indent=2)

        return table

    def get_results(self):
        '''
            get_results method returns a copy of the list of results.
        '''

        return [dict(r) for r in self.__results]
