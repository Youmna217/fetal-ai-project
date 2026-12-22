# Step 5: Final evaluation of our models.
# At this stage, we use the test sets for the first and only time.
#
# We evaluate:
# - All our trained networks (4 networks x 3 seeds) and baseline models.
# - Both the internal and external test sets (another hospital branch).
# - Clean images and the seven degradations defined before training.
#
# Finally, we verify our hypothesis, generate the results tables,
# plot the robustness curves and perform an error analysis.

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

# We use a fixed seed for the degradations to ensure that all our
# models are evaluated on exactly the same degraded images.
DEGRADATION_SEED=1234


# Our prediction function

def predict_with_network(network, x, batch_size=32):
    '''
        We use this function to obtain the predicted probabilities
        of a trained network as a tensor of shape (N,).

        We provide the original input values since the network
        performs the standardisation internally.
    '''

    results=[]

    with torch.no_grad():
        for start in range(0,x.shape[0],batch_size):
            results.append(torch.sigmoid(network(x[start:start+batch_size])))

    resultR=torch.cat(results)

    return resultR


# Computing the mean and standard deviation

def mean_std(values):
    '''
        We use tensor operations to calculate the mean and
        standard deviation of a list of numerical values.
    '''

    t=torch.tensor(values,dtype=torch.float32)

    return t.mean().item(),t.std(unbiased=False).item()


# Naming the degradation columns

def column_name(info):
    '''
        We generate a column name for each degradation in our
        results tables, such as "clean", "noise 0.1" or "blur 5".
    '''

    return "clean" if info["type"]=="clean" else f"{info['type']} {info['level']}"


# Our final evaluation class

class FinalEvaluation:
    '''
        We use this class to perform the final evaluation of our project
        based on the parameters specified in our JSON configuration file
        (configs/final_evaluation.json).

        We save all the generated tables, evaluation results and plots
        in the same output folder.
    '''

    def __init__(self, config):
        '''
            We initialize the evaluation by storing a copy
            of the provided configuration.
        '''

        self.__config=dict(config)

        # We store one dictionary for each combination of model,
        # seed, test set and degradation.
        self.__results=[]

    # ------------------------------------------------------------------ main steps

    def run(self):
        '''
            We execute the complete final evaluation procedure
            and return a dictionary summarizing our results.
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

        # First, we load our training pool for the baseline models,
        # along with the internal and external test sets.
        print("Loading the images...",flush=True)
        train,testSets=self.__load_images(dataConfig)

        # We evaluate each of our previously trained networks.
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

        # We retrain our ultrasound baseline models since their training
        # is relatively fast, and evaluate them under the same conditions
        # as our trained networks.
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

        # We save the individual evaluation results before generating
        # our summary tables, robustness plots and error analysis.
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
            We load our ultrasound training pool together with its
            training and validation splits.

            We also return a dictionary containing the test sets,
            where each test set is represented by its images,
            labels and image identifiers.

            Our images are represented as float tensors of shape
            (N, 1, 224, 224), with pixel values in [0, 1].
        '''

        catalog=UltrasoundCatalog(data_config["root"],data_config["sources"]).scan()
        size=data_config["image_size"]
        cacheFolder=os.path.dirname(data_config["cache_path"])

        # We reuse the same training images, cache and splitting
        # procedure as in our training experiments.
        pool=catalog.remove_leaks(data_config["train_sources"],data_config["test_sources"])
        poolImages=UltrasoundImages(pool,size,data_config["cache_path"]).load()
        y=poolImages.get_labels()
        splits=PatientSplitter(data_config["ratios"],data_config["seed"]).split(poolImages.get_image_ids(),y.tolist())

        train={"x":poolImages.get_images().float()/255.0,"y":y,
               "train":splits["train"],"val":splits["val"]}

        # We store each test set in a separate cache file.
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
            We evaluate a given model on every test set and
            under every degradation condition.

            For each combination, we calculate our evaluation metrics
            and append a dictionary containing the results.
        '''

        evaluator=Evaluator()

        for testName,test in test_sets.items():
            for degradation in degradations:

                # We reset the degradation seed for every model
                # to ensure a fair comparison on identical degraded images.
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
            We retrieve the evaluation results that satisfy all
            the specified conditions.

            For example, __select(model="resnet18", type="clean")
            retrieves the results of ResNet18 on clean images.
        '''

        return [r for r in self.__results if all(r[k]==v for k,v in conditions.items())]

    def __model_names(self):
        '''
            We retrieve the names of our evaluated models
            while preserving their original order of appearance.
        '''

        names=[]

        for r in self.__results:
            if r["model"] not in names:
                names.append(r["model"])

        return names

    def clean_table(self):
        '''
            We generate a summary table of our models' performance
            on clean ultrasound images.

            For each model and test set, we calculate the mean
            and standard deviation of balanced accuracy and AUC
            across the different seeds.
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
            We generate a robustness table containing one row
            per model and one column per degradation condition.

            Each value corresponds to the mean balanced accuracy
            across the seeds on the selected test set.

            By default, we use the internal test set for this comparison.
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
            We evaluate the hypothesis defined in our project proposal
            before conducting the experiments:

            The augmented model should experience a decrease in balanced
            accuracy that is at least 5 percentage points smaller than
            that of the model trained without augmentation.

            We define the performance drop as:

            Drop = clean balanced accuracy - mean degraded balanced accuracy.

            We calculate this drop for each seed and then compute
            its mean and standard deviation.

            We distinguish between two categories of degradations:
            - Seen degradations: noise and blur, which we included
              in our training augmentation.
            - Unseen degradation: contrast reduction, which we
              intentionally excluded from training.

            This distinction allows us to investigate whether the
            robustness acquired during training also generalizes
            to a previously unseen degradation.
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

                # We express the difference in percentage points.
                # A positive value indicates that our augmented model
                # experiences a smaller performance drop.
                difference=100*(drops[normal][0]-drops[augmented][0])
                row[group]={"drop_normal":drops[normal],"drop_augmented":drops[augmented],
                            "difference_points":difference,
                            "hypothesis_confirmed":bool(difference>=5)}

            resultR.append(row)

        return resultR

    @staticmethod
    def tables_to_markdown(summary, degradations):
        '''
            We convert our three summary tables into Markdown format
            so that we can include them directly in our README
            and final project report.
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
            We calculate the mean and standard deviation of a selected
            evaluation metric for each level of a given degradation.

            We always include the performance on clean images
            as the first point of our curves to provide a reference.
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
            We generate a separate subplot for each degradation type
            and represent each model using a different curve.

            We include error bars corresponding to the standard
            deviation across the seeds to visualize the variability
            of our experimental results.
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
            We plot balanced accuracy against the degradation level
            to compare the robustness of our different models.

            These curves allow us to observe how classification
            performance changes as image quality decreases.
        '''

        return self.__plot_by_type(degradations,"balanced_accuracy","Balanced accuracy",
                                   "Robustness on the internal test set (mean ± std over 3 seeds)",
                                   "robustness_curves.png",out_folder)

    def __plot_confidence(self, degradations, out_folder):
        '''
            We plot the mean probability assigned to the predicted
            class against the degradation level.

            Our objective is to investigate whether the confidence
            of our models decreases as the input images become
            more degraded.
        '''

        return self.__plot_by_type(degradations,"confidence","Mean confidence",
                                   "Confidence on the internal test set (mean ± std over 3 seeds)",
                                   "confidence_curves.png",out_folder)

    # ------------------------------------------------------------------ error analysis

    def __error_analysis(self, settings, train_config, train, test_sets, out_folder):
        '''
            We perform a qualitative error analysis by examining
            the incorrect predictions of a selected model on
            clean images from our internal test set.

            For each displayed image, we include its actual class
            and the predicted probability of the standard class.

            This allows us to investigate possible reasons behind
            the incorrect predictions, such as the presence of text
            or small insets within the ultrasound images.

            We also use this analysis to identify potential signs
            of shortcut learning, where the model relies on irrelevant
            visual features instead of meaningful ultrasound characteristics.
        '''

        modelConfig=[m for m in train_config["models"] if m.get("name",m["type"])==settings["model"]][0]
        checkpoint=os.path.join(self.__config["train_folder"],"checkpoints",
                                f"{settings['model']}_seed{settings['seed']}.pt")
        network=load_network(modelConfig,checkpoint,tuple(train["x"].shape[1:]))

        test=test_sets["internal_test"]
        probs=predict_with_network(network,test["x"])
        wrong=((probs>=0.5).long()!=test["y"]).nonzero().view(-1)        # Indices of the incorrect predictions

        # We save the list of incorrect predictions, including
        # the image identifiers, actual labels and predicted probabilities,
        # for further analysis in our report.
        mistakes=[{"image":test["ids"][i],"true":"standard" if test["y"][i]==1 else "non-standard",
                   "prob_standard":round(probs[i].item(),3)} for i in wrong.tolist()]

        with open(os.path.join(out_folder,"mistakes.json"),"w") as f:
            json.dump(mistakes,f,indent=2)

        # We display up to 16 incorrectly classified ultrasound images
        # to visually investigate the errors made by our model.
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
            As the final step of our NIPT data audit, we evaluate
            our NIPT models on the previously reserved test set.

            We perform this evaluation only during the final
            evaluation stage of our project.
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

        # We group our NIPT evaluation results by model and calculate
        # the mean and standard deviation of the evaluation metrics
        # across the different seeds.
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
            We return a copy of our results list, including
            a copy of each individual results dictionary.
        '''

        return [dict(r) for r in self.__results]