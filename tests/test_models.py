# Authors : Youmna Chalak, Miryam Harajly
# Tests for the Standardiser, the Trainer and the baseline models, on small toy tensors.

import json

import torch

from prenatal_ai.experiments import BaselineExperiment
from prenatal_ai.models import KNNClassifier, ZScoreRule, build_model
from prenatal_ai.preprocessing import Standardiser
from tests.test_nipt_data import make_fake_csv


def test_standardiser_uses_training_stats_and_fills_nan():
    train=torch.tensor([[1.0,10.0],[3.0,float("nan")],[5.0,20.0],[7.0,30.0]])
    s=Standardiser().fit(train)
    out=s.transform(train)
    assert not torch.isnan(out).any()                       #the NaN was filled with the median of 10, 20, 30 = 20
    assert torch.allclose(out.mean(dim=0),torch.zeros(2),atol=1e-6)

    #The validation data uses the TRAINING mean, not its own
    val=torch.tensor([[4.0,20.0]])                           #training means: 4 and 20
    assert torch.allclose(s.transform(val),torch.zeros(1,2),atol=1e-6)


def test_standardiser_images_one_value_per_channel():
    images=torch.rand(8,3,4,4)
    s=Standardiser().fit(images)
    assert s.get_mean().shape==(1,3,1,1)


def test_zscore_rule_decision():
    x=torch.tensor([[0.5,1.0,3.2],[0.1,2.9,-1.0]])          #columns: z13, z18, z21
    p=ZScoreRule([0,1,2],3.0).predict_proba(x)
    assert (p>=0.5).tolist()==[True,False]


def test_knn_finds_the_right_class():
    x=torch.tensor([[0.0],[0.1],[0.2],[5.0],[5.1],[5.2]])
    y=torch.tensor([0,0,0,1,1,1])
    knn=KNNClassifier(3)
    knn.fit(x,y,x,y)
    p=knn.predict_proba(torch.tensor([[0.05],[5.05]]))
    assert p.tolist()==[0.0,1.0]


def test_logistic_learns_a_separable_problem():
    torch.manual_seed(0)
    x=torch.randn(200,2)
    y=(x[:,0]+x[:,1]>0).long()
    model=build_model({"type":"logistic","lr":0.05,"epochs":60,"patience":10,"batch_size":32})
    model.fit(x[:150],y[:150],x[150:],y[150:])
    accuracy=((model.predict_proba(x[150:])>=0.5).long()==y[150:]).float().mean().item()
    assert accuracy>0.9
    history=model.get_history()
    assert history[-1]["train_loss"]<history[0]["train_loss"]     #the loss goes down


def test_baseline_experiment_on_fake_nipt(tmp_path):
    dataConfig={"csv_path":str(make_fake_csv(tmp_path/"fake.csv")),"encoding":"gbk","seed":42,
                "ratios":{"train":0.5,"val":0.25,"test":0.25},
                "features":["z13","z18","z21","gest_week"]}
    with open(tmp_path/"data.json","w") as f:
        json.dump(dataConfig,f)

    config={"task":"baselines","data":"nipt","data_config":str(tmp_path/"data.json"),"seeds":[0,1],
            "models":[{"type":"zscore_rule","columns":["z13","z18","z21"],"threshold":3},
                      {"type":"knn","k":3},
                      {"type":"logistic","lr":0.01,"epochs":5,"patience":3,"batch_size":8}],
            "out_folder":str(tmp_path/"results")}
    experiment=BaselineExperiment(config)
    summary=experiment.run()

    assert len(experiment.get_results())==6                      #3 models x 2 seeds
    assert [row["model"] for row in summary["table"]]==["z-score rule (Z>=3)","k-NN k=3","logistic regression"]
    assert (tmp_path/"results"/"table.md").exists()
