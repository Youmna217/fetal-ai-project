
# We test our Standardiser, Trainer and baseline classification models
# using small synthetic tensors and artificially generated NIPT data.
# This allows us to verify our implementations before conducting
# experiments on the real datasets.

import json

import torch

from prenatal_ai.experiments import BaselineExperiment
from prenatal_ai.models import KNNClassifier, ZScoreRule, build_model
from prenatal_ai.preprocessing import Standardiser
from tests.test_nipt_data import make_fake_csv


def test_standardiser_uses_training_stats_and_fills_nan():
    '''
        We verify that our Standardiser correctly handles missing
        values and computes its statistics from the training set only.

        We also check that the same training statistics are reused
        when transforming our validation data to prevent data leakage.
    '''

    train=torch.tensor([[1.0,10.0],[3.0,float("nan")],[5.0,20.0],[7.0,30.0]])
    s=Standardiser().fit(train)
    out=s.transform(train)

    # We verify that the missing value is replaced using the
    # median of the available values (10, 20, 30), which is 20.
    assert not torch.isnan(out).any()

    # We check that each standardised training feature has a mean of zero.
    assert torch.allclose(out.mean(dim=0),torch.zeros(2),atol=1e-6)

    # We verify that our validation data is transformed using
    # the training statistics rather than its own statistics.
    val=torch.tensor([[4.0,20.0]])                           # Our training means are 4 and 20
    assert torch.allclose(s.transform(val),torch.zeros(1,2),atol=1e-6)


def test_standardiser_images_one_value_per_channel():
    '''
        We verify that our Standardiser computes one mean value
        per image channel rather than one value per pixel.

        We also check that the resulting tensor dimensions
        are compatible with broadcasting.
    '''

    images=torch.rand(8,3,4,4)
    s=Standardiser().fit(images)
    assert s.get_mean().shape==(1,3,1,1)


def test_zscore_rule_decision():
    '''
        We verify that our Z-score screening rule correctly
        distinguishes positive and negative samples using
        the specified threshold of 3.

        We construct two examples with known expected decisions
        to test our implementation.
    '''

    x=torch.tensor([[0.5,1.0,3.2],[0.1,2.9,-1.0]])          # Our features are z13, z18 and z21
    p=ZScoreRule([0,1,2],3.0).predict_proba(x)
    assert (p>=0.5).tolist()==[True,False]


def test_knn_finds_the_right_class():
    '''
        We verify that our k-NN classifier correctly identifies
        the class of a sample based on its nearest neighbours.

        We construct two clearly separated groups of samples
        and use three nearest neighbours for classification.

        We expect each test sample to be assigned to its
        corresponding class with no ambiguity.
    '''

    x=torch.tensor([[0.0],[0.1],[0.2],[5.0],[5.1],[5.2]])
    y=torch.tensor([0,0,0,1,1,1])
    knn=KNNClassifier(3)
    knn.fit(x,y,x,y)
    p=knn.predict_proba(torch.tensor([[0.05],[5.05]]))
    assert p.tolist()==[0.0,1.0]


def test_logistic_learns_a_separable_problem():
    '''
        We test our logistic regression model on a simple
        linearly separable binary classification problem.

        We generate synthetic samples with two features
        and assign their labels according to the sign
        of the sum of these features.

        We verify that our model achieves an accuracy above 90%
        on the validation samples and that the training loss
        decreases throughout the training procedure.

        This test also allows us to verify that our training
        loop correctly updates the model parameters.
    '''

    # We fix the random seed to make our test reproducible.
    torch.manual_seed(0)
    x=torch.randn(200,2)
    y=(x[:,0]+x[:,1]>0).long()

    # We initialize our logistic regression model using
    # the specified training hyperparameters.
    model=build_model({"type":"logistic","lr":0.05,"epochs":60,"patience":10,"batch_size":32})

    # We use the first 150 samples for training and
    # the remaining 50 samples for validation.
    model.fit(x[:150],y[:150],x[150:],y[150:])

    # We compute the classification accuracy using a probability
    # threshold of 0.5 and verify that it exceeds 90%.
    accuracy=((model.predict_proba(x[150:])>=0.5).long()==y[150:]).float().mean().item()
    assert accuracy>0.9

    # We retrieve our training history and verify that the final
    # training loss is lower than the initial training loss.
    history=model.get_history()
    assert history[-1]["train_loss"]<history[0]["train_loss"]


def test_baseline_experiment_on_fake_nipt(tmp_path):
    '''
        We test our complete NIPT baseline experimental pipeline
        using an artificially generated dataset.

        We evaluate three baseline classification methods:

        - Our Z-score screening rule.
        - Our k-NN classifier.
        - Our logistic regression model.

        We repeat the experiments using two random seeds and
        verify that our pipeline produces the expected number
        of results and generates the corresponding Markdown table.
    '''

    # We prepare our synthetic NIPT dataset and define
    # the data splitting ratios and selected input features.
    dataConfig={"csv_path":str(make_fake_csv(tmp_path/"fake.csv")),"encoding":"gbk","seed":42,
                "ratios":{"train":0.5,"val":0.25,"test":0.25},
                "features":["z13","z18","z21","gest_week"]}

    # We save our data configuration in a temporary JSON file.
    with open(tmp_path/"data.json","w") as f:
        json.dump(dataConfig,f)

    # We configure our three baseline models and specify
    # the two random seeds used in our experiments.
    config={"task":"baselines","data":"nipt","data_config":str(tmp_path/"data.json"),"seeds":[0,1],
            "models":[{"type":"zscore_rule","columns":["z13","z18","z21"],"threshold":3},
                      {"type":"knn","k":3},
                      {"type":"logistic","lr":0.01,"epochs":5,"patience":3,"batch_size":8}],
            "out_folder":str(tmp_path/"results")}

    # We execute our baseline experiments and retrieve
    # the corresponding evaluation summary.
    experiment=BaselineExperiment(config)
    summary=experiment.run()

    # We expect six experimental results:
    # three baseline models evaluated using two random seeds.
    assert len(experiment.get_results())==6

    # We verify that all three baseline models appear
    # in our summary table in the expected order.
    assert [row["model"] for row in summary["table"]]==["z-score rule (Z>=3)","k-NN k=3","logistic regression"]

    # Finally, we verify that our results table has been
    # successfully generated and saved as a Markdown file.
    assert (tmp_path/"results"/"table.md").exists()