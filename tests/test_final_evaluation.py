# Authors : Youmna Chalak, Miryam Harajly

# We test our complete experimental pipeline using artificially
# generated data before applying it to our real datasets.
# This integration test covers model training, checkpoint saving,
# robustness testing and final evaluation.

import json

from prenatal_ai.experiments import TrainingExperiment
from prenatal_ai.final_evaluation import FinalEvaluation
from tests.test_nipt_data import make_fake_csv
from tests.test_ultrasound_data import SOURCES, make_fake_folder


def test_training_then_final_evaluation(tmp_path):
    '''
        We verify that the different components of our project
        work correctly together throughout the experimental pipeline.

        We generate artificial ultrasound and NIPT datasets,
        train our models, save their checkpoints and perform
        the final evaluation under different degradation conditions.

        We also verify that our pipeline generates the expected
        evaluation results, hypothesis analysis, plots and tables.
    '''

    # We generate artificial data and prepare our configurations.
    # We use small images to reduce the computational cost
    # and keep our integration test fast.
    root=make_fake_folder(tmp_path/"us")
    dataConfig={"task":"ultrasound_data","root":str(root),"sources":SOURCES,
                "train_sources":["set1","set2"],"test_sources":["internal_test","external_test"],
                "image_size":32,"cache_path":str(tmp_path/"cache"/"train.pt"),
                "seed":42,"ratios":{"train":0.8,"val":0.2},"out_folder":str(tmp_path/"results")}

    # We define the four image conditions used in our robustness tests:
    # clean images, Gaussian noise, Gaussian blur and contrast reduction.
    degradations={"images":[{"type":"clean"},{"type":"noise","level":0.1},
                            {"type":"blur","level":3},{"type":"contrast","level":0.5}]}

    # We prepare a small artificial NIPT dataset to verify
    # the secondary screening component of our project.
    niptConfig={"csv_path":str(make_fake_csv(tmp_path/"fake.csv")),"encoding":"gbk","seed":42,
                "ratios":{"train":0.5,"val":0.25,"test":0.25},"features":["z13","z18","z21","gest_week"]}

    # We save our configurations as temporary JSON files,
    # following the same structure used in our real experiments.
    for name,content in [("data.json",dataConfig),("deg.json",degradations),("nipt.json",niptConfig)]:
        with open(tmp_path/name,"w") as f:
            json.dump(content,f)

    # We use a lightweight training configuration with only one epoch
    # to verify our pipeline without performing lengthy training.
    small={"lr":0.01,"epochs":1,"patience":1,"batch_size":8}

    # We train two CNN models using two different random seeds.
    # One model is trained without augmentation, while the other
    # is trained with augmentation to test our comparison procedure.
    trainConfig={"task":"train","data":"ultrasound","data_config":str(tmp_path/"data.json"),"image_size":32,
                 "seeds":[0,1],
                 "models":[{"type":"small_cnn","name":"cnn","augment":False,**small},
                           {"type":"small_cnn","name":"cnn_aug","augment":True,**small}],
                 "out_folder":str(tmp_path/"train")}
    TrainingExperiment(trainConfig).run()

    # We configure our final evaluation using the trained CNN models,
    # a k-NN baseline and the different image degradation conditions.
    #
    # We also include our hypothesis comparison, error analysis
    # and NIPT evaluation based on the Z-score screening rule.
    finalConfig={"task":"final_evaluation","data_config":str(tmp_path/"data.json"),
                 "degradations_config":str(tmp_path/"deg.json"),"train_folder":str(tmp_path/"train"),
                 "baseline_image_size":8,"baselines":[{"type":"knn","k":3}],
                 "pairs":[["cnn","cnn_aug"]],"error_analysis":{"model":"cnn_aug","seed":0},
                 "nipt":{"data_config":str(tmp_path/"nipt.json"),"seeds":[0],
                         "models":[{"type":"zscore_rule","columns":["z13","z18","z21"],"threshold":3}]},
                 "out_folder":str(tmp_path/"final")}
    evaluation=FinalEvaluation(finalConfig)
    summary=evaluation.run()

    # We verify that our evaluation produces the expected number
    # of results across all experimental combinations:
    #
    # 3 models (2 CNN networks and 1 baseline)
    # x 2 random seeds
    # x 2 test sets
    # x 4 image conditions
    # = 48 evaluation results.
    assert len(evaluation.get_results())==3*2*2*4

    # We verify that all three models appear in our clean-image
    # evaluation table in the expected order.
    assert [row["model"] for row in summary["clean_table"]]==["cnn","cnn_aug","k-NN k=3"]

    # We check that our hypothesis analysis includes the model pair
    # and the results for both seen and unseen degradation conditions.
    assert set(summary["hypothesis"][0])=={"pair","seen","unseen"}

    # We verify that our final evaluation generates all three
    # expected plots and saves the Markdown results file.
    assert len(summary["plots"])==3
    assert (tmp_path/"final"/"tables.md").exists()

    # Finally, we verify that our NIPT evaluation correctly
    # includes the Z-score screening rule with a threshold of 3.
    assert summary["nipt_test"][0]["model"]=="z-score rule (Z>=3)"
