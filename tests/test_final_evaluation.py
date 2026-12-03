# Authors : Youmna Chalak, Miryam Harajly
# Test of the whole chain on a FAKE image folder: training -> checkpoints -> final evaluation.

import json

from prenatal_ai.experiments import TrainingExperiment
from prenatal_ai.final_evaluation import FinalEvaluation
from tests.test_nipt_data import make_fake_csv
from tests.test_ultrasound_data import SOURCES, make_fake_folder


def test_training_then_final_evaluation(tmp_path):
    #Fake data and configurations (small images so the test is fast)
    root=make_fake_folder(tmp_path/"us")
    dataConfig={"task":"ultrasound_data","root":str(root),"sources":SOURCES,
                "train_sources":["set1","set2"],"test_sources":["internal_test","external_test"],
                "image_size":32,"cache_path":str(tmp_path/"cache"/"train.pt"),
                "seed":42,"ratios":{"train":0.8,"val":0.2},"out_folder":str(tmp_path/"results")}
    degradations={"images":[{"type":"clean"},{"type":"noise","level":0.1},
                            {"type":"blur","level":3},{"type":"contrast","level":0.5}]}
    niptConfig={"csv_path":str(make_fake_csv(tmp_path/"fake.csv")),"encoding":"gbk","seed":42,
                "ratios":{"train":0.5,"val":0.25,"test":0.25},"features":["z13","z18","z21","gest_week"]}

    for name,content in [("data.json",dataConfig),("deg.json",degradations),("nipt.json",niptConfig)]:
        with open(tmp_path/name,"w") as f:
            json.dump(content,f)

    small={"lr":0.01,"epochs":1,"patience":1,"batch_size":8}
    trainConfig={"task":"train","data":"ultrasound","data_config":str(tmp_path/"data.json"),"image_size":32,
                 "seeds":[0,1],
                 "models":[{"type":"small_cnn","name":"cnn","augment":False,**small},
                           {"type":"small_cnn","name":"cnn_aug","augment":True,**small}],
                 "out_folder":str(tmp_path/"train")}
    TrainingExperiment(trainConfig).run()

    finalConfig={"task":"final_evaluation","data_config":str(tmp_path/"data.json"),
                 "degradations_config":str(tmp_path/"deg.json"),"train_folder":str(tmp_path/"train"),
                 "baseline_image_size":8,"baselines":[{"type":"knn","k":3}],
                 "pairs":[["cnn","cnn_aug"]],"error_analysis":{"model":"cnn_aug","seed":0},
                 "nipt":{"data_config":str(tmp_path/"nipt.json"),"seeds":[0],
                         "models":[{"type":"zscore_rule","columns":["z13","z18","z21"],"threshold":3}]},
                 "out_folder":str(tmp_path/"final")}
    evaluation=FinalEvaluation(finalConfig)
    summary=evaluation.run()

    #3 models (2 networks + 1 baseline) x 2 seeds x 2 test sets x 4 degradations
    assert len(evaluation.get_results())==3*2*2*4
    assert [row["model"] for row in summary["clean_table"]]==["cnn","cnn_aug","k-NN k=3"]
    assert set(summary["hypothesis"][0])=={"pair","seen","unseen"}
    assert len(summary["plots"])==3
    assert (tmp_path/"final"/"tables.md").exists()
    assert summary["nipt_test"][0]["model"]=="z-score rule (Z>=3)"
