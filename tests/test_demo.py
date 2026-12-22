# We test our interactive demo without opening a graphical window.
# We also verify that our training resume mechanism correctly
# skips experiments that have already been completed.

import json
import os

import matplotlib
matplotlib.use("Agg")

from prenatal_ai.demo_app import DemoApp
from prenatal_ai.experiments import TrainingExperiment
from tests.test_ultrasound_data import SOURCES, make_fake_folder


def make_trained_folder(tmp_path):
    '''
        We train a small CNN using artificially generated images
        to create a lightweight environment for our unit tests.

        We define temporary data and training configurations
        to test our implementation without using the real
        ultrasound dataset or performing lengthy training.

        We return the training configuration and the root
        folder containing our generated images.
    '''

    root=make_fake_folder(tmp_path/"us")
    dataConfig={"root":str(root),"sources":SOURCES,
                "train_sources":["set1","set2"],"test_sources":["internal_test","external_test"],
                "image_size":32,"cache_path":str(tmp_path/"cache"/"train.pt"),
                "seed":42,"ratios":{"train":0.8,"val":0.2}}
    with open(tmp_path/"data.json","w") as f:
        json.dump(dataConfig,f)

    trainConfig={"task":"train","data":"ultrasound","data_config":str(tmp_path/"data.json"),"image_size":32,
                 "seeds":[0],"resume":True,
                 "models":[{"type":"small_cnn","name":"cnn","augment":True,
                            "lr":0.01,"epochs":1,"patience":1,"batch_size":8}],
                 "out_folder":str(tmp_path/"train")}
    TrainingExperiment(trainConfig).run()

    return trainConfig,root


def test_demo_predicts_and_degrades(tmp_path):
    '''
        We verify that our demo correctly loads a trained model,
        generates a prediction and applies image degradations.

        We also check that the predicted probability remains
        within the expected interval [0, 1] and that our demo
        can save its visual output as a PNG file.
    '''

    trainConfig,root=make_trained_folder(tmp_path)
    image=os.path.join(root,SOURCES["internal_test"],"Standard",
                       sorted(os.listdir(os.path.join(root,SOURCES["internal_test"],"Standard")))[0])

    app=DemoApp({"train_folder":trainConfig["out_folder"],"models":["cnn"],"seed":0,"image_size":32},image)
    clean=app.degraded_image().clone()
    p=app.predict()
    assert 0.0<=p<=1.0

    # We apply noise, blur and contrast reduction to our image.
    # The even blur kernel size of 4 is adjusted to the odd value 5.
    app.set_settings(noise=0.1,blur=4,contrast=0.5)

    # We verify that the degraded image differs from the clean image.
    assert not app.degraded_image().equal(clean)

    # We update our demo and verify that its output is saved correctly.
    app.update()
    app.save(str(tmp_path/"demo.png"))
    assert os.path.exists(tmp_path/"demo.png")


def test_resume_skips_finished_runs(tmp_path,capsys):
    '''
        We verify that our resume mechanism prevents unnecessary
        retraining when an experiment has already been completed.

        We execute the same training configuration twice and
        check that the second execution skips the completed run.

        This functionality allows us to save computational time
        when running multiple experiments with different models,
        configurations and random seeds.
    '''

    trainConfig,_=make_trained_folder(tmp_path)

    # We execute the same configuration again and verify
    # that our training pipeline does not repeat the completed run.
    TrainingExperiment(trainConfig).run()
    assert "already done, skipped" in capsys.readouterr().out