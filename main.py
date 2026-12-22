# Authors: Youmna Chalak, Miryam Harajly

# Following rule C4, we designed our main file to serve only
# as the entry point of our project, without implementation logic.
#
# We keep the implementation in separate classes and modules.
# Here, we simply load the configuration file, instantiate the
# appropriate class and execute the requested task.
#
# To reproduce the different stages of our project, we use
# the following commands:
#
# python main.py configs/nipt_data.json
# python main.py configs/ultrasound_data.json
# python main.py configs/baselines_nipt.json
# python main.py configs/baselines_ultrasound.json
#
# To quickly verify our CNN training pipeline (1 seed, 2 epochs):
# python main.py configs/train_cnn_quick.json
#
# To perform our complete CNN training experiments (several hours):
# python main.py configs/train_cnn.json
#
# To perform our final evaluation:
# python main.py configs/final_evaluation.json
# We reserve our test sets exclusively for the final evaluation.
#
# To launch our interactive demonstration:
# python main.py configs/demo.json

import json
import sys

from prenatal_ai.demo_app import DemoApp
from prenatal_ai.experiments import TrainingExperiment
from prenatal_ai.final_evaluation import FinalEvaluation
from prenatal_ai.preparation import NIPTPreparation, UltrasoundPreparation


# We create a dictionary that maps each task defined in our JSON
# configuration files to its corresponding implementation class.
# This allows us to execute different stages of our project
# through a single entry point.

TASKS={"nipt_data":NIPTPreparation,
       "ultrasound_data":UltrasoundPreparation,
       "baselines":TrainingExperiment,
       "train":TrainingExperiment,
       "final_evaluation":FinalEvaluation,
       "demo":DemoApp}


if __name__ == "__main__":

    # We retrieve the configuration file path from the command line.
    # If no argument is provided, we use our NIPT data preparation
    # configuration as the default.
    configPath=sys.argv[1] if len(sys.argv)>1 else "configs/nipt_data.json"

    # We load the selected JSON configuration, which contains
    # the task name and all the parameters required for its execution.
    with open(configPath) as f:
        config=json.load(f)

    # Based on the task specified in our configuration, we instantiate
    # the corresponding class and execute its run method.
    # We then retrieve the summary returned by the selected task.
    summary=TASKS[config["task"]](config).run()

    # Finally, we display our execution summary in a readable
    # JSON format while preserving non-ASCII characters.
    print(json.dumps(summary,indent=2,ensure_ascii=False))