# Authors : Youmna Chalak, Miryam Harajly

# main has no logic: it reads a configuration, builds the objects and calls them (rule C4).
# Run:  python main.py configs/nipt_data.json
#       python main.py configs/ultrasound_data.json
#       python main.py configs/baselines_nipt.json
#       python main.py configs/baselines_ultrasound.json

import json
import sys

from prenatal_ai.experiments import BaselineExperiment
from prenatal_ai.preparation import NIPTPreparation, UltrasoundPreparation

#The "task" written in the JSON file chooses the class to run
TASKS={"nipt_data":NIPTPreparation,
       "ultrasound_data":UltrasoundPreparation,
       "baselines":BaselineExperiment}


if __name__ == "__main__":

    #First i read the configuration file given on the command line
    configPath=sys.argv[1] if len(sys.argv)>1 else "configs/nipt_data.json"

    with open(configPath) as f:
        config=json.load(f)

    #Now i build the right object and run it
    summary=TASKS[config["task"]](config).run()

    print(json.dumps(summary,indent=2,ensure_ascii=False))
