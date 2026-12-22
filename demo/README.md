# Demo

An interactive window to see how our networks react when the image quality drops.

## How to run it
From the project folder:

    python main.py configs/demo.json

1. Choose an ultrasound image (for example from data/ultrasound/Internal Test Set/Standard).
2. Move the 3 sliders: noise, blur and contrast.
3. Switch between the networks on the left (with and without augmentation) and compare the predictions.

The trained networks must exist first (results/train_cnn/checkpoints/), made by:

    python main.py configs/train_cnn.json

Not a medical diagnosis: this is a student project for learning purposes only.