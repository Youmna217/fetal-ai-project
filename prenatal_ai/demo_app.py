# Students: Youmna Chalak, Miryam Harajly

# Step 6: Interactive demonstration using Matplotlib.
# We allow the user to select an ultrasound image and adjust three sliders
# corresponding to noise, blur and contrast using our own Degradation classes.
# Our objective is to visualize how the prediction and confidence of each
# network change as the image quality decreases.
# We also display a warning indicating that this is not a medical diagnosis.

import json
import os

import matplotlib.pyplot as plt
import torch
from matplotlib.widgets import Button, RadioButtons, Slider

from prenatal_ai.degradations import ContrastReduction, GaussianBlur, GaussianNoise
from prenatal_ai.models import load_network
from prenatal_ai.ultrasound_data import load_square_image

# We use a fixed seed for noise to obtain the same degraded image
# whenever the slider is set to the same position.
DEMO_SEED=0


# Image selection function

def ask_image_path(parent=None):
    '''
        We use this function to open a file selection window through tkinter.
        It returns the path of the selected image, or an empty string
        if the user cancels the selection.
    '''

    from tkinter import Tk, filedialog

    # Before creating our demo window, we need a hidden Tk root
    # to display the file selection dialog.
    root=None

    if parent is None:
        root=Tk()
        root.withdraw()

    path=filedialog.askopenfilename(title="Choose an ultrasound image",parent=parent,
                                    filetypes=[("Images","*.png *.jpg *.jpeg *.bmp"),("All files","*.*")])

    if root is not None:
        root.destroy()

    return path


# Our interactive demonstration class

class DemoApp:
    '''
        We use this class to build the interactive window of our demonstration.

        We organize the interface as follows:
        - Left: the ultrasound image with the selected degradations.
        - Right: a bar chart showing P(standard) and P(non-standard).
        - Bottom: three sliders to control noise, blur and contrast.
        - Left side: radio buttons to select the network and a button
          to open another ultrasound image.
    '''

    def __init__(self, config, image_path=None):
        '''
            We initialize the demonstration by loading our trained networks
            and the first ultrasound image.

            The configuration is provided through configs/demo.json.
            If no image path is specified, we allow the user to select
            an image through a file selection dialog.
        '''

        self.__config=dict(config)
        self.__size=config["image_size"]

        # First, we load all the networks included in our demonstration
        # using the seed specified in the configuration.
        with open(os.path.join(config["train_folder"],"config.json")) as f:
            trainConfig=json.load(f)

        modelConfigs={m.get("name",m["type"]):m for m in trainConfig["models"]}
        self.__networks={}

        for name in config["models"]:
            checkpoint=os.path.join(config["train_folder"],"checkpoints",f"{name}_seed{config['seed']}.pt")
            self.__networks[name]=load_network(modelConfigs[name],checkpoint,(1,self.__size,self.__size))

        self.__current=config["models"][0]

        # We then load the ultrasound image selected by the user.
        if image_path is None:
            image_path=ask_image_path()

        assert image_path, "No image chosen"

        self.__image_path=image_path
        self.__clean=self.__load(image_path)                              # (1, 1, S, S) in [0, 1]

        # We initialize the degradation parameters so that the original
        # image is displayed without any degradation.
        self.__noise=0.0
        self.__blur=1
        self.__contrast=1.0

        self.__build_figure()
        self.update()

    def __load(self, path):
        '''
            We load the selected image as a float tensor of shape
            (1, 1, size, size), with pixel values between 0 and 1.

            We follow the same preprocessing procedure used for our
            training images: padding to a square followed by resizing.
        '''

        image,_=load_square_image(path,self.__size)                      # (1, S, S) uint8

        return image.float()[None]/255.0

    #  prediction

    def degraded_image(self):
        '''
            We apply the degradation parameters selected through the sliders
            to the original image using our Degradation classes.

            We apply contrast reduction first, followed by blur and
            finally Gaussian noise, to approximate the degradation process
            of an ultrasound image.
        '''

        x=self.__clean

        if self.__contrast<1.0:
            x=ContrastReduction(self.__contrast)(x)

        if self.__blur>=3:
            x=GaussianBlur(self.__blur)(x)

        if self.__noise>0:
            torch.manual_seed(DEMO_SEED)
            x=GaussianNoise(self.__noise)(x)

        return x

    def predict(self):
        '''
            We use the selected network to predict the probability
            that the degraded ultrasound image belongs to the standard class.
        '''

        with torch.no_grad():
            logit=self.__networks[self.__current](self.degraded_image())

        resultR=torch.sigmoid(logit)[0].item()

        return resultR

    def set_settings(self, noise=None, blur=None, contrast=None, model=None):
        '''
            We use this method to update the degradation parameters
            and the selected network.

            This method is used by both our interactive sliders and our tests.

            Since the Gaussian blur kernel size must be odd, we convert
            any even value to the next odd integer.
        '''

        if noise is not None:
            self.__noise=float(noise)

        if blur is not None:
            blur=int(round(blur))
            self.__blur=blur if blur%2==1 else blur+1

        if contrast is not None:
            self.__contrast=float(contrast)

        if model is not None:
            assert model in self.__networks, f"Unknown model: {model}"
            self.__current=model

    # obtain window 

    def __build_figure(self):
        '''
            We create the main window of our demonstration, including
            the image display, probability chart and interactive widgets.
        '''

        self.__figure=plt.figure(figsize=(12,7))

        self.__figure.text(0.5,0.96,"⚠️  NOT A MEDICAL DIAGNOSIS — student project for learning purposes only",
                           ha="center",color="red",fontsize=13,weight="bold")

        # We display the ultrasound image on the left and the
        # prediction probability chart on the right.
        self.__ax_image=self.__figure.add_axes([0.25,0.30,0.38,0.58])
        self.__ax_bars=self.__figure.add_axes([0.70,0.35,0.26,0.48])

        # We place the three degradation sliders at the bottom of the window.
        axNoise=self.__figure.add_axes([0.30,0.18,0.55,0.03])
        axBlur=self.__figure.add_axes([0.30,0.12,0.55,0.03])
        axContrast=self.__figure.add_axes([0.30,0.06,0.55,0.03])

        self.__slider_noise=Slider(axNoise,"Noise σ",0.0,0.2,valinit=0.0,valstep=0.01)
        self.__slider_blur=Slider(axBlur,"Blur kernel",1,7,valinit=1,valstep=2)
        self.__slider_contrast=Slider(axContrast,"Contrast ×",0.5,1.0,valinit=1.0,valstep=0.05)

        self.__slider_noise.on_changed(lambda v:self.__on_change(noise=v))
        self.__slider_blur.on_changed(lambda v:self.__on_change(blur=v))
        self.__slider_contrast.on_changed(lambda v:self.__on_change(contrast=v))

        # We add radio buttons to switch between our trained networks,
        # allowing the user to compare their predictions.
        axRadio=self.__figure.add_axes([0.02,0.45,0.18,0.35])
        axRadio.set_title("Network",fontsize=10)
        self.__radio=RadioButtons(axRadio,list(self.__networks))
        self.__radio.on_clicked(lambda name:self.__on_change(model=name))

        # We provide a button to select another ultrasound image.
        axOpen=self.__figure.add_axes([0.02,0.32,0.18,0.06])
        self.__button_open=Button(axOpen,"Open another image")
        self.__button_open.on_clicked(lambda event:self.__open_image())

        # We also provide a reset button to restore the original slider values.
        axReset=self.__figure.add_axes([0.02,0.24,0.18,0.06])
        self.__button_reset=Button(axReset,"Reset sliders")
        self.__button_reset.on_clicked(lambda event:self.__reset())

    def __on_change(self, **settings):
        '''
            Whenever the user interacts with a widget, we update the
            corresponding settings and refresh the displayed results.
        '''

        self.set_settings(**settings)
        self.update()

    def __reset(self):
        '''
            We reset all three sliders to their initial values
            to display the image without any degradation.
        '''

        self.__slider_noise.reset()
        self.__slider_blur.reset()
        self.__slider_contrast.reset()

    def __open_image(self):
        '''
            We allow the user to select another ultrasound image
            without having to restart our demonstration.
        '''

        try:
            parent=self.__figure.canvas.get_tk_widget()
        except AttributeError:
            parent=None

        path=ask_image_path(parent)

        if path:
            self.__image_path=path
            self.__clean=self.__load(path)
            self.update()

    def update(self):
        '''
            We refresh the ultrasound image and the probability chart
            according to the current degradation settings and selected network.

            This allows us to observe changes in the prediction and
            confidence as the image quality decreases.
        '''

        probStandard=self.predict()
        probNon=1-probStandard
        verdict="Standard view" if probStandard>=0.5 else "Non-standard view"

        # We update the displayed ultrasound image.
        self.__ax_image.clear()
        self.__ax_image.imshow(self.degraded_image()[0,0].numpy(),cmap="gray",vmin=0,vmax=1)
        self.__ax_image.set_title(os.path.basename(self.__image_path),fontsize=10)
        self.__ax_image.axis("off")

        # We update the bar chart with the predicted probabilities
        # of the standard and non-standard classes.
        self.__ax_bars.clear()
        bars=self.__ax_bars.bar(["Standard","Non-standard"],[probStandard,probNon],
                                color=["#4C72B0","#DD8452"])

        for bar,value in zip(bars,[probStandard,probNon]):
            self.__ax_bars.text(bar.get_x()+bar.get_width()/2,value+0.02,f"{value:.2f}",ha="center")

        self.__ax_bars.set_ylim(0,1.1)
        self.__ax_bars.set_ylabel("Probability")
        self.__ax_bars.set_title(f"{self.__current}\nPrediction: {verdict}",fontsize=10)
        self.__ax_bars.text(0.5,-0.18,"Not a medical diagnosis",transform=self.__ax_bars.transAxes,
                            ha="center",color="red",fontsize=9)

        self.__figure.canvas.draw_idle()

    def save(self, path):
        '''
            We save the current demonstration window as an image
            so that we can include it in our report or use it in our tests.
        '''

        self.__figure.savefig(path,dpi=100)

    def run(self):
        '''
            We launch our interactive demonstration window.

            Since the other modules of our project use the Agg backend
            to save figures without displaying them, we switch to TkAgg
            to enable interaction with the Matplotlib window.

            Once the window is closed, we return a short summary
            containing the last selected image and network.
        '''

        plt.switch_backend("TkAgg")

        # After switching the backend, we rebuild the figure
        # to make the demonstration interactive.
        self.__build_figure()
        self.update()
        plt.show()

        return {"last_image":self.__image_path,"last_model":self.__current}