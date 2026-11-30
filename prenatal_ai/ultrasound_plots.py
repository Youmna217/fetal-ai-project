# Authors : Youmna Chalak, Miryam Harajly
# Written with the help of a generative AI assistant (declared in the README)

# Step 2 : Plots of the ultrasound data (requirement C2: at least 3 plots or sample views)

import os

import matplotlib
matplotlib.use("Agg")          #I save the plots as files, i do not open windows
import matplotlib.pyplot as plt


#My 1st class

class UltrasoundExplorer:
    '''
        UltrasoundExplorer class draws the plots of the ultrasound data and saves them as PNG files.
    '''

    def __init__(self, summary, images, out_folder):
        '''
            Constructor saves what the plots need.
            summary comes from UltrasoundCatalog.summary().
            images is a loaded UltrasoundImages object (the training pool).
            out_folder is where the PNG files are saved.
        '''

        self.__summary=summary
        self.__images=images
        self.__out_folder=out_folder

        os.makedirs(out_folder,exist_ok=True)

    def __save(self, filename):
        '''
            __save private method saves the current figure and closes it.
        '''

        path=os.path.join(self.__out_folder,filename)

        plt.tight_layout()
        plt.savefig(path,dpi=120)
        plt.close()

        return path

    def plot_class_balance(self):
        '''
            plot_class_balance method draws the number of standard and non-standard images in each folder.
        '''

        perSource=self.__summary["per_source"]
        sources=list(perSource)

        standard=[perSource[s]["standard"] for s in sources]
        nonStandard=[perSource[s]["non_standard"] for s in sources]

        #I draw two bars for each source, side by side
        positions=list(range(len(sources)))

        plt.figure(figsize=(7,4))
        plt.bar([p-0.2 for p in positions],standard,width=0.4,label="Standard",color="#4C72B0")
        plt.bar([p+0.2 for p in positions],nonStandard,width=0.4,label="Non-standard",color="#DD8452")
        plt.xticks(positions,sources)
        plt.ylabel("Number of images")
        plt.title("Images per folder and class")
        plt.legend()

        return self.__save("us_class_balance.png")

    def plot_samples(self, per_class=4):
        '''
            plot_samples method shows a few images of each class after resizing (what the network sees).
        '''

        images=self.__images.get_images()                                     # (N, 1, S, S)
        labels=self.__images.get_labels()                                     # (N,)

        fig,axes=plt.subplots(2,per_class,figsize=(2.5*per_class,5.5))

        #First row: standard (label 1), second row: non-standard (label 0)
        for row,(label,title) in enumerate([(1,"Standard"),(0,"Non-standard")]):

            positions=(labels==label).nonzero().view(-1)[:per_class]          # first images of this class

            for col in range(per_class):
                ax=axes[row][col]
                ax.axis("off")

                if col<len(positions):
                    ax.imshow(images[positions[col],0].numpy(),cmap="gray")
                    ax.set_title(title,fontsize=9)

        fig.suptitle("Sample images after padding and resizing")

        return self.__save("us_samples.png")

    def plot_original_sizes(self):
        '''
            plot_original_sizes method shows the width and height of the images before resizing.
            It explains why we must resize them all to the same size.
        '''

        sizes=self.__images.get_original_sizes()

        heights=[s[0] for s in sizes]
        widths=[s[1] for s in sizes]

        plt.figure(figsize=(5,4))
        plt.scatter(widths,heights,s=8,alpha=0.5,color="#55A868")
        plt.xlabel("Width (pixels)")
        plt.ylabel("Height (pixels)")
        plt.title("Original image sizes")

        return self.__save("us_original_sizes.png")

    def plot_all(self):
        '''
            plot_all method draws the 3 plots and returns the list of the saved files.
        '''

        resultR=[self.plot_class_balance(),
                 self.plot_samples(),
                 self.plot_original_sizes()]

        return resultR
