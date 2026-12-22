# Authors : Youmna Chalak, Miryam Harajly

# Step 2 : Plots of the ultrasound data (requirement C2: at least 3 plots or sample views)
# We generate three plots and sample views to better understand
# our images and satisfy requirement C2 of our project.

import os

import matplotlib
matplotlib.use("Agg")          # We save our plots as files without opening graphical windows
import matplotlib.pyplot as plt


# Our ultrasound data exploration class

class UltrasoundExplorer:
    '''
        We use this class to visually explore our ultrasound dataset
        and generate the figures included in our datasheet.

        We save all our generated figures as PNG files.
    '''

    def __init__(self, summary, images, out_folder):
        '''
            We initialize our explorer with the information
            required to generate our plots.

            The summary parameter contains the descriptive statistics
            obtained from UltrasoundCatalog.summary().

            The images parameter corresponds to a loaded
            UltrasoundImages object containing our training pool.

            The out_folder parameter specifies where we save
            our generated PNG files.
        '''

        self.__summary=summary
        self.__images=images
        self.__out_folder=out_folder

        os.makedirs(out_folder,exist_ok=True)

    def __save(self, filename):
        '''
            We adjust the layout of the current figure,
            save it in our output folder and close it
            to release the associated resources.
        '''

        path=os.path.join(self.__out_folder,filename)

        plt.tight_layout()
        plt.savefig(path,dpi=120)
        plt.close()

        return path

    def plot_class_balance(self):
        '''
            We visualise the distribution of standard and
            non-standard ultrasound views within each source folder.

            This plot helps us understand the class distribution
            and identify potential class imbalances across
            the different sources of our dataset.
        '''

        perSource=self.__summary["per_source"]
        sources=list(perSource)

        standard=[perSource[s]["standard"] for s in sources]
        nonStandard=[perSource[s]["non_standard"] for s in sources]

        # We represent each source using two adjacent bars,
        # allowing us to compare the number of images in both classes.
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
            We display several ultrasound images from each class
            after applying our padding and resizing procedure.

            This allows us to inspect the visual differences
            between standard and non-standard views and verify
            the appearance of the preprocessed images provided
            to our classification pipeline.

            By default, we display four images per class.
        '''

        images=self.__images.get_images()                                     # (N, 1, S, S)
        labels=self.__images.get_labels()                                     # (N,)

        fig,axes=plt.subplots(2,per_class,figsize=(2.5*per_class,6.2))

        # We organise our samples into two rows:
        # the first row contains standard views (label 1),
        # and the second row contains non-standard views (label 0).
        for row,(label,title) in enumerate([(1,"Standard"),(0,"Non-standard")]):

            positions=(labels==label).nonzero().view(-1)[:per_class]          # We select the first images of each class

            for col in range(per_class):
                ax=axes[row][col]
                ax.axis("off")

                if col<len(positions):
                    ax.imshow(images[positions[col],0].numpy(),cmap="gray")
                    ax.set_title(title,fontsize=9)

        fig.suptitle("Sample images after padding and resizing")
        fig.subplots_adjust(hspace=0.25)

        return self.__save("us_samples.png")

    def plot_original_sizes(self):
        '''
            We analyse the original spatial dimensions of our
            ultrasound images before applying preprocessing.

            We represent the relationship between image width
            and height using a scatter plot.

            This visualisation highlights the variation in image
            dimensions across our dataset and explains why we
            resize all images to a common size before providing
            them to our neural networks.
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
            We generate all three exploratory visualisations
            for our ultrasound dataset:

            - Class distribution across the source folders.
            - Sample images after padding and resizing.
            - Distribution of the original image dimensions.

            We return a list containing the paths of our saved
            figures so that we can include them in our datasheet
            and project report.
        '''

        resultR=[self.plot_class_balance(),
                 self.plot_samples(),
                 self.plot_original_sizes()]

        return resultR
