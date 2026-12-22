# Authors : Youmna Chalak, Miryam Harajly


# Step 1: Exploratory data visualisation of our NIPT dataset.
# We generate three plots to better understand our data
# and satisfy requirement C2 of our project.

import os

import matplotlib
matplotlib.use("Agg")          # We save our plots as files without opening graphical windows
import matplotlib.pyplot as plt


# Our NIPT data exploration class

class NIPTExplorer:
    '''
        We use this class to explore our NIPT dataset visually
        and generate the plots included in our datasheet.

        We save all the generated figures as PNG files.
    '''

    def __init__(self, table, out_folder):
        '''
            We initialize our explorer by storing a copy of the
            loaded NIPT table and the output folder.

            The table parameter corresponds to a loaded NIPTTable.
            The out_folder parameter specifies where we save our
            figures, for example results/plots.
        '''

        self.__frame=table.get_frame()
        self.__out_folder=out_folder

        os.makedirs(out_folder,exist_ok=True)

    def __save(self, filename):
        '''
            We save the current figure in our output folder,
            adjust its layout and close it after saving.
        '''

        path=os.path.join(self.__out_folder,filename)

        plt.tight_layout()
        plt.savefig(path,dpi=120)
        plt.close()

        return path

    def plot_class_balance(self):
        '''
            We visualise the distribution of normal and trisomy
            records in our dataset.

            This plot allows us to identify the class imbalance
            before training our classification models.
        '''

        # First, we count the number of records in each class.
        normalNb=int((self.__frame["label"]==0).sum())
        trisomyNb=int((self.__frame["label"]==1).sum())

        # We represent the two classes using a bar chart.
        plt.figure(figsize=(5,4))
        plt.bar(["Normal","Trisomy"],[normalNb,trisomyNb],color=["#4C72B0","#DD8452"])

        # We display the exact number of records above each bar.
        for i,value in enumerate([normalNb,trisomyNb]):
            plt.text(i,value,str(value),ha="center",va="bottom")

        # We leave additional space above the highest bar
        # to ensure that its numerical label remains visible.
        plt.ylim(0,max(normalNb,trisomyNb)*1.12)
        plt.ylabel("Number of records")
        plt.title("Class balance (female fetuses)")

        return self.__save("class_balance.png")

    def plot_records_per_patient(self):
        '''
            We examine the distribution of blood tests per patient
            to determine how many records belong to the same woman.

            This analysis highlights the importance of using a
            patient-level split to prevent data leakage between
            our training, validation and test sets.
        '''

        # We use a dictionary to count the records of each patient.
        countsNb={}

        for pid in self.__frame["patient_id"]:
            countsNb[pid]=countsNb.get(pid,0)+1

        # We calculate how many patients have one, two, three
        # or more records in our dataset.
        histogram={}

        for n in countsNb.values():
            histogram[n]=histogram.get(n,0)+1

        keys=sorted(histogram)

        plt.figure(figsize=(5,4))
        plt.bar([str(k) for k in keys],[histogram[k] for k in keys],color="#55A868")
        plt.xlabel("Number of records of one woman")
        plt.ylabel("Number of women")
        plt.title("Records per patient")

        return self.__save("records_per_patient.png")

    def plot_z_scores(self, threshold=3.0):
        '''
            We visualise the Z-score distributions of chromosomes
            13, 18 and 21 for both classification classes.

            We also include the screening threshold to compare
            the observed distributions with the conventional
            Z-score rule.

            By default, we use a threshold of 3.0, meaning that
            a Z-score greater than or equal to 3 is considered
            positive according to this rule.
        '''

        fig,axes=plt.subplots(1,3,figsize=(12,4))

        # We create a separate subplot for each chromosome.
        for ax,name in zip(axes,["z13","z18","z21"]):

            normal=self.__frame.loc[self.__frame["label"]==0,name].dropna()
            trisomy=self.__frame.loc[self.__frame["label"]==1,name].dropna()

            ax.hist(normal,bins=40,alpha=0.6,label="Normal",color="#4C72B0")
            ax.hist(trisomy,bins=40,alpha=0.8,label="Trisomy",color="#DD8452")

            # We represent the Z-score screening threshold
            # using a vertical dashed line.
            ax.axvline(threshold,color="black",linestyle="--",label=f"Z = {threshold}")

            # We adjust the horizontal axis to ensure that the
            # threshold remains visible, particularly for chromosome 21,
            # where none of the observed Z-scores reaches 3.
            left,right=ax.get_xlim()
            ax.set_xlim(left,max(right,threshold+0.5))

            ax.set_xlabel(f"Z-score of chromosome {name[1:]}")
            ax.set_ylabel("Records")
            ax.legend()

        fig.suptitle("Z-scores by class")

        return self.__save("z_scores.png")

    def plot_all(self):
        '''
            We generate all three exploratory plots:

            - Class balance.
            - Number of records per patient.
            - Z-score distributions by class.

            We return a list containing the paths of the saved
            figures so that we can include them in our datasheet
            and project report.
        '''

        resultR=[self.plot_class_balance(),
                 self.plot_records_per_patient(),
                 self.plot_z_scores()]

        return resultR
