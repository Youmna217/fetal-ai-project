# Authors : Youmna Chalak, Miryam Harajly

# Step 1 : Plots of the NIPT data (requirement C2 asks for at least 3 plots)

import os

import matplotlib
matplotlib.use("Agg")          #I save the plots as files, i do not open windows
import matplotlib.pyplot as plt


#My 1st class

class NIPTExplorer:
    '''
        NIPTExplorer class draws the plots of the data sheet and saves them as PNG files.
    '''

    def __init__(self, table, out_folder):
        '''
            Constructor saves the table to explore and the folder of the images.
            table is a loaded NIPTTable.
            out_folder is where the PNG files are saved (for example results/plots).
        '''

        self.__frame=table.get_frame()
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
            plot_class_balance method draws the number of normal and trisomy records.
        '''

        #First i count the two classes
        normalNb=int((self.__frame["label"]==0).sum())
        trisomyNb=int((self.__frame["label"]==1).sum())

        #Now i draw the bars
        plt.figure(figsize=(5,4))
        plt.bar(["Normal","Trisomy"],[normalNb,trisomyNb],color=["#4C72B0","#DD8452"])

        #I write the number above each bar
        for i,value in enumerate([normalNb,trisomyNb]):
            plt.text(i,value,str(value),ha="center",va="bottom")

        #I leave space above the highest bar for its number
        plt.ylim(0,max(normalNb,trisomyNb)*1.12)
        plt.ylabel("Number of records")
        plt.title("Class balance (female fetuses)")

        return self.__save("class_balance.png")

    def plot_records_per_patient(self):
        '''
            plot_records_per_patient method shows how many blood tests each woman has.
            This is why we need a patient-level split.
        '''

        #First i count the records of each patient with a dictionary
        countsNb={}

        for pid in self.__frame["patient_id"]:
            countsNb[pid]=countsNb.get(pid,0)+1

        #Now i count how many patients have 1, 2, 3... records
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
            plot_z_scores method draws the Z-scores of chromosomes 13, 18 and 21 for both classes.
            threshold is the Z-score rule (a Z-score >= 3 is usually called positive).
        '''

        fig,axes=plt.subplots(1,3,figsize=(12,4))

        #I want one plot for each chromosome
        for ax,name in zip(axes,["z13","z18","z21"]):

            normal=self.__frame.loc[self.__frame["label"]==0,name].dropna()
            trisomy=self.__frame.loc[self.__frame["label"]==1,name].dropna()

            ax.hist(normal,bins=40,alpha=0.6,label="Normal",color="#4C72B0")
            ax.hist(trisomy,bins=40,alpha=0.8,label="Trisomy",color="#DD8452")

            #Now i draw the rule threshold
            ax.axvline(threshold,color="black",linestyle="--",label=f"Z = {threshold}")

            #I make sure the threshold line is always visible (no Z21 value reaches 3)
            left,right=ax.get_xlim()
            ax.set_xlim(left,max(right,threshold+0.5))

            ax.set_xlabel(f"Z-score of chromosome {name[1:]}")
            ax.set_ylabel("Records")
            ax.legend()

        fig.suptitle("Z-scores by class")

        return self.__save("z_scores.png")

    def plot_all(self):
        '''
            plot_all method draws the 3 plots and returns the list of the saved files.
        '''

        resultR=[self.plot_class_balance(),
                 self.plot_records_per_patient(),
                 self.plot_z_scores()]

        return resultR
