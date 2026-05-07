import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt


class BasicData:
    def __init__(self,fileUrl):
        self.fileUrl = fileUrl
        self.dataFile = pd.read_csv(self.fileUrl)
    def load_data(self):
        return self.dataFile
    def inspect(self):
        print("\n",self.dataFile.info())
        print("\n\n\nThe 10 first rows of the data set: \n",self.dataFile.head(10))
        print("\n\n\nThe 10 last rows of the data set: \n",self.dataFile.tail(10))
        print("\n\n\nThe Columns of The Data Set: \n",self.dataFile.columns)
        print("\n\n\nThe types of each column of the Data Set: \n",self.dataFile.dtypes)
        print("\n\n\nSearching the number of missing values: \n",self.dataFile.isnull().sum())

    def summaryData(self):
        print("\n\nThe Statistical Summary of the Data Set: \n",self.dataFile.describe())

    def fixData(self):
        """
         #   Column                   Non-Null Count  Dtype
            ---  ------               --------------  -----
             0   code_id              5000 non-null   object
             1   code_type            5000 non-null   object
             2   language             4999 non-null   object
             3   problem_type         4998 non-null   object
             4   code_length          4998 non-null   float64
             5   functionality_score  4998 non-null   float64
             6   execution_time       4999 non-null   float64
             7   memory_usage         5000 non-null   float64
             8   readability_score    4999 non-null   float64
             9   ai_confidence_score  5000 non-null   object
             10  created_date         5000 non-null   int64

             we have valeurs more then nane value so we can drop them
             and we have ai_confidence socre is float but it's say objet we can drop it too
        """
        self.dataFile["ai_confidence_score"] = pd.to_numeric(self.dataFile["ai_confidence_score"],errors="coerce")
        self.dataFile.dropna(inplace= True)
        self.dataFile = self.dataFile.reset_index(drop=True)

    def analyze_data(self):
        self.inspect()
        self.summaryData()
        self.fixData()

        '''
            Group and Filter 
        '''

        print("\n\nlet\'s compare the execution time of the ai and human code:\n",self.dataFile.groupby("code_type")["execution_time"].mean())
        print("\n\n")
        print("lets's see the relation between the problem type and the code length :\n",self.dataFile.groupby("problem_type")["code_length"].mean())


    def plot_data(self):
        '''
            ploting a bar chart
            that compares the functionnality
            score of human and ai code
        '''
        df=self.dataFile
        df_sample = self.dataFile.sample(frac=0.3, random_state=1)
        font_dict = {
            'color': 'red',
            'style': 'italic'}

        x = ["AI", "Human"]
        plt.subplot(1,2,1)
        plt.bar(x, df_sample.groupby("code_type")["functionality_score"].mean() , color="red")
        plt.xticks(rotation=45)
        plt.xlabel("code_type")
        plt.ylabel("functionality_score")
        plt.title("Human vs AI functionality_score", fontdict=font_dict)

        '''
        plotting a bar chart
            that compares the memory usage


        '''
        font_dict = {
            'fontweight': 'bold',
            'color': 'green',
            'style': 'italic'}
        plt.subplot(1,2,2)
        plt.bar(x, df_sample.groupby("code_type")["memory_usage"].mean(), color="green")
        plt.xticks(rotation=45)
        plt.xlabel("Code Type")
        plt.ylabel("Memory Usage")
        plt.title("Human vs AI memory usage", fontdict=font_dict)
        plt.suptitle("Human vs AI:")
        plt.show()

        '''
        plotting a line plot 
        that shows the functionality score of the human code and ai code 
        in dependence 
        with the year of the creation of the code
        '''
        x = [2020, 2021, 2022, 2023, 2024]
        func_score_human = df.groupby(["created_date", "code_type"])["functionality_score"].mean().reset_index()
        ai_score = []
        human_score = []

        for i in range(len(func_score_human)):
            if func_score_human.iloc[i]["code_type"] == "AI-Generated":
                ai_score.append(func_score_human.iloc[i]["functionality_score"])
            else:
                human_score.append(func_score_human.iloc[i]["functionality_score"])

        plt.plot(x, human_score, mec="red", mfc="cyan", marker="H", ms=10, linestyle="--", linewidth=5, color="purple")
        plt.plot(x, ai_score, mec="cyan", mfc="blue", marker="^", ms=10, linestyle="--", linewidth=5, color="green")
        plt.title("Human vs AI functionality score as function of time")
        plt.legend(["Human", "AI"])
        plt.show()

        '''
            show the correlation between the variables
        '''
        new_df = df
        new_df["code_type"] = (new_df["code_type"] == "Human-Written").astype(int)
        df_numeric = new_df.select_dtypes(include='number')
        corr = df_numeric.corr()

        # Plot heatmap
        plt.imshow(corr)
        plt.colorbar()
        # Axis labels
        plt.xticks(range(len(corr.columns)), corr.columns, rotation=45)
        plt.yticks(range(len(corr.columns)), corr.columns)

        plt.title("Correlation Heatmap")
        plt.tight_layout()
        plt.show()
        '''
            let\'s see now the correlation between 
            the functionality score and the readability
            to see if the readable codes 
            are always fonctional or not 

        '''
        plt.scatter(df["readability_score"], df["functionality_score"], color="red")
        plt.xlabel("readability_score")
        plt.ylabel("functionality_score")
        plt.title("Correlation between readability_score and functionality_score")
        plt.show()

        '''
            let\'s see now the correlation between 
            the functionality score and the memory usage
            to see if the functional codes requires 
            a high memory usage or not

        '''

        plt.scatter(df["functionality_score"], df["memory_usage"], color="purple")
        plt.ylabel("memory_usage")
        plt.xlabel("functionality_score")
        plt.xlabel("functionality_score")
        plt.title("Correlation between memory usage and functionality_score")
        plt.show()

    def dowloadCsv(self,name):
        self.dataFile.to_csv(f'{name}.csv', index=False)


dataCsv = BasicData("cleanData.csv")
dataCsv.analyze_data()
dataCsv.plot_data()
