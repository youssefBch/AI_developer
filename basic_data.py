import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
class BasicData:
    def __init__(self,fileUrl):
        self.fileUrl = fileUrl
        self.dataFile = pd.read_csv(self.fileUrl)
    def inspect(self):
        return self.dataFile.head()
    def summaryData(self):
        return self.dataFile.describe()
    def getInfo(self):
        return self.dataFile.info()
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
    def dowloadCsv(self,name):
        self.dataFile.to_csv(f'{name}.csv', index=False)
    def plot_data(self):
        newdata =self.dataFile.drop(['language', 'problem_type','code_type'], axis=1)
        corr = newdata.corr()
        print(corr)
dataCsv = BasicData("ai_vs_human_code_dataset.csv")
dataCsv.fixData()
print(dataCsv.summaryData())
dataCsv.dowloadCsv("cleanData")
dataCsv.plot_data()