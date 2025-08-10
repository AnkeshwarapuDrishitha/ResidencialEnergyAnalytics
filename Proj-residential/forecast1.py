import pandas as pd
def loaddata(path="internet_usage_sample.csv.csv"):
    df=pd.read_csv(path,parse_dates=['timestamp'])