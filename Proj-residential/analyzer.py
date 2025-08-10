from sklearn.ensemble import IsolationForest
#anamoly =>upnormal situation  
def detect_anamolies(df):
    daily=df.groupby(df['timestamp'].dt.dater)