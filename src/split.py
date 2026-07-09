import pandas as pd
from sklearn.model_selection import train_test_split
import config

def split_data(df:pd.DataFrame,encode_labels=False) :
    x = df.drop(columns=[config.TARGET])
    y = df[config.TARGET]
    print('Splitting data...')
    x_train,x_test,y_train,y_test = train_test_split(x,y,stratify=y,random_state=config.RANDOM_STATE, test_size=config.TEST_SIZE)
    return x_train,x_test,y_train,y_test

