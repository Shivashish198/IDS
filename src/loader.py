import pandas as pd
import config

def load_day(day) :
    df = pd.read_csv(config.CLEANED_PATH/f"{day}_clean.csv")
    return df

def load_all() :
    pass