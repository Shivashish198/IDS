import pandas as pd
import config

def load_day(day:str) :
    df = pd.read_csv(config.CLEANED_PATH/f"{day}_clean.csv")
    return df

def load_all() :
    print("Loading all data...")
    dfs = [load_day(day) for day in config.DAYS]
    return pd.concat(dfs, ignore_index=True)

def load_days(days) :
    dfs = [load_day(day) for day in days]
    return pd.concat(dfs,ignore_index=True)