from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble import AdaBoostClassifier
from sklearn.ensemble import GradientBoostingClassifier
from xgboost import XGBClassifier
from catboost import CatBoostClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import config

def get_model(name: str):
    print('Getting model...')
    if name == 'logistic':
        return Pipeline([
            ('scaler', StandardScaler()),
            ('logistic', LogisticRegression(class_weight='balanced',max_iter=5000, random_state=config.RANDOM_STATE))
        ])
    
    elif name == 'decision_tree':
        return DecisionTreeClassifier(random_state=config.RANDOM_STATE,max_depth=20)
    
    elif name == 'random_forest':
        return RandomForestClassifier(random_state=config.RANDOM_STATE,n_estimators=100,oob_score=True,n_jobs=-1,max_depth=20)
    
    elif name == 'adaboost':
        return AdaBoostClassifier(random_state=config.RANDOM_STATE,n_estimators=100,learning_rate=1.0)

    elif name == 'gradient_boost' :
        return GradientBoostingClassifier(random_state=config.RANDOM_STATE)
    
    elif name == 'xgboost':
        return XGBClassifier(random_state=config.RANDOM_STATE,n_estimators=100,max_depth=10,learning_rate=0.3,eval_metric="mlogloss",tree_method='hist',objective='multi:softprob')

    elif name == 'catboost':
        return CatBoostClassifier(random_seed=config.RANDOM_STATE,iterations=300,depth=8,learning_rate=0.1)