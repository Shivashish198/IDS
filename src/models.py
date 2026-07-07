from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble import AdaBoostClassifier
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
