from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

import config

def get_model(name: str):
    print('Getting model...')
    if name == 'logistic':
        return LogisticRegression(max_iter=1000, random_state=config.RANDOM_STATE)
    elif name == 'decision_tree':
        return DecisionTreeClassifier(random_state=config.RANDOM_STATE)