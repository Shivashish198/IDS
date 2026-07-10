from sklearn.feature_selection import SelectFromModel
from sklearn.ensemble import RandomForestClassifier
from catboost import CatBoostClassifier
import config

def select_features(x_train,y_train,x_test):
    selector = SelectFromModel(RandomForestClassifier(random_state=config.RANDOM_STATE,n_estimators=100,oob_score=True,n_jobs=-1,max_depth=20),
                               max_features=30)
    selector.fit_transform(x_train,y_train)
    x_train = selector.transform(x_train)
    x_test = selector.transform(x_test)

    return x_train,x_test,selector