import config
import joblib

def train(model,x_train,y_train) :
    print('Training model...')
    model.fit(x_train,y_train)
    return model

def save_model() :
    pass

def load_model() :
    pass

def save_encoder(encoder): 
    joblib.dump(encoder,config.MODEL_DIR/'xgbooost_encoder.joblib')