from loader import load_all
from split import split_data
from encode import encode_labels
from train import train,save_encoder
from evaluate import evaluate
from models import get_model

df = load_all()

x_train,x_test,y_train,y_test = split_data(df)
model_name = 'xgboost'

if model_name == 'xgboost':
    y_train,encoder = encode_labels(y_train)
    y_test = encoder.transform(y_test)
    save_encoder(encoder)

model = get_model(model_name)

model = train(model,x_train,y_train)

metrics = evaluate(model,x_test,y_test)
print(metrics)
# print(model.oob_score_)
print(model.feature_importances_)