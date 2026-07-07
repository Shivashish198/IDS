from loader import load_all
from split import split_data
from train import train
from evaluate import evaluate
from models import get_model

df = load_all()

x_train,x_test,y_train,y_test = split_data(df)

model = get_model('adaboost')

model = train(model,x_train,y_train)

metrics = evaluate(model,x_test,y_test)
print(metrics)
# print(model.oob_score_)
print(model.feature_importances_)