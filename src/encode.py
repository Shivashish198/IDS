from sklearn.preprocessing import LabelEncoder

def encode_labels(y):
    encoder = LabelEncoder()
    y = encoder.fit_transform(y)
    return y, encoder