import numpy as np
from config import DATA_PATH

def load_data():

    with np.load(
        DATA_PATH,
        allow_pickle=False
    ) as data:

        print("Dataset keys:", data.files)

        X_train = data["X_train"].astype(np.float32)
        y_train = data["y_train"].astype(np.int64)

        X_val = data["X_val"].astype(np.float32)
        y_val = data["y_val"].astype(np.int64)

        X_test = data["X_test"].astype(np.float32)
        y_test = data["y_test"].astype(np.int64)

    return (
        X_train, y_train,
        X_val, y_val,
        X_test, y_test
    )