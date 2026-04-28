import data_preprocessing
import model
import config
import os

def test_setup():
    print("Testing data download and preprocessing...")
    try:
        X_train, y_train, X_val, y_val, X_test, y_test, classes = data_preprocessing.preprocess_data()
        print(f"Data preprocessed. X_train shape: {X_train.shape}")
        print(f"Classes: {classes}")
        
        print("Testing model initialization...")
        net = model.IDS_DNN(X_train.shape[1], len(classes))
        print("Model initialized successfully.")
        
        return True
    except Exception as e:
        print(f"Error during setup test: {e}")
        return False

if __name__ == "__main__":
    if test_setup():
        print("Setup verification successful!")
    else:
        print("Setup verification failed.")
