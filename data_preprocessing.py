import pandas as pd
import numpy as np
import os
import requests
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
import torch
from torch.utils.data import DataLoader, TensorDataset
import config

def download_dataset():
    """Downloads the NSL-KDD dataset if not already present."""
    if not os.path.exists(config.DATA_DIR):
        os.makedirs(config.DATA_DIR)
    
    for url, path in [(config.TRAIN_URL, config.TRAIN_PATH), (config.TEST_URL, config.TEST_PATH)]:
        if not os.path.exists(path):
            print(f"Downloading {path}...")
            response = requests.get(url)
            with open(path, "wb") as f:
                f.write(response.content)
            print(f"Downloaded {path}")

def preprocess_data():
    """Loads and preprocesses the NSL-KDD dataset."""
    download_dataset()
    
    # Load data
    train_df = pd.read_csv(config.TRAIN_PATH, names=config.COLUMNS, header=None)
    test_df = pd.read_csv(config.TEST_PATH, names=config.COLUMNS, header=None)
    
    # Drop difficulty level as it's not needed for classification
    train_df.drop('difficulty_level', axis=1, inplace=True)
    test_df.drop('difficulty_level', axis=1, inplace=True)
    
    # Define attack mapping
    attack_map = {
        'normal': 'Normal',
        
        'back': 'DoS', 'land': 'DoS', 'neptune': 'DoS', 'pod': 'DoS', 'smurf': 'DoS',
        'teardrop': 'DoS', 'mailbomb': 'DoS', 'processtable': 'DoS', 'udpstorm': 'DoS',
        'apache2': 'DoS', 'worm': 'DoS',
        
        'ipsweep': 'Probe', 'mscan': 'Probe', 'nmap': 'Probe', 'portsweep': 'Probe',
        'saint': 'Probe', 'satan': 'Probe',
        
        'ftp_write': 'R2L', 'guess_passwd': 'R2L', 'imap': 'R2L', 'multihop': 'R2L',
        'phf': 'R2L', 'spy': 'R2L', 'warezclient': 'R2L', 'warezmaster': 'R2L',
        'sendmail': 'R2L', 'named': 'R2L', 'snmpgetattack': 'R2L', 'snmpguess': 'R2L',
        'xlock': 'R2L', 'xsnoop': 'R2L', 'httptunnel': 'R2L',
        
        'buffer_overflow': 'U2R', 'loadmodule': 'U2R', 'perl': 'U2R', 'ps': 'U2R',
        'rootkit': 'U2R', 'sqlattack': 'U2R', 'xterm': 'U2R'
    }
    
    train_df['label'] = train_df['label'].map(attack_map)
    test_df['label'] = test_df['label'].map(attack_map)
    
    # Check for NaN in labels (attacks not in the map) and fill with 'Normal' or drop
    train_df.dropna(subset=['label'], inplace=True)
    test_df.dropna(subset=['label'], inplace=True)

    # Encode Categorical Features
    categorical_cols = ['protocol_type', 'service', 'flag']
    
    # Use full data to ensure all categories are captured
    combined_df = pd.concat([train_df, test_df], axis=0)
    combined_df = pd.get_dummies(combined_df, columns=categorical_cols)
    
    train_df = combined_df.iloc[:len(train_df)]
    test_df = combined_df.iloc[len(train_df):]
    
    # Encode Labels
    le = LabelEncoder()
    train_df['label'] = le.fit_transform(train_df['label'])
    test_df['label'] = le.transform(test_df['label'])
    
    # Separate Features and Target
    X_full = train_df.drop('label', axis=1).values
    y_full = train_df['label'].values
    X_test = test_df.drop('label', axis=1).values
    y_test = test_df['label'].values
    
    # Scale Features
    scaler = StandardScaler()
    X_full = scaler.fit_transform(X_full)
    X_test = scaler.transform(X_test)
    
    # Split training data into Train and Validation (to check for overfitting)
    X_train, X_val, y_train, y_val = train_test_split(X_full, y_full, test_size=0.1, random_state=42, stratify=y_full)
    
    return X_train, y_train, X_val, y_val, X_test, y_test, le.classes_

def get_dataloader(X, y, batch_size=config.BATCH_SIZE, shuffle=True):
    tensor_x = torch.Tensor(X)
    tensor_y = torch.LongTensor(y)
    dataset = TensorDataset(tensor_x, tensor_y)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)

def partition_data(X, y, num_clients):
    """Partitions data into multiple clients (IID for simplicity in this baseline)."""
    # Randomly shuffle
    indices = np.arange(len(X))
    np.random.shuffle(indices)
    X, y = X[indices], y[indices]
    
    # Split
    X_partitions = np.array_split(X, num_clients)
    y_partitions = np.array_split(y, num_clients)
    
    return list(zip(X_partitions, y_partitions))

def get_class_weights(y):
    """Calculates class weights to handle imbalance."""
    from sklearn.utils.class_weight import compute_class_weight
    classes = np.unique(y)
    weights = compute_class_weight(class_weight='balanced', classes=classes, y=y)
    return torch.tensor(weights, dtype=torch.float)
