import os

# Dataset URLs
TRAIN_URL = "https://raw.githubusercontent.com/jmnwong/NSL-KDD-Dataset/master/KDDTrain+.txt"
TEST_URL = "https://raw.githubusercontent.com/jmnwong/NSL-KDD-Dataset/master/KDDTest+.txt"

# File Paths
DATA_DIR = "data"
RESULTS_DIR = "results"
TRAIN_PATH = os.path.join(DATA_DIR, "KDDTrain+.txt")
TEST_PATH = os.path.join(DATA_DIR, "KDDTest+.txt")

# Hyperparameters
BATCH_SIZE = 32          # Reduced from 64 for better generalization in FL
LEARNING_RATE = 0.001    # Increased back to 0.001
EPOCHS_PER_ROUND = 5     
DROPOUT_RATE = 0.2       # Reduced from 0.4 to allow more learning

# Federated Learning Settings
NUM_CLIENTS = 5
NUM_ROUNDS = 20          # Increased from 5
FRACTION_FIT = 1.0  # Sample 100% of available clients for training
FRACTION_EVALUATE = 1.0  # Sample 100% of available clients for evaluation

# NSL-KDD Columns
COLUMNS = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes",
    "land", "wrong_fragment", "urgent", "hot", "num_failed_logins", "logged_in",
    "num_compromised", "root_shell", "su_attempted", "num_root", "num_file_creations",
    "num_shells", "num_access_files", "num_outbound_cmds", "is_host_login",
    "is_guest_login", "count", "srv_count", "serror_rate", "srv_serror_rate",
    "rerror_rate", "srv_rerror_rate", "same_srv_rate", "diff_srv_rate",
    "srv_diff_host_rate", "dst_host_count", "dst_host_srv_count",
    "dst_host_same_srv_rate", "dst_host_diff_srv_rate", "dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate", "dst_host_serror_rate", "dst_host_srv_serror_rate",
    "dst_host_rerror_rate", "dst_host_srv_rerror_rate", "label", "difficulty_level"
]
