import flwr as fl
import torch
import numpy as np
from collections import OrderedDict
import config
from data_preprocessing import preprocess_data, partition_data, get_dataloader, get_class_weights
from model import IDS_DNN, test
from client import IDSClient
from server import get_strategy
from utils import plot_results, evaluate_model

def main():
    print("--- Starting Federated Learning for IDS ---")
    
    # 1. Preprocess Data
    X_train, y_train, X_val, y_val, X_test, y_test, classes = preprocess_data()
    input_dim = X_train.shape[1]
    num_classes = len(classes)
    
    # Calculate Class Weights to handle imbalance
    class_weights = get_class_weights(y_train)
    print(f"Class weights: {class_weights.numpy()}")
    
    # 2. Partition Data for Clients
    partitions = partition_data(X_train, y_train, config.NUM_CLIENTS)
    
    # 3. Define the Global Test and Val Loaders
    global_test_loader = get_dataloader(X_test, y_test, shuffle=False)
    global_val_loader = get_dataloader(X_val, y_val, shuffle=False)
    
    # History to store results
    history = []

    # 4. Define Global Evaluation Function
    def evaluate(server_round, parameters, config_dict):
        net = IDS_DNN(input_dim, num_classes)
        params_dict = zip(net.state_dict().keys(), parameters)
        state_dict = OrderedDict({k: torch.tensor(v) for k, v in params_dict})
        net.load_state_dict(state_dict, strict=True)
        
        loss_test, accuracy_test = test(net, global_test_loader)
        loss_val, accuracy_val = test(net, global_val_loader)
        
        print(f"Round {server_round} - [VAL Acc: {accuracy_val:.4f}] [TEST Acc: {accuracy_test:.4f}]")
        history.append((server_round, accuracy_test, loss_test))
        
        # In the final round, generate detailed metrics and confusion matrix on the test set
        if server_round == config.NUM_ROUNDS:
            print("\nFinal Model Evaluation on Official Test Set:")
            evaluate_model(net, global_test_loader, classes)
            
        return loss_test, {"accuracy": accuracy_test}

    # 5. Define Client Generator
    def client_fn(cid: str):
        # Each client gets its partition
        client_id = int(cid)
        train_data = partitions[client_id]
        # For evaluation, we can give clients a small part of the test set or reuse the global test set
        # Here we give them their own small local test set for individual evaluation
        local_test_X, local_test_y = X_test[:1000], y_test[:1000] # Simplified
        
        return IDSClient(train_data, (local_test_X, local_test_y), input_dim, num_classes, class_weights=class_weights)

    # 6. Start Simulation
    strategy = get_strategy(evaluate)
    
    fl.simulation.start_simulation(
        client_fn=client_fn,
        num_clients=config.NUM_CLIENTS,
        config=fl.server.ServerConfig(num_rounds=config.NUM_ROUNDS),
        strategy=strategy,
    )

    # 7. Final Evaluation and Plotting
    print("\n--- Final Global Evaluation ---")
    plot_results(history)
    
    # Generate final model with the latest parameters
    # Note: In a real scenario, we'd get the final parameters from start_simulation return value
    # For this simulation, we'll re-initialize the net and load the latest weights if possible.
    # But start_simulation history actually contains the results.
    # To get the final confusion matrix, we'll run evaluate_model on the last known state.
    
    # We can retrieve the final parameters from the server strategy if we had a reference, 
    # but a simpler way is to just run one more test using the evaluate_model helper.
    # Since I don't have the parameters directly here, I will modify the evaluate function 
    # to save the best model if accuracy improves.
    
    print("Training Complete. Premium results saved in 'results/' directory.")

if __name__ == "__main__":
    main()
