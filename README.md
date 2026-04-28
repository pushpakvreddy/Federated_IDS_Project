# Federated Deep Learning Based IDS

A privacy-preserving Intrusion Detection System (IDS) using Federated Learning and the NSL-KDD dataset.

## Features
- **Federated Learning**: Uses the Flower (flwr) framework.
- **Deep Learning**: DNN implemented in PyTorch.
- **Privacy**: Data remains local; only model weights are aggregated.
- **Multi-class Classification**: Classifies traffic into Normal, DoS, Probe, R2L, and U2R.

## Project Structure
- `main.py`: Orchestrates the FL simulation.
- `client.py`: Local training logic for federated clients.
- `server.py`: Strategy and aggregation logic.
- `model.py`: DNN architecture.
- `data_preprocessing.py`: NSL-KDD downloading and processing.
- `config.py`: Hyperparameters and configuration.
- `explanation.txt`: Detailed explanation for academic presentations.

## Installation
```bash
pip install -r requirements.txt
```

## Usage
To run the federated simulation on a single machine:
```bash
python main.py
```

## Results
After running, check the `results/` directory for:
- `accuracy_plot.png`
- `loss_plot.png`
- `confusion_matrix.png`
