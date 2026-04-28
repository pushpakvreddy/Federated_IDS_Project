import flwr as fl
import torch
from collections import OrderedDict
import model as ids_model
import config
from data_preprocessing import get_dataloader

class IDSClient(fl.client.NumPyClient):
    def __init__(self, train_data, test_data, input_dim, num_classes, class_weights=None):
        self.train_data = train_data
        self.test_data = test_data
        self.input_dim = input_dim
        self.num_classes = num_classes
        self.class_weights = class_weights
        self.net = ids_model.IDS_DNN(input_dim, num_classes)
        
        # Split local data into loader
        self.train_loader = get_dataloader(train_data[0], train_data[1])
        self.test_loader = get_dataloader(test_data[0], test_data[1], shuffle=False)

    def get_parameters(self, config):
        return [val.cpu().numpy() for _, val in self.net.state_dict().items()]

    def set_parameters(self, parameters):
        params_dict = zip(self.net.state_dict().keys(), parameters)
        state_dict = OrderedDict({k: torch.tensor(v) for k, v in params_dict})
        self.net.load_state_dict(state_dict, strict=True)

    def fit(self, parameters, config_dict):
        self.set_parameters(parameters)
        loss = ids_model.train(self.net, self.train_loader, epochs=config.EPOCHS_PER_ROUND, lr=config.LEARNING_RATE, class_weights=self.class_weights)
        return self.get_parameters(config={}), len(self.train_loader.dataset), {"loss": loss}

    def evaluate(self, parameters, config_dict):
        self.set_parameters(parameters)
        loss, accuracy = ids_model.test(self.net, self.test_loader)
        return float(loss), len(self.test_loader.dataset), {"accuracy": float(accuracy)}
