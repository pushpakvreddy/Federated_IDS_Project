import flwr as fl
import config

def get_strategy(eval_fn):
    """Returns the FedAvg strategy with a custom evaluation function."""
    strategy = fl.server.strategy.FedAvg(
        fraction_fit=config.FRACTION_FIT,
        fraction_evaluate=config.FRACTION_EVALUATE,
        min_fit_clients=config.NUM_CLIENTS,
        min_evaluate_clients=config.NUM_CLIENTS,
        min_available_clients=config.NUM_CLIENTS,
        evaluate_fn=eval_fn,  # Global evaluation on the server
    )
    return strategy
