# Flower FL server
# federated/flwr_server.py
import flwr as fl


def main():
    strategy = fl.server.strategy.FedAvg(
        min_available_clients=2,
    )
    print("[FL] Starting Flower server...")
    fl.server.start_server(
        server_address="[::]:8080",
        strategy=strategy,
    )


if __name__ == "__main__":
    main()