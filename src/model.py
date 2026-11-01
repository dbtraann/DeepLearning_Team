import torch.nn as nn

ACTIVATIONS = {
    "tanh": nn.Tanh,
    "relu": nn.ReLU,
    "sigmoid": nn.Sigmoid,
}


class MLP(nn.Module):
    # hidden_sizes: so noron moi tang an, vd [10] hoac [10, 10, 10]
    def __init__(self, hidden_sizes=(10,), activation="tanh", n_inputs=2, n_outputs=1):
        super().__init__()
        act_cls = ACTIVATIONS[activation]

        layers = []
        in_features = n_inputs
        for h in hidden_sizes:
            layers.append(nn.Linear(in_features, h))
            layers.append(act_cls())
            in_features = h
        layers.append(nn.Linear(in_features, n_outputs))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
