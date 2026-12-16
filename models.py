import torch.nn as nn 
import torch 
import numpy as np 
import warnings 

def score(predicted_rul, true_rul):  
    d = predicted_rul - true_rul 
    penalties = np.where(d <= 0, np.exp(-d / 13) - 1, np.exp(d / 10) - 1)
    return np.sum(penalties)

class ScoreMSE(nn.Module): 
    """using the score function provided by NASA to train!"""
    def __init__(self): 
        super().__init__() 
        self.loss = nn.MSELoss() 

    def forward(self, predicted, target): 
        return self.loss(predicted, target) + (score(predicted, target) / predicted.shape[0]) 

class ASYIMMSE(nn.Module): 
    """Using an asymmetric loss function to punish late predictions harsher"""
    def __init__(self, lambda_val, p=2):
        super().__init__() 
        self.loss = nn.MSELoss() 
        self.lambda_val = lambda_val
        self.p = p 
    def forward(self, predicted, target): 
        if self.p < 2: 
            raise ValueError("p must be greater than or equal to 2")
        late_error = (predicted - target).clamp(min = 0)
        penalty = (self.lambda_val * late_error.pow(self.p)).mean() 
        return self.loss(predicted, target) + penalty
    
class RMSE(nn.Module): 
    """Root Mean Square Error"""
    def __init__(self, eps = 1e-6): 
        super().__init__() 
        self.eps = eps 
        self.loss = nn.MSELoss() 

    def forward(self, predicted, targets): 
        """
        Converts normalized ruls back into cycle count respective and then calculates RMSE
        """
        predicted *= 125
        targets *= 125
        return torch.sqrt(self.loss(predicted, targets) + self.eps) 

# random search 
def sample_configs(n_trials, parameter_ranges, seed): 
    """
    Will return a list of random hyperparameters for you to train on, on the ith trail 
    parameters: 
        parameter_ranges : dict 
        parameter_ranges = {
            template. -> "name" : ("spec" : str, lower_bound, upper_bound or list [])
            "learning_rate": ("log", 1e-4, 1e-1),
            "dropout": ("uniform", 0.0, 0.5),
            "hidden_size": ("choice", [32, 64, 128, 256]),
        }
        seed: int, if we find parameters we like we can use the same seed to generate them again 
    """
    rng = np.random.default_rng(seed)
    if not parameter_ranges: 
        raise ValueError("Dictionary of parameter ranges are empty")
    
    parameters = [] 
    for n in range(n_trials): 
        config = {"seed" : seed} 
        for name, spec in parameter_ranges.items(): 
            type = spec[0] 

            if type == "uniform":
                low, high = spec[1], spec[2]
                value = float(rng.uniform(low, high))

            elif type == "log":
                low, high = spec[1], spec[2]
                value = float(10 ** rng.uniform(np.log10(low), np.log10(high)))

            elif type == "int":
                low, high = spec[1], spec[2]
                value = int(rng.integers(low, high + 1))

            elif type == "choice":
                options = spec[1]
                value = options[rng.integers(len(options))]
            elif type == "bool":
                value = rng.choice([True, False], p = [.5, .5])
            else: 
                raise ValueError(f"Unknown parameter type '{type}' for {name}") 
            config[name] = value 
        
        parameters.append(config)

    return parameters 
    


import torch
import torch.nn as nn

class CNN1D(nn.Module):
    """
    1D Temporal CNN aligned with Li et al. (2018):
    - Stacked 1D temporal convolutions over PCA or raw sensor channels
    - Configurable intermediate temporal pooling: 'none', 'avg', or 'max'
    """
    def __init__(
        self,
        in_channels: int,
        window_size: int = 40,
        kernel_size: int = 3,
        dropout: float = 0.3,
        pool_type: str = "none"):
        super().__init__()
        padding = (kernel_size - 1) // 2

        def make_pool():
            if pool_type == "avg":
                return nn.AvgPool1d(kernel_size=2, stride=2)
            elif pool_type == "max":
                return nn.MaxPool1d(kernel_size=2, stride=2)
            return nn.Identity()
        # from [batch_size, window_size, num_features], pass in 1 batch, so [1, 40, 15]
        self.features = nn.Sequential(
            nn.Conv1d(in_channels, 32, kernel_size=kernel_size, padding=padding),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            make_pool(),  # 40 -> 20 if pooled
        # to [32, 40, 15] if no pooling, [32, 20, 15] if pooled
            nn.Conv1d(32, 64, kernel_size=kernel_size, padding=padding),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            make_pool(),  # 20 -> 10 if pooled
        # to [64, 40, 15] if no pooling, [64, 20, 15] if pooled
            nn.Conv1d(64, 64, kernel_size=kernel_size, padding=padding),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        # dummy pass to get input dim for first Linear layer
        with torch.no_grad(): 
            dummy = torch.zeros(1, in_channels, window_size)
            flat_dim = self.features(dummy).numel()

        # regressor
        self.head = nn.Sequential(
            nn.Linear(flat_dim, 100),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(100, 1),
        )

    def forward(self, x):
        x = x.transpose(1, 2)
        x = self.features(x)
        x = x.flatten(1)
        return self.head(x).squeeze(-1)


class CNN2D(nn.Module):
    # TODO Layers need work 
    """ """ 
    def __init__(self, in_channels: int = 1, kernel_size: tuple[int, int] = (5, 1), dropout: float = 0.3, pool_type: str = "max"): 
        super().__init__() 
        padding = tuple((k - 1) // 2 for k in kernel_size)
        def make_pool(): 
            if pool_type.lower() == "avg": 
                return nn.AvgPool2d((2, 1)) 
            elif pool_type.lower() == "max":
                return nn.MaxPool2d((2, 1))
            warnings.warn("No pool size selected, using nn.Identity()")
            return nn.Identity() 
        
        self.features = nn.Sequential(
            # first block 1 -> 16
            nn.Conv2d(in_channels, 16, kernel_size, padding=padding),
            nn.BatchNorm2d(16), # keeping weights in a steady range
            nn.ReLU(), 
            make_pool(),
            #second block 16 -> 32
            nn.Conv2d(16, 32, kernel_size, padding=padding),
            nn.BatchNorm2d(32), 
            nn.ReLU(), 
            make_pool(), 
            # third block 32 -> 64 
            nn.Conv2d(32, 64, kernel_size, padding=padding),
            nn.BatchNorm2d(64), 
            nn.ReLU(), 
            # make_pool()
        )

        self.head = nn.Sequential(
            nn.Flatten(), 
            nn.ReLU(), 
            nn.LazyLinear(64), # takes any input 
            nn.Dropout(dropout), 
            nn.Linear(64, 1),
        )

    def forward(self, x): 
        x = x.unsqueeze(1) # (B, T, F) -> (B, 1, T, F): add channel dim for Conv2d
        x = self.features(x) 
        x = self.head(x)        
        return x.squeeze(-1) # (B, 1) -> (B,): match target shape

class BaseMLP(nn.Module): 
    """Very basic MLP"""
    def __init__(self, window_size: int  = 40, n_features: int = 10, hidden_size: int = 64,
                 dropout: float = 0.3): 
        super().__init__() 
        input_size = window_size * n_features 

        self.net = nn.Sequential(
            nn.Flatten(), 
            nn.Linear(input_size, hidden_size), 
            nn.ReLU(), 
            nn.Dropout(dropout), 
            nn.Linear(hidden_size, hidden_size), 
            nn.ReLU(), 
            nn.Dropout(dropout), 
            nn.Linear(hidden_size, 1),  
        ) 

    def forward(self, x): 
        return self.net(x).squeeze(-1)

class BaseLinearRegression(nn.Module): 
    def __init__(self, window_size: int = 40, n_features: int = 10): 
        super().__init__() 
        input_size = window_size * n_features 
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_size, 1),  
        )

    def forward(self, x): 
        return self.net(x).squeeze(-1)
