"""
A relatively flexible MLP regression model that optionally includes residual connections, 
batch normalization, and class-balanced mini-batch sampling. Requires PyTorch.
"""
import numpy as np

from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.decomposition import PCA
from sklearn.utils import check_X_y, check_array
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix
from sklearn.metrics import r2_score

try:
    import torch
    from torch.utils.data import Sampler, DataLoader
    import torch.nn as nn
    import torch.optim as optim
    from copy import deepcopy
except ImportError:
    assert False, "Please install pytorch before using the MLP estimator."

class BalancedBatchSampler(Sampler):
    """
    Samples elements equally from two groups (above and below threshold).
    """
    def __init__(self, labels, batch_size):
        """
        labels: A list or array where each element is 0 (below threshold) or 1 (above threshold).
        batch_size: The size of the minibatch.
        """
        self.labels = labels
        self.batch_size = batch_size
        self.indices = np.arange(len(labels), dtype=int)
        self.group_0 = self.indices[labels == 0]
        self.group_1 = self.indices[labels == 1]
        self.num_samples = min(len(self.group_0), len(self.group_1))

    def __iter__(self):
        # Shuffle indices
        np.random.shuffle(self.group_0)
        np.random.shuffle(self.group_1)

        # Number of batches
        num_batches = self.num_samples // (self.batch_size // 2)

        for i in range(num_batches):
            idx_0 = self.group_0[i * (self.batch_size // 2):(i + 1) * (self.batch_size // 2)]
            idx_1 = self.group_1[i * (self.batch_size // 2):(i + 1) * (self.batch_size // 2)]
            batch_indices = np.hstack((idx_0, idx_1))
            np.random.shuffle(batch_indices)
            yield batch_indices.tolist()

    def __len__(self):
        return self.num_samples // (self.batch_size // 2)
    
def weighted_mse_loss(output, target, weight):
    """
    Compute the weighted Mean Squared Error loss.
    """
    mse_loss = (output.squeeze() - target.squeeze()) ** 2
    weighted_loss = mse_loss * weight.squeeze()
    return weighted_loss.mean()

def smape_loss(output, target):
    """
    Mean absolute percent error.
    """
    numerator = torch.abs(target - output)
    denominator = (torch.abs(target) + torch.abs(output)) / 2 + 1e-8
    loss = torch.mean(numerator / denominator) * 100
    return loss

# Define a block combining required parts for each layer in the MLP 
class MLPLayer(nn.Module):
    """
    Class used internally to represent a single layer in an MLP network.
    """
    def __init__(self, in_features, out_features, activation_fn, dropout=0, 
                 use_batch_norm=False, use_skip_connection=True):
        super(MLPLayer, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        
        self.linear = nn.Linear(in_features, out_features)
        self.activation_fn = activation_fn

        # Batch normalization
        self.use_batch_norm = use_batch_norm
        if use_batch_norm:
            self.batch_norm = nn.BatchNorm1d(out_features)
        else:
            self.batch_norm = None

        # Dropout layer
        self.use_dropout = (dropout > 0)
        if self.use_dropout:
            self.dropout = nn.Dropout(p=dropout)
        else:
            self.dropout = None
        
        # Skip-connections
        self.use_skip_connection = use_skip_connection
        if use_skip_connection:
            if in_features != out_features:
                self.skip_layer = nn.Linear(in_features, out_features)
            else:
                self.skip_layer = nn.Identity()
        else:
            self.skip_layer = None

    def forward(self, x):
        residual = x
        out = self.linear(x)
        if self.use_batch_norm:
            out = self.batch_norm(out)
        out = self.activation_fn(out)
        if self.use_dropout:
            out = self.dropout(out)
        if self.use_skip_connection:
            residual = self.skip_layer(residual)
            out = out + residual
        return out

# Define class for holding the MLP network
class Net(nn.Module):
    """
    Class used internally to store MLP networks.
    """
    def __init__(self, input_size, output_size, layer_sizes, activation_fn, dropout, softmax,
                 batchnorm, skipconnection):
        super(Net, self).__init__()
        self.activation_fn = activation_fn

        # Determine network shape
        layer_sizes = [input_size] + list(layer_sizes)

        # Setup regression model
        self.regression_layers = nn.ModuleList()
        for i in range(len(layer_sizes) - 1):
            in_features = layer_sizes[i]
            out_features = layer_sizes[i + 1]
            mlp_layer = MLPLayer(
                in_features, out_features, activation_fn, dropout,
                use_skip_connection=skipconnection, use_batch_norm=batchnorm
            )
            self.regression_layers.append(mlp_layer)
        self.regression_layers.append(nn.Linear(layer_sizes[-1], output_size))

        # Add a softmax layer at the end if softmax is True
        if softmax:
            self.regression_layers.append(nn.Softmax(dim=1))

    def forward(self, x):
        for layer in self.regression_layers:
            x = layer(x)
        return x

class MLPRegressor(BaseEstimator, RegressorMixin):
    """
    PyTorch implementation of an MLPRegressor with batch normalization,
    skip connections, dropout layers, early stopping, and dual outputs
    for classification and regression. GPU support can be enabled by
    specifying the device (e.g. 'cuda').
    """
    def __init__(self, layer_sizes=(32, 32, 32), dtl=0.025,
                 loss=smape_loss, activation='relu', dropout=0, softmax=True, 
                 use_batch_norm=False, use_skip_connection=True, learning_rate=0.001, 
                 max_iter=200, batch_size=32, tol=1e-4, n_iter_no_change=10, 
                 validation_fraction=0.1, random_state=None, verbose=False, device='cpu'):
        self.layer_sizes = layer_sizes
        self.dtl = dtl
        self.loss = loss
        self.activation = activation
        self.dropout = dropout
        self.learning_rate = learning_rate
        self.max_iter = max_iter
        self.batch_size = batch_size
        self.tol = tol
        self.n_iter_no_change = n_iter_no_change
        self.early_stopping = n_iter_no_change is not None
        self.validation_fraction = validation_fraction
        self.random_state = random_state
        self.softmax = softmax
        self.use_skip_connection = use_skip_connection
        self.use_batch_norm = use_batch_norm
        self.verbose = verbose
        self.device = device
        
    def build_model(self, input_size, output_size):
        """Build the neural network model based on the specified parameters."""
        activations = {
            'identity': nn.Identity(),
            'logistic': nn.Sigmoid(),
            'tanh': nn.Tanh(),
            'relu': nn.ReLU(),
            'silu': nn.SiLU(),
        }
        if self.activation not in activations:
            raise ValueError(f"Unsupported activation function: {self.activation}")
        activation_fn = activations[self.activation]

        self.model_ = Net(
            input_size=input_size,
            output_size=output_size,
            layer_sizes=self.layer_sizes,
            activation_fn=activation_fn,
            dropout=self.dropout, 
            softmax=self.softmax,
            skipconnection=self.use_skip_connection,
            batchnorm=self.use_batch_norm
        )
        
        # Move the model to the specified device (CPU or GPU)
        self.model_.to(self.device)
        
        # Initialize loss curves
        self.regression_loss_curve_ = []
        self.validation_loss_curve_ = []
    
    def initialize_weights_with_pca(self, X):
        """
        Initialize the weights of the first layer using PCA loadings.
        """
        pca = PCA(n_components=self.layer_sizes[0], random_state=self.random_state)
        pca.fit(X)
        components = pca.components_  # shape: (n_components, n_features)
        
        # Convert to torch tensor with type float32 and move to the proper device
        weight = torch.from_numpy(components.astype(np.float32)).to(self.device)
        self.model_.regression_layers[0].linear.weight.data = deepcopy(weight)
        self.model_.regression_layers[0].linear.bias.data.zero_()  # Set biases to zero
        
    def fit(self, X, y, refit=False):
        """
        Fit the model to data matrix X and target y.
        """
        X, y = check_X_y(X, y, accept_sparse=False, dtype=float, multi_output=True)
        input_size = X.shape[-1]
        output_size = y.shape[-1]
        
        y = y.reshape(-1, output_size)
        y = np.clip(y.copy(), self.dtl, 1.0)
            
        if not refit:
            self.build_model(input_size, output_size)
            self.initialize_weights_with_pca(X)
        
        if self.verbose:
            print("Fitting model")
        self._fit(X, y)
        return self
    
    def _fit(self, X, y):
        # Split data into training and validation sets
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=self.validation_fraction, random_state=self.random_state
        )

        n_no_improvement = 0
        best_loss = np.inf

        # Create tensors and ensure they are float32
        X_train_tensor = torch.from_numpy(X_train.astype(np.float32))
        y_train_tensor = torch.from_numpy(y_train.astype(np.float32))
        # Move validation tensors to the specified device
        X_val_tensor = torch.from_numpy(X_val.astype(np.float32)).to(self.device)
        y_val_tensor = torch.from_numpy(y_val.astype(np.float32)).to(self.device)
        
        train_dataset = torch.utils.data.TensorDataset(X_train_tensor, y_train_tensor)
        train_loader = torch.utils.data.DataLoader(
            train_dataset, batch_size=self.batch_size, shuffle=True
        )
                                    
        optimizer = optim.Adam(
            filter(lambda p: p.requires_grad, self.model_.parameters()),
            lr=self.learning_rate
        )

        for epoch in range(self.max_iter):
            self.model_.train()
            running_regression_loss = 0.0
            for batch_X, batch_y in train_loader:
                # Move batch tensors to the device
                batch_X = batch_X.to(self.device)
                batch_y = batch_y.to(self.device)
                optimizer.zero_grad()
                regression_output = self.model_(batch_X)
                regression_output = torch.clamp(regression_output, self.dtl, 1.0)
                loss_value = self.loss(regression_output, batch_y)
                running_regression_loss += loss_value.item() * batch_X.size(0)
                loss_value.backward()
                optimizer.step()

            epoch_loss = running_regression_loss / len(train_dataset)
            self.regression_loss_curve_.append(epoch_loss)

            self.model_.eval()
            with torch.no_grad():
                regression_output_val = self.model_(X_val_tensor)
                regression_output_val = torch.clamp(regression_output_val, self.dtl, 1.0)
                val_loss = self.loss(regression_output_val, y_val_tensor).item()
                self.validation_loss_curve_.append(val_loss)

            if self.verbose:
                print(f"Epoch {epoch+1}/{self.max_iter}, Training Loss: {epoch_loss:.6f}, "
                      f"Validation Loss: {val_loss:.6f}", end="")

            if val_loss < best_loss - self.tol:
                best_loss = val_loss
                n_no_improvement = 0
                best_state = deepcopy(self.model_.state_dict())
                print("*")
            else:
                n_no_improvement += 1
                print("")
                
            if n_no_improvement >= self.n_iter_no_change:
                if self.verbose:
                    print("Early stopping")
                break

        if self.early_stopping and 'best_state' in locals():
            self.model_.load_state_dict(best_state)
        
    def predict(self, X):
        """
        Predict using the multi-layer perceptron model.
        """
        X = check_array(X, accept_sparse=False, dtype=float)
    
        self.model_.eval()
        with torch.no_grad():
            # Convert input to torch.float32 and move to device
            X_tensor = torch.from_numpy(X.astype(np.float32)).to(self.device)
            regression_output = self.model_(X_tensor).cpu().numpy()
        return np.clip(regression_output, self.dtl, 1)
