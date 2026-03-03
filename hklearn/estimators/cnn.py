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

## ----- Custom samplers -----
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

## ----- Loss functions -----  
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

def inv_scale_mse_loss(output, target, epsilon=1e-6, alpha=1.0):
    """
    Compute the inverse-scaled Mean Squared Error loss.
    """
    squared_error = (output - target) ** 2  # shape: [batch_size, num_outputs]
    
    mean_targets = torch.mean(torch.abs(target), dim=0).detach()  # shape: [num_outputs]
    weights = 1.0 / ((mean_targets + epsilon) ** alpha)  # Higher weight for smaller targets
    
    weighted_error = squared_error * weights.unsqueeze(0)
    loss = torch.mean(weighted_error)
    return loss

## ----- MLP network -----
class MLPLayer(nn.Module):
    """
    Class used internally to represent a single layer in an MLP network.
    """
    def __init__(self, in_features, out_features, activation_fn, dropout=0, 
                 use_batch_norm=False, use_skip_connection=False):
        super(MLPLayer, self).__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.activation_fn = activation_fn

        # batch norm
        self.use_batch_norm = use_batch_norm
        if use_batch_norm:
            self.batch_norm = nn.BatchNorm1d(out_features)
        else:
            self.batch_norm = None

        # dropout layer
        self.use_dropout = (dropout > 0)
        if self.use_dropout:
            self.dropout = nn.Dropout(p=dropout)
        else:
            self.dropout = None
        
        # skip-connections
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

# Define class for holding MLP network
class Net(nn.Module):
    """
    Class used internally to store MLP networks.
    """
    def __init__(self, cnn_heads, output_size, layer_sizes, activation_fn, dropout, softmax,
                 batchnorm, skipconnection):
        super(Net, self).__init__()
        self.activation_fn = activation_fn
        self.cnn_heads = cnn_heads
        # Sensor sizes
        self.sensor_sizes = [head.input_size for head in cnn_heads]
        self.head_out_sizes = [head.hidden_size for head in cnn_heads]

        # Determine network shape
        layer_sizes = [sum(self.head_out_sizes)] + list(layer_sizes)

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
        # Split the spectrum into different heads
        split_spectra = []
        head_outputs = []
        start_idx = 0
        for i, head in enumerate(self.cnn_heads):
            end_idx = start_idx + self.sensor_sizes[i]
            split_spectra.append(x[:, start_idx:end_idx].unsqueeze(1))
            start_idx = end_idx
            head_outputs.append(head(split_spectra[i]))

        # Concatenate
        combined = torch.cat(head_outputs, dim=1)
        x = combined

        for layer in self.regression_layers:
            x = layer(x)

        return x
    
class SpectralHead(nn.Module):
    def __init__(self, input_size, conv_kernel_size, conv_stride, conv_padding,
                 out_channels, hidden_size, dropout_prob, device):
        """
        Initialize the spectral head.
        """
        super(SpectralHead, self).__init__()
        # Compute the output size of the conv layer.
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.conv_output_size = (input_size - conv_kernel_size + 2 * conv_padding) // conv_stride + 1
        
        self.conv = nn.Conv1d(in_channels=1, out_channels=out_channels, 
                              kernel_size=conv_kernel_size, stride=conv_stride, padding=conv_padding, device=device)
        self.bn = nn.BatchNorm1d(out_channels, device=device)
        self.relu = nn.SiLU()
        self.dropout = nn.Dropout(dropout_prob)
        self.flatten = nn.Flatten()
        self.fc = nn.Linear(self.conv_output_size * out_channels, hidden_size, device=device)
        self.device = device
        
    def forward(self, x):
        """
        Forward pass through the spectral head.
        """
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.flatten(x)
        x = self.fc(x)
        x = self.relu(x)
        return x

class CNNRegressor(BaseEstimator, RegressorMixin):
    """
    PyTorch implementation of an MLP Regressor with batch normalization, skip connections,
    dropout layers, early stopping and optional GPU support.
    """
    def __init__(self, head_size=256, layer_sizes=[1024, 512, 32], dtl=0.025,
                 loss=inv_scale_mse_loss, activation='gelu', dropout=0, softmax=True, use_batch_norm=False,
                 use_skip_connection=True, learning_rate=0.001, max_iter=200, batch_size=32, tol=1e-4,
                 n_iter_no_change=10, cnn_params={'conv_kernel_size': [40, 30, 20], 'conv_stride': 1, 'conv_padding': 1, 'out_channels': 4},
                 validation_fraction=0.1, random_state=None, verbose=False, device='cpu', sample_based=True):
        
        self.layer_sizes = layer_sizes
        self.dtl = dtl
        self.loss = loss
        self.head_size = head_size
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
        self.cnn_params = cnn_params
        self.device = device
        self.sample_based = sample_based
        
    def build_model(self, head_input_sizes, output_size):
        """Build the neural network model based on the specified parameters."""
        activations = {
            'identity': nn.Identity(),
            'logistic': nn.Sigmoid(),
            'tanh': nn.Tanh(),
            'relu': nn.ReLU(),
            'silu': nn.SiLU(),
            'gelu': nn.GELU(),
        }
        if self.activation not in activations:
            raise ValueError(f"Unsupported activation function: {self.activation}")
        activation_fn = activations[self.activation]

        self.heads = []
        for i in range(len(head_input_sizes)):
            head = SpectralHead(head_input_sizes[i], self.cnn_params["conv_kernel_size"][i],
                                self.cnn_params["conv_stride"], self.cnn_params["conv_padding"],
                                self.cnn_params["out_channels"], self.head_size, self.dropout, self.device)
            self.heads.append(head)

        self.model_ = Net(
            cnn_heads=self.heads,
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
        
        # Attributes to be set during fitting
        self.regression_loss_curve_ = []
        self.validation_loss_curve_ = []
    
    def initialize_weights_with_pca(self, X):
        """
        Initialize the weights of the first layer using PCA loadings.
        """
        pca = PCA(n_components=self.layer_sizes[0], random_state=self.random_state)
        pca.fit(X)
        components = pca.components_  # shape (n_components, n_features)
        
        # Convert to torch tensor with float32 and send to the correct device
        weight = torch.from_numpy(components.astype(np.float32)).to(self.device)
        self.model_.regression_layers[0].linear.weight.data = deepcopy(weight)
        self.model_.regression_layers[0].linear.bias.data.zero_()
        
    def fit(self, X, y, head_input_sizes, refit=False):
        """
        Fit the model to data matrix X and target y.
        """
        X, y = check_X_y(X, y, accept_sparse=False, dtype=float, multi_output=True)
        input_size = head_input_sizes
        output_size = y.shape[-1]
        
        y = y.reshape(-1, output_size)
        y = np.clip(y.copy(), self.dtl, 1.0)
            
        if not refit:
            self.build_model(input_size, output_size)
            # Optionally initialize weights using PCA:
            # self.initialize_weights_with_pca(X)
        
        if self.verbose:
            print("Fitting model")
        self._fit(X, y)
        return self
    
    def _fit(self, X, y):
        # Split data into training and validation sets
        # Extract the train and test subsets
        if self.sample_based:
            idxs = np.argsort(y, axis=0)[::-1][:10]
            rest_idxs = np.delete(np.arange(y.shape[0]), idxs.ravel())
            ab_train, ab_valid = train_test_split(idxs, test_size=self.validation_fraction, random_state=self.random_state)
            ab_train, ab_valid = ab_train.ravel(), ab_valid.ravel()
            rest_train, rest_valid = train_test_split(rest_idxs, test_size=self.validation_fraction, random_state=self.random_state)
            train_idxs, valid_idxs = np.hstack([ab_train, rest_train]), np.hstack([ab_valid, rest_valid])

            # Convert to torch.tensor
            X_train, y_train = X[train_idxs], y[train_idxs]
            X_val, y_val = X[valid_idxs], y[valid_idxs]
        else:
            # Split data into training and validation sets
            X_train, X_val, y_train, y_val = train_test_split(
                X, y, test_size=self.validation_fraction, random_state=self.random_state
            )

        # Init loss
        n_no_improvement = 0
        best_loss = np.inf

        # Create tensors on CPU; later move batches to the device during training.
        X_train_tensor = torch.from_numpy(X_train.astype(np.float32)).to(self.device)
        y_train_tensor = torch.from_numpy(y_train.astype(np.float32)).to(self.device)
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
                # Move the batch tensors to the specified device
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
                val_loss = smape_loss(regression_output_val, y_val_tensor).item()
                self.validation_loss_curve_.append(val_loss)

            if self.verbose:
                print(f"Epoch {epoch+1}/{self.max_iter}, Training Loss: {epoch_loss:.6f}, "
                      f"Validation Loss: {val_loss:.6f}", end="")

            if val_loss < best_loss - self.tol:
                best_loss = val_loss
                n_no_improvement = 0
                best_state = deepcopy(self.model_.state_dict())
                print("*", flush=True)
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
            # Convert input to torch.float32 and move to the correct device
            X_tensor = torch.from_numpy(X.astype(np.float32)).to(self.device)
            regression_output = self.model_(X_tensor).cpu().numpy()
        return np.clip(regression_output, self.dtl, 1)