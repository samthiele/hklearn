import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin, MultiOutputMixin
from tqdm import tqdm
import time
from hklearn.sampling import random_sample, stratified_sample

try:
    import torch
    from torch import nn, optim
    import copy
except ModuleNotFoundError:
    print("Pytorch must be installed to create and run MHP models. Please install it.")

class MHP(BaseEstimator, RegressorMixin, MultiOutputMixin, nn.Module):

    """
    A scikit-learn compatible estimator class implementing a multi-headed perceptron 
    estimator, designed to help fuse multi-sensor spectral data and predict the target variable.

    Note that this requires pytorch.
    """

    def __init__(self, input_dims : list, 
                 output_dims : int, *, head_size : int = 32, 
                 interference : bool = False,
                 cdim : float = 1.0, trunkShape : tuple = (20,),
                 softmax : bool = False, 
                 loss=nn.MSELoss(reduction="mean"), 
                 learning_rate_init : float = 1e-4, 
                 batch_size : int = 8, shuffle : bool = True, weight_decay : float = 0.0):
        """
        Construct a multi-headed perceptron model (MHP).
        
        :param input_dims: A list specifying the dimension of each input vector. A separate head will be created
                           for each entry in this list.
        :param output_dims: An integer specifying the number of outputs from this model.
        :param head_size: The number of neurons in each head. If int, the same number is used for each head,
                          or a list can be used to specify different sizes for each head.
        :param interference: If true, two perceptron layers will be included for each head, and then combined 
                             such that: output = (head1(X) / (1+head2(X))). Default is False.
        :param cdim: The number of neurons in the layer that follows concatenation. This can be expressed as a 
                     fraction of the size of the concatenated vector (sum of all head sizes), if a float is passed, or
                     set explicitely (if an integer is passed).
        :param trunkShape: A tuple setting the number of neurons in any following fully-connected hidden layers, 
                     or None if none should be added.
        :param softmax: True if a softmax function should be used to ensure outputs sum to one. Default is False.
        :param loss: The loss function to use. Defaults to MSE loss.
        :param learning_rate_init: Initial learning rate for ADAM optimizer. Defaults to 1e-4.
        :param batch_size: Batch size for stochastic gradient decent.
        :param shuffle: True (default) if training data should be shuffled during decent.
        :param weight_decay: Weight decay (regularisation) term to encourage neurons to have small values. Default is 0 (disabled). 
        """
        super().__init__()
        
        # store hyperparams
        self.input_dims = input_dims
        self.output_dims = output_dims
        self.head_size = head_size
        self.batch_size = batch_size
        self.learning_rate_init = learning_rate_init
        self.loss = loss
        self.softmax = softmax
        self.input_dims = input_dims
        self.output_dims = output_dims
        self.shuffle = shuffle
        self.interference = interference
        self.weight_decay = weight_decay
        self.cdim = cdim
        self.trunkShape = trunkShape
        
    def _setup(self):
        """
        Construct the NN architecture. This is run automatically every time fit(...) is called.
        """
        # Define a head(s) for each sensor
        self.heads = []
        if isinstance( self.output_dims, int ):
            head_size = [self.head_size for i in self.input_dims] # make a list of sizes for each head
        else:
            head_size = list(self.head_size)
        for n,d in zip(self.input_dims, head_size):
            self.heads.append(
                nn.Sequential(
                    nn.Linear(n, d),
                    nn.ReLU(),
                )
            )
        
        if self.interference: # Define a second (interfering) head for each sensor. This allows more non-linearity.
            self.heads2 = []
            for n,d in zip(self.input_dims, head_size):
                self.heads2.append(
                    nn.Sequential(
                        nn.Linear(n, d),
                        nn.ReLU(),
                    )
                )
        
        # Define hidden layers after concatenating (fusing) the inputs
        n = np.sum(head_size)
        if isinstance(self.cdim, float):
            self.cdim = int( n * self.cdim )
        i = self.cdim
        if self.trunkShape is not None: # define body section first
            _trunk = []
            
            for j in self.trunkShape:
                _trunk.append( nn.Linear( i, j), )
                _trunk.append( nn.ReLU() )
                i = j # output becomes input for next layer
            self.trunk = nn.Sequential(
                nn.Linear( n, self.cdim),
                nn.ReLU(),
                *_trunk # hidden layers
            )
        
        # define final output layer
        if self.softmax:
            self.output_layer = nn.Sequential(
                nn.Linear( i, self.output_dims ), # final layer
                nn.Softmax() # outputs must sum to 1
            )
        else:
            self.output_layer = nn.Sequential(
                nn.Linear( i, self.output_dims ), # final layer
            )
        
        # store shape for reference
        #self.shape = (n, int(h*n*len(self.heads)), f, stack.y().shape[-1] )
        self.shape = [[m[0].in_features for m in self.heads] ]
        self.shape += [l.out_features for l in self.trunk if hasattr(l, 'out_features')]
        self.shape += [self.output_dims]
        
    def forward(self, X):
        """
        Handle sensor concatenation and pass through fusion layer to output. This function
        runs the model as per the typical pytorch structure.
        """
        # evaluate layers for each head
        head_inputs = self.splitX(X)
        output = [h(i) for h,i in zip(self.heads, head_inputs)]
        
        if self.interference: # divide output of one head by the output of the other (+1 to avoid div0 errors)
            output2 = [h(i) for h,i in zip(self.heads2, head_inputs)]
            output = [o1 / (o2+1) for o1,o2 in zip(output, output2)] # interference 
        
        # concatenate the outputs from each head
        output = torch.cat(output, dim=1)
        
        # pass through the shared layers
        output = self.trunk(output)
        
        # and finally generate the output using the last layer
        output = self.output_layer( output )
        return output
    
    def splitX( self, X : np.ndarray ):
        """
        Split a concatenated input vector into individual slices (one for each head). The sum of the head dimensions
        must equal the size of the last dimension of X.
        """
        return [X[...,int(np.sum(self.input_dims[:i])):np.sum(self.input_dims[:i+1])] for i,d in enumerate(self.input_dims)]
    
    def fit(self, X : np.ndarray, y: np.ndarray,n_epochs = 50, init=None,  groups=None, validation=0, test=None, vb=True, gf=False):
        
        """
        Fit this model to a dataset, following sklearn syntax. 

        :param X: a numpy array with shape (n,b) containing n spectral measurements with b bands.
        :param y: a numpy array with shape (n,c) containing the abundance of c components in n samples.
        :param n_epochs: the number of epochs to run the model fitting for.
        :param init: initial model weight dictionary to load before training.
        :param groups: a numpy array with group IDs, or None to disable. To ensure balanced training, validation and minibatch samples will be drawn equally from each group.
        :param validation: a fraction between 0 and 1 defining the size of a validation set that is randomly selected from X and y. Set as 0 to
                           not use a validation set.
        :param test: a tuple containing (X, y) for some arbitrary test dataset. Only used for plotting.
        :param vb: True if a progress bar should be created. Default is True.
        :param gf: True if a epoch vs loss plot should be created and dynamically displayed. Default is False.
        """
        # setup model
        self._setup()
        
        # setup optimizer
        optimizer = optim.Adam(self.parameters(), lr=self.learning_rate_init, weight_decay=self.weight_decay)
        
        # and log training history
        self.train_history = []
        self.validation_history = []
        self.test_history = []
        
        # Hold the best model
        self.best_loss = np.inf   # init to infinity
        best_weights = None
        if init is not None:
            # set weights
            self.load_state_dict( copy.deepcopy(init.state_dict()) )
            
        # sort out groups
        if groups is not None:
            gids, counts = np.unique(groups, return_counts=True)

        # make X and y torch tensors
        X = torch.Tensor(X)
        y = torch.Tensor(y)
        if test is not None:
            Xt = torch.Tensor(test[0])
            yt = torch.Tensor(test[1])
        if validation > 0: # split out validation set
            if groups is None:
                validation = random_sample( len(y), int(validation * len(y) ) )# random validation split
            else:
                n = int( np.min( counts ) * validation )
                assert n > 0, "Could not generate valid validation split as smallest class has size %d."%(np.min(counts))

                validation = stratified_sample( groups, n ) # stratified validation split
                groups = groups[~validation] # only keep groups for our training split
            
            # apply split
            Xv = X[validation]
            yv = y[validation]
            X = X[~validation]
            y = y[~validation]
            validation = True # we now have a validation split!
        else: validation = False

        # train
        tt = time.time()
        loop = range(n_epochs)
        if vb:
            loop = tqdm( loop, unit=" epochs", mininterval=0, leave=True )
            loop.set_description(f"Training")
        
        # compute how many batches should be in each epoch (duplication means these aren't strictly epochs, but close enough....)
        if groups is None:
            nbatches = int( X.size()[0] / self.batch_size) # batches defined by size
        else:
            nbatches = int( X.size()[0] / (self.batch_size * len(gids)) ) # batches are defined by n-samples per group
        for epoch in loop:
            
            # optimise
            self.train() # start keeping track of gradients
            for i in range(0, nbatches):
                # get batch
                if groups is None:
                    minbatch = random_sample( len(y), self.batch_size ) # random validation split
                else:
                    minbatch = stratified_sample( groups, self.batch_size ) # sample n-samples from each group to define minibatch
                batch_x = X[minbatch]
                batch_y = y[minbatch]

                # optimise
                optimizer.zero_grad()
                loss = self.loss( self(batch_x) , batch_y) # compute loss
                loss.backward() # back-propagate 
                optimizer.step() # update and go to next minibatch

            self.eval() # change from training to evaluation mode
            
            # evaluate
            outputs = self(X)
            loss = float( self.loss(outputs, y) )
            self.train_history.append(loss)
            if validation:
                loss = float( self.loss( self(Xv), yv ) )
                self.validation_history.append( loss )
            
            # Store best model
            if np.isfinite(loss) and (loss <= self.best_loss):
                self.best_loss = loss
                best_weights = copy.deepcopy(self.state_dict())
            else:
                self.load_state_dict(best_weights) # Restore best model so far
            
            if vb and (test is None): # print progress
                loop.set_postfix(train_loss=self.best_loss)
                
            # Evaluate also on test set?
            if test is not None:
                test_loss = float( self.loss( self(Xt), yt ) )
                self.test_history.append( test_loss )
                if vb: # print progress
                    loop.set_postfix(train_loss=self.best_loss, test_loss=test_loss)
            
            if gf and ((time.time()-tt) > 2): # don't plot too often...
                import matplotlib.pyplot as plt
                plt.clf()
                if len(self.validation_history) > 2:
                    plt.plot(self.validation_history, label="Validation Loss (%.4f)"%self.validation_history[-1])
                if len(self.test_history) > 2:
                    plt.plot(self.test_history, label="Test Loss (%.4f)"%self.test_history[-1])
                if len(self.train_history) > 2:
                    plt.plot(self.train_history, label="Training Loss (%.4f)"%self.train_history[-1])
                    plt.legend()
                    plt.yscale('log')
                    from IPython.display import clear_output, display
                    clear_output(wait=True)
                    display(plt.gcf())
                tt = time.time()
        return self
                    
    def predict(self, X ):
        """
        Predict the target variable from an input vector.
        :param X: A (n,b) numpy array containing a vector of n spectra with b bands.
        :return: A numpy array containing the predicted y-variable.
        """

        return self( torch.Tensor(X) ).detach().numpy()