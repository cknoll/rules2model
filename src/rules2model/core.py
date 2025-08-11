import numpy as np
import sympy as sp
from sympy.core.relational import _Inequality, _Greater, _Less
from scipy.optimize import minimize
from scipy.special import softmax
import pickle
import os
from .release import __version__

# for debugging
from ipydex import IPS




class Rules2ClassificationModel:
    """
    A classification model that uses interpretable rules to guide machine learning.

    The model converts logical rules into differentiable expressions using sigmoid
functions,
    allowing for gradient-based optimization while maintaining interpretability.
    """

    def __init__(self, num_x, num_c, sigma=25, class_labels: dict|None = None,
                 backend='sympy', device='cpu'):
        """
        Initialize the Rules2ClassificationModel.

        Args:
            num_x (int): Number of input variables (x0, x1, ..., x_{num_x-1})
            num_c (int): Number of classes (c0, c1, ..., c_{num_c-1})
            sigma (float): Parameter for sigmoid function steepness
            class_labels (dict, optional): Mapping from class indices to class names
            backend (str): Backend to use ('sympy' or 'pytorch')
            device (str): Device for PyTorch backend ('cpu' or 'cuda')
        """
        self.num_x = num_x
        self.num_c = num_c
        self.sigma = sigma
        self.backend = backend
        self.device = device
        self.pytorch_model = None
        self._pytorch_backend_available = self._check_pytorch_availability()

        # Create sympy symbols for input variables (x0, x1, ..., x_{num_x})
        self.xx = [sp.Symbol(f'x{i}', real=True) for i in range(1, num_x + 1)]

        # Create sympy symbols for classes (c1, ..., c_{num_c})
        self.cc = [sp.Symbol(f'c{i}', real=True) for i in range(1, num_c + 1)]

        # Create convenient attributes for accessing variables
        for x in self.xx:
            setattr(self, x.name, x)
        for c in self.cc:
            setattr(self, c.name, c)

        # Storage for rules and parameters
        self.rules = []  # List of (condition_expr, affected_classes, description)
        self.pp = []  # List of parameter symbols (p0, p1, ...)
        self.P_original = []  # Original parameter values
        self.P = []  # Current parameter values (modified during training)

        # Weight matrix will be initialized when rules are added
        self.ww = None  # Symbolic weight matrix
        self.W_original = None  # Original numerical weight matrix
        self.W = None  # Current numerical weight matrix

        # All trainable parameters (will include both pp and flattened ww)
        self.all_params = []

        # Compiled model function (will be created when needed)
        self._model_func = None
        self._jacobian_func = None

        self._symbolic_model_output = None
        self._rule_expressions = None
        self._jacobian_matrix = None
        self._all_vars = None
        self.c: dict[str, sp.Symbol]|None = None

        self.relevant_classes: set
        self.unmentioned_classes: set
        self.unmentioned_class_int_labels: list[int]
        self.index_map_o2n: dict[int, int]
        self.index_map_n2o: dict[int, int]

        if class_labels:
            assert isinstance(class_labels, dict)
            self.class_labels: dict[int, str] = class_labels
            self.c = {}
            self.process_class_labels()

    def _check_pytorch_availability(self) -> bool:
        """Check if PyTorch is available"""
        try:
            import torch
            return True
        except ImportError:
            return False

    def process_class_labels(self):
        """
        This method allows to access the class symbols by using the class name
        """
        assert len(self.cc) == len(self.class_labels)
        for c_symb, (k, cls_name) in zip(self.cc, self.class_labels.items()):
            assert c_symb.name.endswith(str(k))
            self.c[cls_name] = c_symb

    def new_param(self, initial_value):
        """
        Create a new trainable parameter with an initial guess.

        Args:
            initial_value (float): Initial value for the parameter

        Returns:
            sympy.Symbol: The parameter symbol that can be used in expressions
        """
        param_symbol = sp.Symbol(f'p{len(self.pp)}', real=True)
        self.pp.append(param_symbol)
        self.P_original.append(initial_value)
        self.P.append(initial_value)
        return param_symbol

    # Shortcut property for new_param method
    @property
    def p(self):
        """Shortcut for creating new parameters: r.p(0.5) instead of
r.new_param(0.5)"""
        return self.new_param

    def conv_condition2sigmoid_expr(self, condition):
        """
        Convert condition to sigmoid expression
        For expressions like x > z, we create sigmoid(sigma * (x - z))
        This makes the model differentiable
        """

        assert isinstance(condition, _Inequality)
        if isinstance(condition, _Greater):
            expr = condition.lhs - condition.rhs
        elif isinstance(condition, _Less):
            expr = condition.rhs - condition.lhs
        else:
            msg = f"Unexpected type of condition: {type(condition)}"
            raise TypeError(msg)

        sigmoid_expr = 1 / (1 + sp.exp(-self.sigma * expr))
        return sigmoid_expr

    def add_rule(self, condition, affected_classes: tuple|sp.Symbol, description=""):
        """
        Add a rule to the model.

        Args:
            condition (sympy expression): Boolean condition (e.g., x1 > p0)
            affected_classes (tuple): Classes affected by this rule (e.g., (c0, c1))
            description (str): Human-readable description of the rule
        """

        if isinstance(affected_classes, sp.Symbol):
            affected_classes = (affected_classes,)

        self.rules.append((self.conv_condition2sigmoid_expr(condition), affected_classes, description))

    def new_condition(self, condition, description=""):
        """
        Create a new rule but don't add it to the model yet.
        This allows for combining rules before adding them.

        Args:
            condition (sympy expression): Boolean condition (e.g., x1 > p0)
            affected_classes (tuple): Classes affected by this rule (e.g., (c0, c1))
            description (str): Human-readable description of the rule

        Returns:
            dict: Rule object that can be used with or_combine_rules
        """
        condition = {
            'condition_expr': self.conv_condition2sigmoid_expr(condition),
            'description': description
        }
        return condition

    def or_combine_conditions(self, *conditions: tuple[dict], affected_classes: tuple, description: str|None=None):
        """
        Combine multiple conditions with OR logic and add the combined rule to the model.

        Args:
            *conditions: condition objects created with new_condition()
            *affected_classes: classes affected by the combined rule
        """
        if len(conditions) < 2:
            raise ValueError("At least 2 rules are required for OR combination")

        # Combine affected classes (union of all affected classes)
        descriptions = []

        # Create OR expression: 1 - (1-r1) * (1-r2) * ... * (1-rn)
        combined_expr = 1
        for rule in conditions:
            if rule['description']:
                descriptions.append(rule['description'])
            combined_expr *= (1 - rule['condition_expr'])

        # This ensures the combined rule is triggered if at least one part-rule is triggered
        combined_expr = 1 - combined_expr

        if description is None:
            # Create combined description
            description = f"OR({', '.join(descriptions)})"

        if isinstance(affected_classes, sp.Symbol):
            affected_classes = (affected_classes,)
        # Add the combined rule to the model
        self.rules.append((combined_expr, affected_classes, description))

    def and_combine_conditions(self, *conditions: tuple[dict], affected_classes: tuple, description: str|None=None):
        """
        Combine multiple conditions with AND logic and add the combined rule to the model.
        """
        if len(conditions) < 2:
            raise ValueError("At least 2 rules are required for AND combination")

        # Combine affected classes (intersection of all affected classes)
        descriptions = []

        # Create AND expression: r1 * r2 * ... * rn
        combined_expr = 1
        for rule in conditions:
            if rule['description']:
                descriptions.append(rule['description'])
            combined_expr *= rule['condition_expr']

        if description is None:
            # Create combined description
            description = f"AND({', '.join(descriptions)})"

        if isinstance(affected_classes, sp.Symbol):
            affected_classes = (affected_classes,)
        # Add the combined rule to the model
        self.rules.append((combined_expr, affected_classes, description))

    def create_symbolic_model(self) -> None:
        """
        Create symbolic model output and model functions.

        This method is called after rules are added and/or modified.
        It creates symbolic expressions for all rule evaluations and
        the weight matrix multiplication.
        The result is a symbolic output that can be evaluated with
        the current values of the model parameters.

        :raises ValueError: If no rules have been added to the model.
        """

        # identify unmentioned classes
        self.relevant_classes = set()
        for _, affected_classes, _ in self.rules:
            self.relevant_classes.update(affected_classes)
        self.unmentioned_classes = set(self.cc) - self.relevant_classes

        self._adapt_model_for_unused_classes()

        if len(self.rules) == 0:
            raise ValueError("No rules have been added to the model")
        # Reinitialize weight matrix when rules change
        self._initialize_weight_matrix()

        # Create symbolic expressions for all rule evaluations
        self._rule_expressions = [rule_expr for rule_expr, _, _ in self.rules]

        # Create symbolic weight matrix multiplication
        rv_vector = sp.Matrix(self._rule_expressions)
        self._symbolic_model_output = self.ww * rv_vector

        # Create lambdified functions
        self._all_vars = self.xx + self.all_params

        self._create_model_functions()

    def create_pytorch_model(self, device=None):
        """Compile symbolic model to PyTorch"""

        if self.pytorch_model is not None:
            return

        if device is None:
            device = self.device

        # Ensure symbolic model exists
        if self._symbolic_model_output is None:
            self.create_symbolic_model()

        # Import here to avoid dependency issues
        from .pytorch_backend import SymbolicToPyTorchCompiler, Rules2ModelPyTorch

        # Create PyTorch model
        self.pytorch_model = Rules2ModelPyTorch(
            rules=self.rules,
            weight_matrix=self.ww,
            input_symbols=self.xx,
            param_symbols=self.pp,
            initial_param_values=self.P,
            initial_weights=self.W,
            r2m=self,
        ).to(device)

        return self.pytorch_model

    def _adapt_model_for_unused_classes(self):
        """
        Adapt the model to ignore unused classes by removing them from the model.
        This reduces the model size and computational complexity.
        """
        if not self.unmentioned_classes:
            # No unused classes, nothing to do
            return

        # Update class symbols and attributes
        self.original_cc = self.cc
        self.cc: list[sp.Symbol] = []
        self.class_usage_mask: list[bool] = []
        self.unmentioned_class_int_labels = []

        # maps old index (w.r.t. self.cc) to new index
        self.index_map_o2n = {}
        # maps new index (w.r.t. self.cc) to old index
        self.index_map_n2o = {}

        for orig_idx, c_symb in enumerate(self.original_cc):
            if c_symb not in self.unmentioned_classes:
                new_idx = len(self.cc)
                self.index_map_o2n[orig_idx] = new_idx
                self.index_map_n2o[new_idx] = orig_idx
                self.cc.append(c_symb)
                # note: class labels are 1-based
                self.class_usage_mask.append(True)
            else:
                self.unmentioned_class_int_labels.append(int(c_symb.name[1:]))
                self.class_usage_mask.append(False)
        self.num_c = len(self.cc)

    def _initialize_weight_matrix(self):
        """
        Initialize the symbolic and numerical weight matrices.

        The weight matrix W has shape (num_classes, num_rules).
        - If a rule affects a class: weight = 1 (trainable parameter)
        - If a rule doesn't affect a class: weight = 0 (fixed)
        """
        num_rules = len(self.rules)
        if num_rules == 0:
            return

        # Create symbolic weight matrix
        ww_elements = []
        W_original_elements = []
        W_elements = []

        for i in range(self.num_c):  # For each class
            row_ww = []
            row_W_orig = []
            row_W = []

            for j in range(num_rules):  # For each rule
                _, affected_classes, _ = self.rules[j]

                if self.cc[i] in affected_classes:
                    # This rule affects this class - create trainable parameter
                    w_symbol = sp.Symbol(f'w_{i}_{j}', real=True)
                    row_ww.append(w_symbol)
                    row_W_orig.append(1.0)  # Initialize with 1
                    row_W.append(1.0)
                else:
                    # This rule doesn't affect this class - fixed at 0
                    row_ww.append(0)
                    row_W_orig.append(0.0)
                    row_W.append(0.0)

            ww_elements.append(row_ww)
            W_original_elements.append(row_W_orig)
            W_elements.append(row_W)

        self.ww = sp.Matrix(ww_elements)
        self.W_original = np.array(W_original_elements)
        self.W = np.array(W_elements)

        # Update all_params to include both pp and non-zero elements of ww
        self.all_params = list(self.pp)  # Parameter symbols

        # Add weight symbols that are not zero
        for i in range(self.num_c):
            for j in range(num_rules):
                if self.ww[i, j] != 0:  # If it's a symbol (not zero)
                    self.all_params.append(self.ww[i, j])

    def model(self, X, P=None):
        """
        Evaluate the model for given inputs and parameters.

        Args:
            X (array-like): Input values for x0, x1, ..., x_{num_x-1}
            P (array-like, optional): Parameter values. If None, uses current self.P
and self.W

        Returns:
            numpy.ndarray: Classification scores for each class
        """
        if len(self.rules) == 0:
            raise ValueError("No rules have been added to the model")

        X = np.array(X)
        if len(X) != self.num_x:
            raise ValueError(f"Expected {self.num_x} input values, got {len(X)}")

        if P is not None:
            # Use provided parameters
            param_values = P[:len(self.pp)]  # Parameter values
            weight_values = P[len(self.pp):]  # Weight values

            # Reconstruct weight matrix from provided values
            W_current = np.zeros((self.num_c, len(self.rules)))
            weight_idx = 0
            for i in range(self.num_c):
                for j in range(len(self.rules)):
                    if self.ww[i, j] != 0:  # If it's a trainable parameter
                        W_current[i, j] = weight_values[weight_idx]
                        weight_idx += 1
        else:
            # Use current model parameters
            param_values = self.P
            W_current = self.W

        # Evaluate each rule expression
        rv_vector = np.zeros(len(self.rules))

        for j, (rule_expr, _, _) in enumerate(self.rules):
            # Create substitution dictionary
            subs_dict = {}

            # Substitute input variables
            for i, x_val in enumerate(X):
                subs_dict[self.xx[i]] = x_val

            # Substitute parameters
            for i, p_val in enumerate(param_values):
                subs_dict[self.pp[i]] = p_val

            # Evaluate the rule expression
            rv_vector[j] = float(rule_expr.subs(subs_dict))

        # Calculate regression result: W @ rv_vector
        regression_result = W_current @ rv_vector

        return regression_result

    def model_softmax(self, X, P=None):
        """
        Apply the model and return softmax-normalized probabilities.

        Args:
            X (array-like): Input values
            P (array-like, optional): Parameter values

        Returns:
            numpy.ndarray: Probability distribution over classes
        """
        regression_result = self.model(X, P)
        return softmax(regression_result)

    def predict(self, X, P=None):
        """
        Predict the class for given input.

        Args:
            X (array-like): Input values
            P (array-like, optional): Parameter values

        Returns:
            int: Predicted class label (1-based)
        """
        probabilities = self.model_softmax(X, P)

        new_index = int(np.argmax(probabilities))
        return self.index_map_n2o[new_index]

    def _create_model_functions(self):
        """
        Create compiled functions for the model and its Jacobian.
        This is done for efficiency during optimization.
        """
        assert self._symbolic_model_output is not None

        self._model_func = sp.lambdify(self._all_vars, self._symbolic_model_output, 'numpy')

        # Create Jacobian function
        self._jacobian_matrix = self._symbolic_model_output.jacobian(self.all_params)
        self._jacobian_func = sp.lambdify(self._all_vars, self._jacobian_matrix, 'numpy')

    def _loss_function(self, params, X_data, y_data):
        """
        Categorical cross-entropy loss function.

        Args:
            params (array): Current parameter values
            X_data (array): Input data (N x num_x)
            y_data (array): True class labels (N,)

        Returns:
            float: Loss value
        """
        total_loss = 0.0
        N = len(y_data)

        for i in range(N):
            probabilities = self.model_softmax(X_data[i], params)
            # Avoid log(0) by adding small epsilon
            epsilon = 1e-15
            probabilities = np.clip(probabilities, epsilon, 1 - epsilon)

            # Map original class label (1-based) to new class index (0-based)
            total_loss -= np.log(probabilities[self.index_map_o2n[int(y_data[i]) - 1]])

        return total_loss / N

    def _loss_gradient(self, params, X_data, y_data):
        """
        Gradient of the categorical cross-entropy loss.

        Args:
            params (array): Current parameter values
            X_data (array): Input data (N x num_x)
            y_data (array): True class labels (N,)

        Returns:
            array: Gradient vector
        """
        assert self._jacobian_func is not None

        total_grad = np.zeros(len(params))
        N = len(y_data)

        for i in range(N):
            # Get model output and probabilities
            model_out = self.model(X_data[i], params)
            probabilities = softmax(model_out)

            # Get Jacobian of model output w.r.t. parameters
            all_inputs = list(X_data[i]) + list(params)
            jacobian = np.array(self._jacobian_func(*all_inputs), dtype=float)

            # Gradient of softmax cross-entropy
            grad_softmax = probabilities.copy()
            grad_softmax[self.index_map_o2n[int(y_data[i]) - 1]] -= 1

            # Chain rule: grad_loss = grad_softmax @ jacobian
            total_grad += grad_softmax @ jacobian

        return total_grad / N

    def select_data_for_relevant_classes(self, training_data, pytorch=False):
        # Prepare data
        self._X_data = training_data[:, :-1]  # Input features
        self._y_data = training_data[:, -1]   # Class labels

        # from both x_data and y_data remove those rows where y_data is in self.unmentioned_class_int_labels
        self._X_data = self._X_data[~np.isin(self._y_data, self.unmentioned_class_int_labels)]
        self._y_data = self._y_data[~np.isin(self._y_data, self.unmentioned_class_int_labels)]
        # Map class labels to new 0-based indices (Note: content of y is 1-based)
        self._y_mapped = np.array([self.index_map_o2n[int(y) - 1] for y in self._y_data])

        if pytorch:
            import torch
            # Convert to PyTorch tensors
            self.X_tensor = torch.FloatTensor(self._X_data).to(self.device)
            self.y_tensor = torch.LongTensor(self._y_mapped).to(self.device)
            return self.X_tensor, self. y_tensor
        else:
            return self._X_data, self._y_mapped


    def fit_to_data(self, training_data, max_steps=10, print_info=True):
        """
        Fit the model parameters to training data using gradient-based optimization.

        Args:
            training_data (array): Training data with shape (N, num_x + 1)
                                 Last column contains class labels
            max_steps (int): Maximum number of optimization steps
            print_info (bool): Whether to print optimization progress
        """
        if len(self.rules) == 0:
            raise ValueError("No rules have been added to the model")

        self.select_data_for_relevant_classes(training_data)


        assert self._model_func is not None

        # Initial parameter vector: [p0, p1, ..., w_0_0, w_0_1, ...]
        initial_params = list(self.P)  # Parameter values

        # Add weight values (only for non-zero weights)
        for i in range(self.num_c):
            for j in range(len(self.rules)):
                if self.ww[i, j] != 0:  # If it's a trainable parameter
                    initial_params.append(self.W[i, j])

        initial_params = np.array(initial_params)

        if print_info:
            initial_loss = self._loss_function(initial_params, self._X_data, self._y_data)
            print(f"Initial loss: {initial_loss:.6f}")

        # Optimize using BFGS
        result = minimize(
            fun=self._loss_function,
            x0=initial_params,
            args=(self._X_data, self._y_data),
            method='BFGS',
            jac=self._loss_gradient,
            options={'maxiter': max_steps}
        )

        # Update model parameters with optimized values
        optimized_params = result.x

        # Update parameter values
        self.P = list(optimized_params[:len(self.pp)])

        # Update weight matrix
        weight_idx = len(self.pp)
        for i in range(self.num_c):
            for j in range(len(self.rules)):
                if self.ww[i, j] != 0:  # If it's a trainable parameter
                    self.W[i, j] = optimized_params[weight_idx]
                    weight_idx += 1

        if print_info:
            final_loss = self._loss_function(optimized_params, self._X_data, self._y_data)
            print(f"Final loss: {final_loss:.6f}")

            # Calculate accuracy
            correct_predictions = 0
            for i in range(len(self._y_data)):
                predicted_class = self.predict(self._X_data[i])
                if predicted_class == int(self._y_data[i]):
                    correct_predictions += 1

            accuracy = correct_predictions / len(self._y_data) * 100
            print(f"Training accuracy: {accuracy:.2f}%")

    def _sync_parameters_to_pytorch(self):
        """Sync parameters from SymPy model to PyTorch model"""
        if self.pytorch_model is None:
            return

        # Sync rule parameters (self.P → pytorch_model parameters)
        param_values = self.pytorch_model.get_parameter_values()
        for i, param_sym in enumerate(self.pp):
            if i < len(self.P):
                param_values[str(param_sym)] = self.P[i]
        self.pytorch_model.set_parameter_values(param_values)

        # Sync weight matrix (self.W → pytorch_model weight parameters)
        import torch
        self.pytorch_model.weight_matrix.data = torch.FloatTensor(self.W).to(self.device)

    def _sync_parameters_from_pytorch(self):
        """Sync parameters from PyTorch model back to SymPy model"""
        if self.pytorch_model is None:
            return

        # Extract parameters from PyTorch model
        param_values = self.pytorch_model.get_parameter_values()

        # Update self.P
        for i, param_sym in enumerate(self.pp):
            param_name = str(param_sym)
            if param_name in param_values:
                self.P[i] = param_values[param_name]

        # Update self.W
        self.W = self.pytorch_model.weight_matrix.detach().cpu().numpy()

    def fit_to_data_pytorch(self, training_data, epochs=100, batch_size=32,
                           learning_rate=0.01, print_info=True):
        """Train using PyTorch backend with batch processing"""
        if not self._pytorch_backend_available:
            raise ImportError("PyTorch backend requested but torch not installed. "
                             "Install with: pip install torch")

        if self.pytorch_model is None:
            self.create_pytorch_model()

        import torch
        import torch.nn as nn
        from torch.utils.data import DataLoader, TensorDataset

        self.select_data_for_relevant_classes(training_data, pytorch=True)
        assert isinstance(self.X_tensor, torch.Tensor)
        assert isinstance(self.y_tensor, torch.Tensor)

        # Create DataLoader
        dataset = TensorDataset(self.X_tensor, self.y_tensor)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

        # Setup optimizer and loss
        optimizer = torch.optim.Adam(self.pytorch_model.parameters(), lr=learning_rate)
        criterion = nn.CrossEntropyLoss()

        # Training loop
        self.pytorch_model.train()
        for epoch in range(epochs):
            total_loss = 0.0
            for batch_X, batch_y in dataloader:
                optimizer.zero_grad()
                outputs = self.pytorch_model(batch_X)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()

            if print_info and (epoch + 1) % 2 == 0:
                avg_loss = total_loss / len(dataloader)
                print(f"Epoch [{epoch+1}/{epochs}], Loss: {avg_loss:.6f}")
        # Sync parameters back to SymPy model
        self._sync_parameters_from_pytorch()

        if print_info:
            # Calculate final accuracy
            accuracy = self.calc_accuracy(self.X_tensor, self.y_tensor)
            print(f"Training accuracy: {accuracy:.2f}%")

    def calc_accuracy(self, X_tensor, y_tensor) -> float:
        import torch
        outputs = self.eval_pytorch_model(X_tensor)
        _, predicted = torch.max(outputs, 1)
        accuracy = (predicted == y_tensor).float().mean().item() * 100
        return accuracy

    def eval_pytorch_model(self, X_tensor):
        import torch

        if self.pytorch_model is None:
            self.create_pytorch_model()

        self.pytorch_model.eval()
        with torch.no_grad():
            outputs = self.pytorch_model(X_tensor)
        return outputs

    def save_model(self, filepath: str):
        """
        Save the trained model to a file.

        Args:
            filepath (str): Path where to save the model
        """

        model_data = {
            'num_x': self.num_x,
            'num_c': self.num_c,
            'sigma': self.sigma,
            'backend': self.backend,
            'device': self.device,
            'original_cc': self.original_cc,
            'class_labels': getattr(self, 'class_labels', None),
            'rules': self.rules,
            'pp': self.pp,
            'P_original': self.P_original,
            'P': self.P,
            'W_original': self.W_original,
            'W': self.W,
            'all_params': self.all_params,
            'version': __version__
        }

        # Save PyTorch model state if it exists
        if self.pytorch_model is not None:
            model_data['pytorch_state_dict'] = self.pytorch_model.state_dict()
        else:
            model_data['pytorch_state_dict'] = None

        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)

    @classmethod
    def load_model(cls, filepath: str):
        """
        Load a trained model from a file.

        Args:
            filepath (str): Path to the saved model file

        Returns:
            Rules2ClassificationModel: The loaded model
        """
        with open(filepath, 'rb') as f:
            model_data = pickle.load(f)

        # Create new model instance

        class_labels = model_data.get('class_labels')
        model = cls(
            num_x=model_data['num_x'],
            num_c=len(class_labels),
            sigma=model_data['sigma'],
            class_labels=model_data.get('class_labels'),
            backend=model_data.get('backend', 'sympy'),
            device=model_data.get('device', 'cpu')
        )

        # Restore model state
        model.rules = model_data['rules']
        model.pp = model_data['pp']
        model.P_original = model_data['P_original']
        model.P = model_data['P']
        model.W_original = model_data['W_original']
        model.W = model_data['W']
        model.all_params = model_data['all_params']

        # Recreate symbolic model
        model.create_symbolic_model()

        # Restore PyTorch model if state was saved
        pytorch_state_dict = model_data.get('pytorch_state_dict')
        if pytorch_state_dict is not None:
            model.create_pytorch_model()
            model.pytorch_model.load_state_dict(pytorch_state_dict)

        return model
