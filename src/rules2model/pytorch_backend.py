import torch
import torch.nn as nn
import sympy as sp
import numpy as np
from typing import Dict, List, Tuple, Optional
from sympy.core.relational import _Inequality, _Greater, _Less


class SymbolicToPyTorchCompiler:
    """Converts SymPy expressions to PyTorch operations"""

    def __init__(self, sigma: float = 25):
        self.sigma = sigma
        self.symbol_to_param: Dict[sp.Symbol, nn.Parameter] = {}

    def compile_rule_expression(self, sympy_expr: sp.Expr,
                               input_symbols: List[sp.Symbol],
                               param_symbols: List[sp.Symbol]) -> 'RuleModule':
        """Convert a single rule expression to PyTorch module"""
        
        # Create parameter mapping for this rule
        param_mapping = {}
        for param_sym in param_symbols:
            if param_sym in sympy_expr.free_symbols:
                if param_sym not in self.symbol_to_param:
                    # Initialize parameter with default value (will be set properly later)
                    self.symbol_to_param[param_sym] = nn.Parameter(torch.tensor(1.0))
                param_mapping[param_sym] = self.symbol_to_param[param_sym]
        
        return RuleModule(sympy_expr, len(input_symbols), param_mapping, self.sigma)

    def compile_sigmoid_condition(self, condition_expr: sp.Expr) -> 'SigmoidConditionModule':
        """Convert sigmoid-based condition to PyTorch"""
        return SigmoidConditionModule(condition_expr, self.sigma)

    def create_parameter_mapping(self, param_symbols: List[sp.Symbol],
                                initial_values: List[float]) -> Dict[sp.Symbol, nn.Parameter]:
        """Create mapping from SymPy symbols to PyTorch parameters"""
        param_mapping = {}
        for param_sym, init_val in zip(param_symbols, initial_values):
            param_mapping[param_sym] = nn.Parameter(torch.tensor(float(init_val)))
        
        self.symbol_to_param.update(param_mapping)
        return param_mapping


class RuleModule(nn.Module):
    """PyTorch module for a single rule evaluation"""

    def __init__(self, rule_expr: sp.Expr, input_dim: int, 
                 param_mapping: Dict[sp.Symbol, nn.Parameter], sigma: float):
        super().__init__()
        self.rule_expr = rule_expr
        self.input_dim = input_dim
        self.sigma = sigma
        
        # Register parameters
        self.param_dict = nn.ParameterDict()
        for sym, param in param_mapping.items():
            self.param_dict[str(sym)] = param
        
        # Store the expression for evaluation
        self.sympy_expr = rule_expr

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Evaluate rule for batch of inputs"""
        batch_size = x.shape[0]
        
        # Convert SymPy expression to PyTorch operations
        # This is a simplified approach - we'll evaluate the SymPy expression
        # and convert common operations to PyTorch
        
        result = torch.zeros(batch_size, device=x.device)
        
        # For each sample in the batch
        for i in range(batch_size):
            # Create substitution dictionary
            subs_dict = {}
            
            # Substitute input variables (x1, x2, ..., xN)
            input_symbols = [sym for sym in self.sympy_expr.free_symbols 
                           if str(sym).startswith('x') and str(sym)[1:].isdigit()]
            input_symbols.sort(key=lambda s: int(str(s)[1:]))  # Sort by number
            
            for j, sym in enumerate(input_symbols):
                if j < len(x[i]):
                    subs_dict[sym] = float(x[i, j])
            
            # Substitute parameters
            for sym_str, param in self.param_dict.items():
                sym = sp.Symbol(sym_str)
                subs_dict[sym] = float(param)
            
            # Evaluate the expression
            try:
                result[i] = float(self.sympy_expr.subs(subs_dict))
            except Exception:
                # Fallback to 0 if evaluation fails
                result[i] = 0.0
        
        return result


class SigmoidConditionModule(nn.Module):
    """PyTorch module for sigmoid-based conditions"""
    
    def __init__(self, condition_expr: sp.Expr, sigma: float):
        super().__init__()
        self.condition_expr = condition_expr
        self.sigma = sigma
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Evaluate sigmoid condition for batch of inputs"""
        # This would contain the logic to convert sigmoid expressions
        # For now, we'll use a placeholder implementation
        return torch.sigmoid(self.sigma * x.sum(dim=1))


class Rules2ModelPyTorch(nn.Module):
    """Complete PyTorch model wrapping all rules and weight matrix"""

    def __init__(self, rules: List[Tuple], weight_matrix: sp.Matrix,
                 input_symbols: List[sp.Symbol], param_symbols: List[sp.Symbol],
                 initial_param_values: List[float], initial_weights: np.ndarray):
        super().__init__()
        
        self.num_rules = len(rules)
        self.num_classes = weight_matrix.shape[0]
        self.num_inputs = len(input_symbols)
        
        # Create compiler
        self.compiler = SymbolicToPyTorchCompiler()
        
        # Create parameter mapping
        self.param_mapping = self.compiler.create_parameter_mapping(
            param_symbols, initial_param_values
        )
        
        # Compile all rules
        self.rule_modules = nn.ModuleList()
        for rule_expr, affected_classes, description in rules:
            rule_module = self.compiler.compile_rule_expression(
                rule_expr, input_symbols, param_symbols
            )
            self.rule_modules.append(rule_module)
        
        # Create weight matrix parameters
        self.weight_matrix = nn.Parameter(torch.FloatTensor(initial_weights))
        
        # Store original symbolic information for inspection
        self.original_rules = rules
        self.original_weight_matrix = weight_matrix
        self.input_symbols = input_symbols
        self.param_symbols = param_symbols

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass: evaluate rules and apply weight matrix"""
        batch_size = x.shape[0]
        
        # Evaluate all rules
        rule_outputs = torch.zeros(batch_size, self.num_rules, device=x.device)
        
        for i, rule_module in enumerate(self.rule_modules):
            rule_outputs[:, i] = rule_module(x)
        
        # Apply weight matrix: W @ rule_vector for each sample
        # rule_outputs is (batch_size, num_rules)
        # weight_matrix is (num_classes, num_rules)
        # Result should be (batch_size, num_classes)
        output = torch.matmul(rule_outputs, self.weight_matrix.t())
        
        return output

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Get class probabilities using softmax"""
        logits = self.forward(x)
        return torch.softmax(logits, dim=1)

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """Get class predictions"""
        probabilities = self.predict_proba(x)
        return torch.argmax(probabilities, dim=1)

    def get_rule_activations(self, x: torch.Tensor) -> torch.Tensor:
        """Get activation values for all rules (useful for interpretability)"""
        batch_size = x.shape[0]
        rule_outputs = torch.zeros(batch_size, self.num_rules, device=x.device)
        
        for i, rule_module in enumerate(self.rule_modules):
            rule_outputs[:, i] = rule_module(x)
        
        return rule_outputs

    def get_parameter_values(self) -> Dict[str, float]:
        """Get current parameter values as dictionary"""
        param_values = {}
        for sym_str, param in self.compiler.symbol_to_param.items():
            param_values[sym_str] = float(param.data)
        return param_values

    def set_parameter_values(self, param_dict: Dict[str, float]):
        """Set parameter values from dictionary"""
        for sym_str, value in param_dict.items():
            if sym_str in [str(s) for s in self.compiler.symbol_to_param.keys()]:
                param = self.compiler.symbol_to_param[sp.Symbol(sym_str)]
                param.data = torch.tensor(float(value))
