# Design Guide: PyTorch Backend Implementation for Rules2ClassificationModel

## Overview

This document outlines a step-by-step approach to add PyTorch backend support to the existing `Rules2ClassificationModel` while maintaining the current symbolic interface and interpretability features.

## Goals

1. **Preserve existing API**: Keep the intuitive rule creation interface (`r.x1 > p(0.15)`)
2. **Add PyTorch backend**: Enable GPU acceleration and batch processing
3. **Maintain interpretability**: Keep symbolic expressions for rule inspection
4. **Hybrid approach**: Allow users to choose between SymPy and PyTorch backends
5. **Backward compatibility**: Existing code should work without changes
6. **Follow existing design principles**: Simple approach, no edge cases initially

## Architecture Overview

```
Current Flow:
Rule Definition → create_symbolic_model() → SymPy Evaluation → fit_to_data()

New Flow:
Rule Definition → create_symbolic_model() → PyTorch Compilation → fit_to_data_pytorch()
                                        ↘ SymPy Evaluation (for inspection)
```

## Implementation Steps

### Step 1: Add PyTorch Dependency

**File**: `requirements.txt`

**Changes**:
```diff
ipydex
sympy
numpy
scipy
pytest
+ torch>=1.9.0
```

**Rationale**: Add PyTorch as an optional dependency. Version 1.9.0+ ensures modern PyTorch features.

### Step 2: Create PyTorch Rule Compiler

**File**: `src/rules2model/pytorch_backend.py`

**Purpose**: Convert symbolic expressions to PyTorch operations

**Key Classes**:
```python
import torch
import torch.nn as nn
import sympy as sp
from typing import Dict, List, Tuple

class SymbolicToPyTorchCompiler:
    """Converts SymPy expressions to PyTorch operations"""
    
    def __init__(self, sigma: float = 25):
        self.sigma = sigma
        self.symbol_to_param: Dict[sp.Symbol, nn.Parameter] = {}
    
    def compile_rule_expression(self, sympy_expr: sp.Expr, 
                               input_symbols: List[sp.Symbol],
                               param_symbols: List[sp.Symbol]) -> 'RuleModule':
        """Convert a single rule expression to PyTorch module"""
        
    def compile_sigmoid_condition(self, condition_expr: sp.Expr) -> 'SigmoidConditionModule':
        """Convert sigmoid-based condition to PyTorch"""
        
    def create_parameter_mapping(self, param_symbols: List[sp.Symbol], 
                                initial_values: List[float]) -> Dict[sp.Symbol, nn.Parameter]:
        """Create mapping from SymPy symbols to PyTorch parameters"""

class RuleModule(nn.Module):
    """PyTorch module for a single rule evaluation"""
    
    def __init__(self, rule_expr, input_dim: int, param_mapping: Dict):
        super().__init__()
        # Store compiled rule logic
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Evaluate rule for batch of inputs"""

class Rules2ModelPyTorch(nn.Module):
    """Complete PyTorch model wrapping all rules and weight matrix"""
    
    def __init__(self, rules: List, weight_matrix: sp.Matrix, 
                 input_symbols: List[sp.Symbol], param_symbols: List[sp.Symbol],
                 initial_param_values: List[float], initial_weights: np.ndarray):
        super().__init__()
        # Compile all rules
        # Create weight matrix parameters
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass: evaluate rules and apply weight matrix"""
        
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Get class probabilities using softmax"""
        
    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """Get class predictions"""
```

**Implementation Details**:
- Convert `1/(1 + sp.exp(-self.sigma * expr))` to `torch.sigmoid(self.sigma * expr)`
- Handle OR combinations: `1 - (1-r1) * (1-r2)` → `1 - (1-r1) * (1-r2)`
- Handle AND combinations: `r1 * r2` → `r1 * r2`
- Map SymPy parameter symbols to `nn.Parameter` objects

### Step 3: Extend Core Model Class

**File**: `src/rules2model/core.py`

**Modifications**:

#### 3.1 Add Backend Selection to Constructor
```python
def __init__(self, num_x, num_c, sigma=25, class_labels: dict|None = None, 
             backend='sympy', device='cpu'):
    # ... existing initialization ...
    self.backend = backend  # 'sympy' or 'pytorch'
    self.device = device
    self.pytorch_model = None
    self._pytorch_backend_available = self._check_pytorch_availability()
```

#### 3.2 Add PyTorch Availability Check
```python
def _check_pytorch_availability(self) -> bool:
    """Check if PyTorch is available"""
    try:
        import torch
        return True
    except ImportError:
        return False

def _ensure_pytorch_available(self):
    """Raise error if PyTorch not available but requested"""
    if not self._pytorch_backend_available:
        raise ImportError("PyTorch backend requested but torch not installed. "
                         "Install with: pip install torch")
```

#### 3.3 Add PyTorch Model Creation
```python
def create_pytorch_model(self, device=None):
    """Compile symbolic model to PyTorch"""
    self._ensure_pytorch_available()
    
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
        initial_weights=self.W
    ).to(device)
    
    return self.pytorch_model
```

#### 3.4 Add Parameter Synchronization
```python
def _sync_parameters_to_pytorch(self):
    """Sync parameters from SymPy model to PyTorch model"""
    if self.pytorch_model is None:
        return
    
    # Sync rule parameters (self.P → pytorch_model parameters)
    # Sync weight matrix (self.W → pytorch_model weight parameters)

def _sync_parameters_from_pytorch(self):
    """Sync parameters from PyTorch model back to SymPy model"""
    if self.pytorch_model is None:
        return
    
    # Extract parameters from PyTorch model
    # Update self.P and self.W
```

#### 3.5 Add PyTorch Training Method
```python
def fit_to_data_pytorch(self, training_data, epochs=100, batch_size=32, 
                       learning_rate=0.01, print_info=True):
    """Train using PyTorch backend with batch processing"""
    self._ensure_pytorch_available()
    
    if self.pytorch_model is None:
        self.create_pytorch_model()
    
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset
    
    # Prepare data (similar to existing fit_to_data)
    X_data = training_data[:, :-1]
    y_data = training_data[:, -1]
    
    # Filter out unmentioned classes
    X_data = X_data[~np.isin(y_data, self.unmentioned_class_int_labels)]
    y_data = y_data[~np.isin(y_data, self.unmentioned_class_int_labels)]
    
    # Map class labels to new indices
    y_mapped = np.array([self.index_map_o2n[int(y) - 1] for y in y_data])
    
    # Convert to PyTorch tensors
    X_tensor = torch.FloatTensor(X_data).to(self.device)
    y_tensor = torch.LongTensor(y_mapped).to(self.device)
    
    # Create DataLoader
    dataset = TensorDataset(X_tensor, y_tensor)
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
        
        if print_info and (epoch + 1) % 10 == 0:
            avg_loss = total_loss / len(dataloader)
            print(f"Epoch [{epoch+1}/{epochs}], Loss: {avg_loss:.6f}")
    
    # Sync parameters back to SymPy model
    self._sync_parameters_from_pytorch()
    
    if print_info:
        # Calculate final accuracy
        self.pytorch_model.eval()
        with torch.no_grad():
            outputs = self.pytorch_model(X_tensor)
            _, predicted = torch.max(outputs, 1)
            accuracy = (predicted == y_tensor).float().mean().item() * 100
            print(f"Training accuracy: {accuracy:.2f}%")
```

#### 3.6 Modify Existing Methods for Backend Selection
```python
def fit_to_data(self, training_data, max_steps=10, print_info=True, 
               use_pytorch=None, **pytorch_kwargs):
    """Fit model - auto-select backend or use specified"""
    if use_pytorch is None:
        use_pytorch = (self.backend == 'pytorch' and self._pytorch_backend_available)
    
    if use_pytorch:
        # Default PyTorch parameters
        pytorch_params = {
            'epochs': max_steps * 10,  # Convert max_steps to epochs
            'batch_size': 32,
            'learning_rate': 0.01
        }
        pytorch_params.update(pytorch_kwargs)
        return self.fit_to_data_pytorch(training_data, print_info=print_info, 
                                       **pytorch_params)
    else:
        # Use existing SymPy implementation
        return self._fit_to_data_sympy(training_data, max_steps, print_info)

def _fit_to_data_sympy(self, training_data, max_steps=10, print_info=True):
    """Original SymPy-based training (rename existing method)"""
    # Move existing fit_to_data implementation here
```

### Step 4: Update Package Imports

**File**: `src/rules2model/__init__.py`

**Changes**:
```python
# Add after existing imports
try:
    from .pytorch_backend import Rules2ModelPyTorch
    _PYTORCH_AVAILABLE = True
except ImportError:
    _PYTORCH_AVAILABLE = False

# Update __all__
__all__ = ['Rules2ClassificationModel', 'NamedParameters']
if _PYTORCH_AVAILABLE:
    __all__.append('Rules2ModelPyTorch')
```

### Step 5: Create Tests

**File**: `tests/test_pytorch_backend.py`

**Test Cases**:
```python
import unittest
import numpy as np
import pytest
from rules2model import Rules2ClassificationModel

class TestPyTorchBackend(unittest.TestCase):
    
    def setUp(self):
        # Check if PyTorch is available
        try:
            import torch
            self.pytorch_available = True
        except ImportError:
            self.pytorch_available = False
    
    @pytest.mark.skipif(not pytorch_available, reason="PyTorch not available")
    def test_pytorch_model_creation(self):
        """Test that PyTorch model can be created"""
        r = Rules2ClassificationModel(num_x=3, num_c=2, backend='pytorch')
        r.add_rule(r.x1 > r.p(0.5), r.c1, "test rule")
        r.create_symbolic_model()
        pytorch_model = r.create_pytorch_model()
        self.assertIsNotNone(pytorch_model)
    
    @pytest.mark.skipif(not pytorch_available, reason="PyTorch not available")
    def test_parameter_sync(self):
        """Test parameter synchronization between backends"""
        # Test that parameters sync correctly
        
    @pytest.mark.skipif(not pytorch_available, reason="PyTorch not available")
    def test_pytorch_training(self):
        """Test PyTorch training produces reasonable results"""
        # Create simple dataset and verify training works
        
    def test_fallback_to_sympy(self):
        """Test graceful fallback when PyTorch not available"""
        # Test that specifying pytorch backend falls back gracefully
```

### Step 6: Update Documentation

**File**: `README.md`

**Add section**:
```markdown
## PyTorch Backend (Optional)

For improved performance and GPU acceleration, you can optionally use the PyTorch backend:

```bash
pip install torch
```

### Usage with PyTorch Backend

```python
from rules2model import Rules2ClassificationModel

# Use PyTorch backend
r = Rules2ClassificationModel(num_x=10, num_c=5, backend='pytorch')
r.add_rule(r.x1 > r.p(0.5), r.c1, "voltage rule")
r.create_symbolic_model()

# Train with batch processing and GPU acceleration
r.fit_to_data(training_data, epochs=100, batch_size=64, learning_rate=0.01)
```

### Backend Comparison

| Feature | SymPy Backend | PyTorch Backend |
|---------|---------------|-----------------|
| Dependencies | scipy, sympy | + torch |
| Batch Processing | No | Yes |
| GPU Support | No | Yes |
| Memory Usage | Lower | Higher |
| Training Speed | Slower | Faster |
| Interpretability | Full | Full (preserved) |
```

### Step 7: Create Example

**File**: `examples/pytorch_backend_demo.py`

```python
"""
Demonstration of PyTorch backend usage
"""
import numpy as np
from rules2model import Rules2ClassificationModel

# Generate sample data
np.random.seed(42)
X = np.random.rand(1000, 5)
y = (X[:, 0] > 0.5).astype(int) + 1  # Simple rule: x1 > 0.5

training_data = np.column_stack([X, y])

# Compare backends
print("=== SymPy Backend ===")
r_sympy = Rules2ClassificationModel(num_x=5, num_c=2, backend='sympy')
r_sympy.add_rule(r_sympy.x1 > r_sympy.p(0.3), r_sympy.c1, "x1 threshold")
r_sympy.create_symbolic_model()
r_sympy.fit_to_data(training_data, max_steps=5)

print("\n=== PyTorch Backend ===")
try:
    r_pytorch = Rules2ClassificationModel(num_x=5, num_c=2, backend='pytorch')
    r_pytorch.add_rule(r_pytorch.x1 > r_pytorch.p(0.3), r_pytorch.c1, "x1 threshold")
    r_pytorch.create_symbolic_model()
    r_pytorch.fit_to_data(training_data, epochs=50, batch_size=32)
    
    print("PyTorch backend completed successfully!")
except ImportError:
    print("PyTorch not available, install with: pip install torch")
```

## Implementation Priorities

### Phase 1 (Essential - Minimal Working Version)
1. **Step 1**: Add PyTorch dependency to requirements.txt
2. **Step 2**: Create basic `pytorch_backend.py` with simple rule compilation
3. **Step 3.1-3.3**: Add backend selection and basic PyTorch model creation
4. **Step 5**: Create basic tests to verify compilation works

### Phase 2 (Core Features)
5. **Step 3.4-3.5**: Add parameter synchronization and PyTorch training
6. **Step 3.6**: Update existing methods for backend selection
7. **Step 5**: Comprehensive testing including equivalence tests
8. **Step 6**: Update documentation

### Phase 3 (Polish and Examples)
9. **Step 4**: Update package imports
10. **Step 7**: Create examples and demos
11. Performance optimization and error handling improvements

## Technical Considerations

### Rule Expression Conversion Strategy
```python
# SymPy: sigmoid(sigma * (x - p))
# PyTorch: torch.sigmoid(sigma * (x - p))

# OR combination: 1 - (1-r1) * (1-r2)
def or_combine_torch(rule_outputs):
    result = torch.ones_like(rule_outputs[0])
    for r in rule_outputs:
        result = result * (1 - r)
    return 1 - result

# AND combination: r1 * r2
def and_combine_torch(rule_outputs):
    result = torch.ones_like(rule_outputs[0])
    for r in rule_outputs:
        result = result * r
    return result
```

### Parameter Mapping Strategy
- Create `Dict[sp.Symbol, nn.Parameter]` mapping
- Use symbol names as keys for reliable mapping
- Maintain parameter order consistency between backends

### Memory and Performance
- Use `torch.no_grad()` for inference
- Implement proper batch processing
- Handle GPU memory management
- Provide CPU fallback for large models

### Error Handling
- Graceful degradation when PyTorch unavailable
- Clear error messages for compilation failures
- Validation of parameter synchronization
- Device compatibility checks

## Backward Compatibility Guarantees

1. **Existing code unchanged**: All current examples continue to work
2. **Default behavior preserved**: Default backend remains 'sympy'
3. **API stability**: No changes to existing method signatures
4. **Optional dependency**: PyTorch is optional, not required

## Future Extensions (Not in Initial Implementation)

1. **Advanced optimizers**: Support for different PyTorch optimizers
2. **Learning rate scheduling**: Adaptive learning rates  
3. **Regularization**: L1/L2 regularization for parameters
4. **Model serialization**: Save/load PyTorch models
5. **Mixed precision training**: FP16 support
6. **Distributed training**: Multi-GPU support

This design maintains the core philosophy of interpretable rule-based modeling while adding the computational benefits of modern deep learning frameworks, following the existing project's principles of simplicity and gradual enhancement.
