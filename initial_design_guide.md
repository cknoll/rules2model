I want to develop a python package for knowledge-guided machine learning. It should create a classification model derived from interpretable rules.


guidelines:
- dependencies: numpy, scipy, sympy
- you can convert sympy expressions to callables by using sympy.lambdify().
- all sympy variables have the assumption `real=True`
- do not generate tests
- do not generate documentation
- all sequences are 0-indexed.
- if unsure how to implement something, use the simples approach
- implement all functionality in `core.py`
- do not worry about edge cases and extensibility right now. this will be handled later
- explain your code (including assumptions) with docstrings and comments like a diligent student would do


The package should provide the following functionality (explained by an representative example):


```python

import numpy as np
from rules2model import Rules2ClassificationModel  # import main class

r = Rules2ClassificationModel(num_x=10, num_c=5, sigma=25)  # model has 10 input variables (x0, ..., x9) and 5 classes (c0, ..., c4)
# Notes:
# - r.x0, r.C0 and similar variables are sympy symbols
# - every input can be assumed to be normalized to [0, 1]
# - sigma is used to parameterize the sigmoid function (see below)

p = r.new_param  # shortcut for method to create a new (trainable) parameter; requires initial guess
# each call to r.new_param creates a new sympy symbol like p0, p1, ...
# those symbols are stored in a list `r.pp`; numerical values of those parameters are described below


# meaning of arguments: condition, affected classes, description
r.add_rule(r.x1 > p(0.15), (r.c0, r.c1), "voltage should be high enough")
r.add_rule(r.x1 > p(0.5), (r.c2,), "voltage must be even higher for C2")
r.add_rule(r.x2 < p(200), (r.c3, r.c4), "temperature cannot be too high")

r.add_rule(r.x3 > p(1), (r.c3, r.c1), "dummy rule")


# Notes:
# - In the actual model implementation the inequality is realized as a sigmoid function:
#     - sigmoid(x) = 1/(1 + exp(-sigma*x)), where sigma is specified above.
#     - example: `x1 > z` results in sigmoid(x1 - z)
# - motivation: This makes the model differentiable
# - currently inequality constrains like those above are the only type of constraints, maybe this will change later
# - what does a rule mean mathematically:
#     - each rule results an expression, say re0, ..., re3.
#     - each of those expression in general contains all x-variables
#     - there is a weight matrix (generally called "W") mapping the values of the rule expressions to the outputs
#     - the weight matrix exists in different representations (symbolically, numerically)
#     - symbolic representation `r.ww`: A sympy.Matrix instance with shape: (num_classes, num_rules)
#     - its elements are either 0 or trainable parameters represented by sympy symbols w_i_j (where i, j are the row and column indices)
#     - if a rule does not affect a class (second argument to add_rule) the respective weight initialized with 0.
#     - if a rule does affect a class the respective weight is initialized with 1.
#     - actual formula for how evaluated rules give a classification result: see below.

# r.model() is a callable which takes two sequences: X, P. X are the values of the inputs, P are the values of the trainable parameters.
# result: 1d-array with length equal to number of classes (in example: 5)
# - calculation of the result:
#   - for a given input each rule expression, re0, ..., re3 is evaluated. this gives the array rv_vector
#   - regression_result = W@rv_vector
#

# important attributes:
# - r.P_original stores the values provided when creating a parameter with r.p(...)
# - r.P contains the current values of those parameters (initially the same as r.P_original) but modified during training
# - r.W_original stores the initial values of the weight matrix
# - r.W contains current numerical weight matrix (modified during training)
# - r.all_params contains the symbols of all trainable parameters (from r.pp and r.ww (flattened))


# contains 500 rows and 11 columns: 10 for x0, ..., x9 and the last one contains the classification result (integer in {0, ..., 4})
training_data = np.loadtxt("training_data.csv")
test_data = np.loadtxt("test_data.csv")


# the following step should adapt the parameters of the rules such that training_data is classified as good as possible
# this probably involves building the jacobian of the model (w.r.t. `r.all_params`; note: a sympy Matrix-instance which can be used to model a symbolic column-vector and thus a vector-valued function, has a .jacobian-method), specifying a loss function (suitable for classification problems like categorical Cross-entropy loss)
# and iteratively adapting the parameter vector (use suitable optimizer from scipy.optimize, note that you have the jacobian available, probably: BFGS is a good choice). Use complete training data, no mini-batching.
# after optimization the value of the loss function and the accuracy (i.e. percentage of correctly classified rows) should be printed
r.fit_to_data(training_data, max_steps=10, print_info=True)


# calculate the "probability"-values for all classes, i.e., apply r.model to calculate `regression_result` and then rescale the result array via scipy.special.softmax
res_num = r.model_softmax(test_data[0, :])

# res_num should be an numpy 1d-array of length 5

# apply r.model_softmax(), then return the class number (i.e. index)
res_class = r.predict(test_data[0, :])


# res_class should be an integer (in this example from {0, ..., 4})
```
