I want to develop a python package for knowledge-guided machine learning. It should create a classification model derived from interpretable rules.


guidelines:
- dependencies: numpy, scipy, sympy
- do not generate tests
- do not generate documentation
- if unsure how to implement something, use the simples approach
- implement all functionality in `core.py`
- do not worry about edge cases and extensibility right now. this will be handled later


The package should provide the following functionality (explained by an representative example):


```python

import numpy as np
from rules2model import Rules2ClassificationModel  # import main class

r = Rules2ClassificationModel(no_x=10, no_c=5, sigma=25)  # model has 10 input variables (x0, ..., x9) and 5 classes (c0, ..., c4)
# Notes:
# - r.x1, r.C1 and similar variables are sympy symbols
# - every input is normalized to [0, 1]
# - sigma is used to parameterize the sigmoid function (see below)

p = r.new_param  # shortcut for method to create a new (trainable) parameter; accepts initial guess


# meaning of arguments: condition, affected classes, description
r.add_rule(r.x1 > p(0.15), (r.C0, r.C1), "voltage should be high enough")
r.add_rule(r.x1 > p(0.5), (r.C2,), "voltage must be even higher for C2")
r.add_rule(r.x2 < p(200), (r.C3, r.C4), "temperature cannot be too high")

r.add_rule(r.x3 > p(1), (r.C3, r.C1), "dummy rule")


# Notes:
# - In the actual model implementation the inequality is realized as a sigmoid function:
#     - sigmoid(x) = exp(sigma*x)/(1 + exp(sigma*x)), where sigma is specified above.
#     - example: `x1 > z` results in sigmoid(x1 - z)
# - motivation: This makes the model differentiable
# - currently inequality constrains like those above are the only type of constraints, maybe this will change later
# - what does a rule mean mathematically:
#     - each rule results an expression, say re0, ..., re3.
#     - each of those expression in general contains all x-variables
#     - there is a weight matrix W, mapping the values of the rule expressions to the outputs
#     - all weights are considered trainable parameters (although many of the will be initialized with 0 and stay 0)
#     - if a rule does not affect a class (second argument to add_rule) the respective weight initialized with 0.
#     - if a rule does affect a class the respective weight is initialized with 1.
#     - actual formula: see below.

# r.model() is a callable which takes two sequences: X, P. X are the values of the inputs, P are the values of the trainable parameters.
# result: 1d-array with length equal to number of classes (in example: 5)
# - calculation of the result:
#   - for a given input each rule expression, re0, ..., re3 is evaluated. this gives the array rv_vector
#   - regression_result = W@rv_vector
#

# r.P_original stores the values provided when creating a parameter with r.p(...)
# r.P contains the current values of those parameters (initially the same as r.P_original) but modified during training


# contains 500 rows and 11 columns: 10 for x1, ..., x10 and the last one contains the classification result (integer in {0, ..., 4})
training_data = np.loadtxt("training_data.csv")
test_data = np.loadtxt("test_data.csv")


# the following step should adapt the parameters of the rules such that training_data is classified as good as possible
# this probably involves building the jacobian of the model, specifying a loss function (suitable for classification problems)
# and iteratively adapting the parameter vector (e.g. like Adam optimizer, but without heavy dependency like pytorch)
# in each step (epoch) the value of the loss function and the accuracy (i.e. percentage of correctly classified rows) should be printed
r.fit_to_data(training_data, max_steps=10, print_info=True)


# calculate the "probability"-values for all classes, i.e., apply r.model to calculate `regression_result` and then rescale the result array via scipy.special.softmax
res_num = r.model_softmax(test_data[0, :])

# res_num should be an numpy 1d-array of length 5

# apply r.model_softmax(), then return the class number (index + 1) of the
res_class = r.predict(test_data[0, :])


# res_class should be an integer (in this example from {0, ..., 4})
```
