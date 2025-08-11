# Automated Rule Creation Design Guide

## Overview

This document outlines the design for automating the creation of rules in the Rules2ClassificationModel based on available training data. The goal is to replace manual rule creation (as seen in `test_020_bbox_classes`) with data-driven rule discovery.

## Current Manual Process Analysis

Looking at `test_020_bbox_classes`, the current manual process involves:

1. **Binary feature rules**: Direct mapping of binary features to classes
   ```python
   r.add_rule(prm.has_eqn_tag1 > p(0.5), (r.c["formula enumeration or tag"]), "eqn tag pattern1 matching")
   ```

2. **Threshold-based rules**: Using learned parameters for continuous features
   ```python
   r.add_rule(prm.no_chars_rel < p(0.3), c_formula, "only few chars")
   ```

3. **Range-based rules**: Combining conditions with AND logic
   ```python
   r1 = r.new_condition(prm.no_chars_rel > p(0.8))
   r2 = r.new_condition(prm.no_chars_rel < p(0.9))
   r.and_combine_conditions(r1, r2, affected_classes=r.c["complete ordinary text line"])
   ```

4. **Position-based rules**: OR combinations for spatial features
   ```python
   r1 = r.new_condition(prm.bb_center_x_rel < p(0.2), "bbox near left margin")
   r2 = r.new_condition(prm.bb_center_x_rel > p(0.8), "bbox near right margin")
   r.or_combine_conditions(r1, r2, affected_classes=r.c["formula enumeration or tag"])
   ```

## Proposed Automated Rule Creation System

### Phase 1: Data Analysis and Feature Discovery

#### 1.1 Statistical Analysis Module
- **Class distribution analysis**: Identify which classes are frequent enough for rule creation
- **Feature importance ranking**: Use methods like mutual information, chi-square tests
- **Correlation analysis**: Find features that strongly correlate with specific classes

#### 1.2 Feature Type Classification
Automatically classify features into types:
- **Binary features**: Values in {0, 1} or boolean-like
- **Continuous features**: Numeric with wide range
- **Categorical features**: Discrete values with limited range
- **Spatial features**: Position-related (x, y coordinates, relative positions)

### Phase 2: Rule Pattern Discovery

#### 2.1 Binary Feature Rules
For binary features with high class correlation:
```python
def create_binary_rules(feature_name, target_classes, threshold=0.5):
    return f"{feature_name} > p({threshold})"
```

#### 2.2 Threshold Discovery for Continuous Features
Use statistical methods to find optimal thresholds:
- **Percentile-based thresholds**: 25th, 50th, 75th percentiles per class
- **Decision tree splits**: Extract threshold values from trained decision trees
- **Information gain maximization**: Find thresholds that best separate classes

#### 2.3 Range-based Rule Discovery
For features where classes cluster in specific ranges:
- Identify "sweet spots" where class probability is high
- Create AND-combined conditions for range membership
- Use techniques like Gaussian Mixture Models to find natural ranges

#### 2.4 Spatial Pattern Recognition
For position-related features:
- **Margin detection**: Identify left/right/top/bottom margin preferences per class
- **Center vs. edge patterns**: Detect classes that prefer central vs. peripheral positions
- **Multi-modal distributions**: Use OR-combinations for classes appearing in multiple spatial regions

### Phase 3: Rule Generation Algorithm

#### 3.1 Rule Generation Pipeline
```python
class AutomatedRuleGenerator:
    def __init__(self, data, feature_names, class_labels):
        self.data = data
        self.feature_names = feature_names
        self.class_labels = class_labels
        
    def generate_rules(self):
        # 1. Analyze data and classify features
        # 2. For each feature-class combination with high correlation:
        #    - Generate appropriate rule type
        #    - Estimate initial parameter values
        # 3. Combine related rules using AND/OR logic
        # 4. Return list of rules ready for model.add_rule()
```

#### 3.2 Rule Quality Metrics
- **Coverage**: Percentage of class instances the rule applies to
- **Precision**: Accuracy when rule is triggered
- **Mutual information**: Information gain provided by the rule
- **Redundancy check**: Avoid creating overlapping rules

### Phase 4: Implementation Strategy

#### 4.1 Core Components to Implement

1. **`FeatureAnalyzer`**: Analyzes dataset and classifies feature types
2. **`ThresholdOptimizer`**: Finds optimal threshold values for continuous features
3. **`RulePatternDetector`**: Identifies common patterns (ranges, spatial clusters)
4. **`RuleGenerator`**: Converts patterns into Rules2ClassificationModel rules
5. **`RuleValidator`**: Evaluates rule quality and removes redundant rules

#### 4.2 Integration Points

- **Data preprocessing**: Handle missing values, outliers, feature scaling
- **Feature engineering**: Create derived features (ratios, differences, combinations)
- **Rule optimization**: Use genetic algorithms or other optimization for rule parameters
- **Model validation**: Cross-validation to ensure generated rules generalize well

### Phase 5: Advanced Features

#### 5.1 Hierarchical Rule Creation
- Create rule hierarchies where complex rules build on simpler ones
- Use ensemble methods to combine multiple rule sets

#### 5.2 Interactive Rule Refinement
- Allow domain experts to review and modify generated rules
- Provide explanations for why each rule was created

#### 5.3 Incremental Learning
- Update rules as new data becomes available
- Detect concept drift and adapt rules accordingly

## Implementation Priority

1. **High Priority**: Basic threshold discovery for continuous features
2. **Medium Priority**: Binary feature rule generation, range-based rules
3. **Low Priority**: Spatial pattern recognition, hierarchical rules

## Expected Benefits

- **Reduced manual effort**: Eliminate need for hand-crafted rules
- **Data-driven insights**: Discover patterns humans might miss
- **Scalability**: Handle datasets with many features automatically
- **Consistency**: Systematic approach reduces human bias
- **Reproducibility**: Automated process can be repeated and refined

## Testing Strategy

- Compare automated rules against manually created rules on `bbox_classes` dataset
- Measure performance metrics: accuracy, interpretability, training time
- Validate on multiple datasets to ensure generalizability
