# Statistical & Machine Learning from Scratch

Implementations of core statistical learning methods built from the ground up: linear classifiers, regression analysis, PCA, and probability theory applications.

## Projects

### Linear Classifiers
- **Three-class classifier** using pairwise discriminants and centroid-based decision boundaries
- Per-class evaluation: TPR, FPR, error rate, accuracy, precision
- Built from scratch in NumPy — no sklearn

### Regression Analysis
- **OLS regression** with robust standard errors (HC1)
- Building energy efficiency prediction (768 samples, 10 features)
- Coefficient interpretation, confidence bands, and model diagnostics
- Advanced regression techniques and residual analysis

### Exploratory Data Analysis
- 2023 car dataset analysis with "Value for Money" scoring
- Numerical methods and matrix computations
- PCA and dimensionality reduction

### Probability & Statistics
- Probability distribution analysis
- Statistical hypothesis testing

## Tech Stack

- **ML**: NumPy (from-scratch implementations), scikit-learn
- **Statistics**: statsmodels (OLS, robust SE)
- **Data**: pandas
- **Visualization**: matplotlib, seaborn

## Project Structure

```
├── linear-classifiers/
│   ├── three_class_classifier/
│   │   ├── classifier.py            # Three-class linear classifier
│   │   ├── evaluate.py              # Evaluation metrics
│   │   └── data/                    # Training & test data
│   ├── python_numpy_fundamentals.ipynb
│   └── ml_basics_exploration.ipynb
├── regression-analysis/
│   ├── regression_fundamentals.ipynb
│   ├── regression_modeling.ipynb
│   ├── advanced_regression.ipynb
│   ├── energy_efficiency_prediction.ipynb
│   ├── ols_robust_estimation.ipynb
│   └── building_energy_analysis.ipynb
├── data-analysis/
│   ├── car_value_analysis.ipynb
│   ├── numerical_methods.ipynb
│   └── pca_exploration.ipynb
├── probability-stats/
│   └── probability_distributions.ipynb
└── README.md
```

## Getting Started

```bash
pip install numpy pandas scikit-learn statsmodels matplotlib seaborn
jupyter notebook linear-classifiers/three_class_classifier/classifier.py
```
