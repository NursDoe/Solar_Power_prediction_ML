"""Ridge and Lasso: optimize the regularization strength on a logarithmic scale."""
from sklearn.linear_model import Ridge, Lasso, LinearRegression
from tuning_utils import optimize, scaled


def train_model(X_train, y_train):
    return scaled(LinearRegression()).fit(X_train, y_train)


def predict(model, X):
    return model.predict(X)


def tune_model(X_train, y_train, n_trials=30):
    results = {}
    for name, cls in [('Ridge', Ridge), ('Lasso', Lasso)]:
        # Reconstruct the selected estimator automatically using the same builder.
        def build(trial):
            alpha = trial.suggest_float('alpha', 1e-6, 1e4, log=True)
            return scaled(cls(alpha=alpha, **({'max_iter': 20000} if name == 'Lasso' else {})))
        results[name] = optimize(X_train, y_train, build, n_trials, initial_params=[{'alpha': 0.001}])
    return results
