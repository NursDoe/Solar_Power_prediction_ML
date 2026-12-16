"""Random forest: optimize tree complexity, sample fractions and integer feature counts."""
from sklearn.ensemble import RandomForestRegressor
from tuning_utils import optimize


def train_model(X_train, y_train):
    return RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1).fit(X_train, y_train)


def predict(model, X):
    return model.predict(X)


def tune_model(X_train, y_train, n_trials=30):
    p = X_train.shape[1]
    # The same builder is used for CV trials and the final refit.
    def build(trial):
        unlimited = trial.suggest_categorical('unlimited_depth', [False, True])
        return RandomForestRegressor(
            n_estimators=trial.suggest_int('n_estimators', 100, 600, step=50),
            max_depth=None if unlimited else trial.suggest_int('max_depth', 4, 50),
            min_samples_split=trial.suggest_int('min_samples_split', 2, 50),
            min_samples_leaf=trial.suggest_int('min_samples_leaf', 1, 30),
            max_features=trial.suggest_int('max_features', 1, p),
            max_samples=trial.suggest_float('max_samples', 0.5, 1.0),
            bootstrap=True, random_state=42, n_jobs=-1)
    initial = [dict(unlimited_depth=False, max_depth=10, n_estimators=300, min_samples_split=5,
                    min_samples_leaf=4, max_features=k, max_samples=1.0) for k in [p, max(1, int(.7*p))]]
    return optimize(X_train, y_train, build, n_trials, initial_params=initial)
