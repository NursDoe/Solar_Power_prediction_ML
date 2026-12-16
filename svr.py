"""RBF support vector regression: tune C, epsilon and gamma across orders of magnitude."""
from sklearn.svm import SVR
from tuning_utils import optimize, scaled


def train_model(X_train, y_train):
    return scaled(SVR(kernel='rbf', C=100, epsilon=0.1, gamma='scale')).fit(X_train, y_train)


def predict(model, X):
    return model.predict(X)


def tune_model(X_train, y_train, n_trials=30, sample_limit=10000):
    # The same builder is used for CV trials and the final refit.
    def build(trial):
        return scaled(SVR(kernel='rbf', C=trial.suggest_float('C', 10, 3000, log=True),
                          epsilon=trial.suggest_float('epsilon', 0.1, 10, log=True),
                          gamma=trial.suggest_float('gamma', 1e-4, 1, log=True), cache_size=1024))
    return optimize(X_train, y_train, build, n_trials, sample_limit=sample_limit,
                    initial_params=[{'C':500., 'epsilon':0.1, 'gamma':1/X_train.shape[1]}])
