from pathlib import Path
import csv
import numpy as np
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split, cross_val_score, KFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.dummy import DummyRegressor
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, mean_absolute_error

ROOT = Path(__file__).resolve().parent

def run():
    tests = []
    def check(case, inputs, expected, actual, passed):
        tests.append([case, inputs, expected, str(actual), 'PASS' if passed else 'FAIL'])
    wine = load_wine()
    data = np.loadtxt(ROOT / 'data/delivery_times.csv', delimiter=',', skiprows=1)
    for task, X, y, models, scoring, cv in [
        ('Classification', wine.data, wine.target, {
            'Logistic regression': make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
            'KNN k=5': make_pipeline(StandardScaler(), KNeighborsClassifier(5)),
            'SVM': make_pipeline(StandardScaler(), SVC()),
            'KNN k=3': make_pipeline(StandardScaler(), KNeighborsClassifier(3))},
            'accuracy', StratifiedKFold(4, shuffle=True, random_state=42)),
        ('Regression', data[:, :1], data[:, 1], {
            'Dummy': DummyRegressor(), 'Linear': LinearRegression(),
            'Polynomial degree=2': make_pipeline(PolynomialFeatures(2, include_bias=False), LinearRegression()),
            'Polynomial degree=3': make_pipeline(PolynomialFeatures(3, include_bias=False), LinearRegression())},
            'neg_mean_absolute_error', KFold(4, shuffle=True, random_state=42))]:
        classification = task == 'Classification'
        dev, hold = train_test_split(np.arange(len(y)), test_size=0.25, random_state=42, stratify=y if classification else None)
        folds = list(cv.split(X[dev], y[dev]))
        print(f'\n{task}: development={len(dev)}, held-out={len(hold)}')
        print('Held-out row indices:', hold.tolist())
        scores = {}
        for name, model in models.items():
            scores[name] = cross_val_score(model, X[dev], y[dev], cv=folds, scoring=scoring).mean()
            print(f'{name}: validation {"accuracy" if classification else "MAE"} = {scores[name] if classification else -scores[name]:.4f}')
        selected = max(scores, key=scores.get)
        model = models[selected].fit(X[dev], y[dev])
        pred = model.predict(X[hold])
        metric = accuracy_score(y[hold], pred) if classification else mean_absolute_error(y[hold], pred)
        print(f'Selected: {selected}; held-out metric={metric:.4f}')
        print('Actual:', y[hold].tolist()); print('Predicted:', np.round(pred, 3).tolist())
        errors = np.abs(y[hold]-pred) if not classification else (y[hold]!=pred).astype(int)
        i = int(np.argmax(errors))
        print(f'Largest observed error: row={hold[i]}, actual={y[hold[i]]}, predicted={pred[i]:.4f}')
        check(task+'-01', 'Held-out rows', 'One prediction per row', pred.shape, pred.shape == y[hold].shape)
        check(task+'-02', 'Development and held-out indices', 'No overlap', len(set(dev)&set(hold)), not set(dev)&set(hold))
        check(task+'-03', 'Single row', 'Shape (1,)', model.predict(X[hold[:1]]).shape, model.predict(X[hold[:1]]).shape == (1,))
        try:
            model.predict(np.empty((0,X.shape[1])))
            check(task+'-04','Empty input','ValueError','Accepted',False)
        except ValueError:
            check(task+'-04','Empty input','ValueError','ValueError',True)
        again = model.predict(X[hold])
        check(task+'-05','Repeat normal case','Same predictions',np.allclose(pred,again),np.allclose(pred,again))
        valid = np.isin(pred,wine.target).all() if classification else np.isfinite(pred).all()
        check(task+'-06','Prediction values','Allowed classes or finite numbers',valid,valid)
        check(task+'-07','Shared validation folds','All candidates use identical folds',len(folds),len(folds)==4)
    with (ROOT/'outputs/test_report.csv').open('w',newline='') as f:
        writer=csv.writer(f); writer.writerow(['Case ID','Input','Expected behavior','Actual behavior','Result']); writer.writerows(tests)
    print('\nTests:',sum(t[-1]=='PASS' for t in tests),'/',len(tests),'passed')

if __name__ == '__main__':
    run()
