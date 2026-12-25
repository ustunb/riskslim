"""RiskSLIMClassifier API behavior: what a user sees when building, printing, and saving it."""

import pickle

import numpy as np
import pytest
from sklearn import clone

from riskslim import CoefficientSet, RiskSLIMClassifier


def make_binary_data():
    rng = np.random.default_rng(0)
    X = rng.integers(0, 2, size=(80, 3)).astype(float)
    y = (X[:, 0] + X[:, 1] + rng.random(80) > 1.2).astype(int)
    return X, y


def fit_classifier(max_size=2):
    clf = RiskSLIMClassifier(max_size=max_size, verbose=False, max_runtime=10, cplex_randomseed=0)
    return clf.fit(*make_binary_data())


@pytest.mark.parametrize('init_coef', [True, False])
def test_init_stores_parameters(init_coef):
    coef_set = CoefficientSet([f'variable_{i}' for i in range(10)]) if init_coef else None

    rs = RiskSLIMClassifier(coef_set=coef_set, max_size=10)

    assert rs.max_size == 10
    assert rs.optimizer is None
    assert rs.coef_set is coef_set
    assert rs.variable_names is None
    assert rs.c0_value == 1e-6
    assert not rs.fitted


@pytest.mark.parametrize('max_size, expected_row', [
    (0, 'NO VARIABLES: SCORE IS 0'),
    (2, 'ADD POINTS FROM ROWS 1 to'),
])
def test_print_shows_score_table(max_size, expected_row):
    clf = fit_classifier(max_size)

    table = str(clf)

    assert table.startswith('+')
    assert expected_row in table
    assert repr(clf) == table


def test_saved_classifier_loads_prints_and_predicts_the_same(tmp_path):
    clf = fit_classifier()
    X, _ = make_binary_data()
    model_file = tmp_path / 'model.pkl'

    model_file.write_bytes(pickle.dumps(clf))
    loaded = pickle.loads(model_file.read_bytes())

    assert str(loaded) == str(clf)
    np.testing.assert_array_equal(loaded.predict(X), clf.predict(X))


def test_report_shows_training_data_and_labelled_test_sample():
    X, y = make_binary_data()
    labels = np.where(y == 1, 'yes', 'no')
    clf = RiskSLIMClassifier(max_size=2, verbose=False, max_runtime=10, cplex_randomseed=0)
    clf.fit(X, labels)

    data = clf.report(X[:40], labels[:40]).data

    assert data['samples'] == ['Training', 'Test']
    rows = {row['key']: row.get('values') for row in data['dataset']['rows']}
    assert rows['n'] == ['80', '40']
    assert rows['outcome_rate'] == ['62.5%', '62.5%']
    assert 'run_time' in {row['key'] for row in data['training']['rows']}


def test_solution_info_reports_positive_run_time():
    info = fit_classifier().solution_info_

    assert info['run_time'] > 0
    assert info['solver_time'] >= 0


def test_intercept_bound_counts_only_max_size_items():
    # 3 binary items with |coef| <= 5: one nonzero item scores at most 5, so the intercept needs at most
    # 5 + 1, plus the log-odds of the majority class (50 of 80 positive) on its side
    clf = fit_classifier(max_size=1)

    assert clf.coef_set_.ub[0] == pytest.approx(6 + np.log(50 / 30))
    assert clf.coef_set_.lb[0] == -6


def test_coef_set_constraints_follow_names_not_positions():
    X, y = make_binary_data()
    names = [f'x{i}' for i in range(X.shape[1])]
    coef_set = CoefficientSet(['(Intercept)'] + names[::-1], print_flag=False)
    coef_set[names[0]].ub = 0.0  # x0 raises the outcome, so an unbounded fit gives it points

    clf = RiskSLIMClassifier(coef_set=coef_set, variable_names=names, verbose=False,
                             max_runtime=10, cplex_randomseed=0).fit(X, y)

    assert clf.coef_[0] <= 0.0
    assert clf.coef_set_.variable_names == ['(Intercept)'] + names


def test_fit_raises_when_the_solver_finds_no_solution():
    X, y = make_binary_data()
    names = [f'x{i}' for i in range(X.shape[1])]
    coef_set = CoefficientSet(['(Intercept)'] + names, print_flag=False)
    coef_set[names[0]].lb = 1.0  # at least one nonzero coefficient, but max_size allows none

    clf = RiskSLIMClassifier(coef_set=coef_set, max_size=0, variable_names=names, verbose=False,
                             max_runtime=10, cplex_randomseed=0)

    with pytest.raises(RuntimeError, match='found no solution'):
        clf.fit(X, y)
    assert not clf.fitted


def test_added_constraints_hold_in_the_fitted_model_and_survive_clone():
    X, y = make_binary_data()
    names = [f'x{i}' for i in range(X.shape[1])]
    clf = RiskSLIMClassifier(variable_names=names, verbose=False, max_runtime=10, cplex_randomseed=0)
    assert np.count_nonzero(clf.fit(X, y).coef_[:2]) == 2  # unconstrained, both features are used

    clf.add_constraint(['x0', 'x1'], 'alpha', [1.0, 1.0], 1.0, 'L')  # use at most one of the two
    clf.add_constraint(['x2'], 'rho', [1.0], 2.0, 'G')
    refit = clone(clf).fit(X, y)

    assert np.count_nonzero(refit.coef_[:2]) <= 1
    assert refit.coef_[2] >= 2


@pytest.mark.parametrize('lb, ub, c0', [
    (0.0, 0.0, None),  # fixed at zero
    (2.0, 2.0, None),  # fixed at a nonzero value
    (1.0, 5.0, None),  # bounds exclude zero
    (-5.0, 5.0, 0.0),  # unpenalized
])
def test_fit_handles_a_coefficient_that_is_fixed_nonzero_or_unpenalized(lb, ub, c0):
    X, y = make_binary_data()
    names = [f'x{i}' for i in range(X.shape[1])]
    coef_set = CoefficientSet(['(Intercept)'] + names, print_flag=False)
    coef_set['x2'].ub, coef_set['x2'].lb = max(ub, 5.0), lb
    coef_set['x2'].ub = ub
    if c0 is not None:
        coef_set['x2'].c0 = c0

    clf = RiskSLIMClassifier(coef_set=coef_set, variable_names=names, verbose=False,
                             max_runtime=10, cplex_randomseed=0).fit(X, y)

    assert lb <= clf.coef_[2] <= ub


def test_fit_accepts_numpy_and_per_feature_parameters():
    X, y = make_binary_data()
    settings = dict(verbose=False, max_runtime=10, cplex_randomseed=0)

    assert np.abs(RiskSLIMClassifier(max_coef=np.int64(2), **settings).fit(X, y).coef_).max() <= 2
    assert RiskSLIMClassifier(max_coef=np.array([5.0, 5.0, 0.0]), **settings).fit(X, y).coef_[2] == 0
    RiskSLIMClassifier(c0_value=np.full(3, 1e-3), **settings).fit(X, y)
