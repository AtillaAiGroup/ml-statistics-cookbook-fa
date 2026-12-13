"""One (or more) meaningful tests per recipe, with known-value anchors.

FA: برای هر دستور دست‌کم یک آزمون با مقدار مرجع معلوم.
EN: Hand-computed anchors where possible (PAVA, Holm/BH, McNemar,
Wilson, Kaplan-Meier, AUC ties...), seeded behaviour elsewhere.
"""

def test_bootstrap_constant_and_reproducible():
    from ml_statistics_cookbook_fa.recipes.bootstrap_ci import bootstrap_ci
    const = bootstrap_ci([5.0] * 20, n_bootstrap=200, seed=1)
    assert const["percentile_ci"] == (5.0, 5.0) and const["bca_ci"] == (5.0, 5.0)
    a = bootstrap_ci(list(range(1, 41)), n_bootstrap=500, seed=7)
    b = bootstrap_ci(list(range(1, 41)), n_bootstrap=500, seed=7)
    assert a == b  # seeded reproducibility
    assert a["percentile_ci"][0] < 20.5 < a["percentile_ci"][1]

def test_permutation_identical_groups_p_one():
    from ml_statistics_cookbook_fa.recipes.permutation_test import permutation_test
    res = permutation_test([1.0, 2.0, 3.0], [1.0, 2.0, 3.0], n_permutations=500, seed=3)
    assert res["observed"] == 0.0 and res["p_value"] == 1.0
    strong = permutation_test([10.0] * 8, [0.0] * 8, n_permutations=2000, seed=3)
    assert strong["p_value"] < 0.01

def test_ab_power_known_anchor_and_inverse():
    from ml_statistics_cookbook_fa.recipes.ab_power import (
        mde_two_proportions, power_two_proportions, sample_size_two_proportions)
    n = sample_size_two_proportions(0.10, 0.12)  # standard tables: ~3.8k/arm
    assert 3700 < n < 4000
    assert abs(power_two_proportions(0.10, 0.12, n) - 0.80) < 0.01
    assert sample_size_two_proportions(0.10, 0.11) > n  # smaller effect, more n
    assert abs(mde_two_proportions(0.10, n) - 0.02) < 0.001

def test_ece_perfect_and_worst():
    from ml_statistics_cookbook_fa.recipes.calibration_ece import (
        brier_score, expected_calibration_error)
    assert expected_calibration_error([0, 0, 1, 1], [0.0, 0.0, 1.0, 1.0]) == 0.0
    assert brier_score([0, 1], [0.0, 1.0]) == 0.0
    # Always says 0.9, half are positive -> gap 0.4 in its single bin.
    assert abs(expected_calibration_error([0, 1] * 50, [0.9] * 100) - 0.4) < 1e-9

def test_platt_improves_ece_and_is_monotone():
    import random
    from ml_statistics_cookbook_fa.recipes.calibration_ece import expected_calibration_error
    from ml_statistics_cookbook_fa.recipes.platt_scaling import fit_platt, platt_predict
    rng = random.Random(0)
    def gen(n):
        y, s = [], []
        for _ in range(n):
            tp = rng.betavariate(2, 2)
            y.append(1 if rng.random() < tp else 0)
            s.append(min(0.99, max(0.01, tp ** 0.5)))
        return y, s
    y_cal, s_cal = gen(600); y_te, s_te = gen(1500)
    probs = platt_predict(fit_platt(s_cal, y_cal), s_te)
    assert expected_calibration_error(y_te, probs) < expected_calibration_error(y_te, s_te)
    grid = platt_predict(fit_platt(s_cal, y_cal), [0.1, 0.5, 0.9])
    assert grid[0] < grid[1] < grid[2]

def test_pava_known_values():
    from ml_statistics_cookbook_fa.recipes.isotonic_regression import (
        fit_isotonic, isotonic_predict, pava)
    assert pava([3, 1, 2]) == [2.0, 2.0, 2.0]
    assert pava([1, 2, 3]) == [1.0, 2.0, 3.0]
    assert pava([5, 4, 3, 2, 1]) == [3.0] * 5
    model = fit_isotonic([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1])
    assert isotonic_predict(model, [0.15, 0.85]) == [0.0, 1.0]

def test_conformal_quantile_rank():
    import math
    from ml_statistics_cookbook_fa.recipes.split_conformal import (
        conformal_interval, conformal_quantile, empirical_coverage)
    # n=9, alpha=0.1 -> rank=ceil(10*0.9)=9 -> max residual.
    assert conformal_quantile([1, 2, 3, 4, 5, 6, 7, 8, 9], alpha=0.1) == 9.0
    # n=99, alpha=0.1 -> rank=ceil(100*0.9)=90 -> 90th smallest.
    assert conformal_quantile(list(range(1, 100)), alpha=0.1) == 90.0
    assert conformal_interval(10.0, 2.5) == (7.5, 12.5)
    assert empirical_coverage([10, 20], [10, 10], 5.0) == 0.5
    assert conformal_quantile([1.0, 2.0], alpha=0.01) == math.inf

def test_kfold_partitions_and_leakage_inflates():
    from ml_statistics_cookbook_fa.recipes.cv_leakage import demo, kfold_indices
    folds = kfold_indices(23, 5, seed=1)
    seen = sorted(i for _, test in folds for i in test)
    assert seen == list(range(23))  # test folds partition the data
    assert all(not set(tr) & set(te) for tr, te in folds)
    res = demo()
    assert res["leaky_cv_accuracy"] > res["honest_cv_accuracy"]

def test_imbalance_metrics_anchors():
    from ml_statistics_cookbook_fa.recipes.class_imbalance import (
        average_precision, balanced_accuracy, matthews_corrcoef)
    assert average_precision([1, 1, 0, 0], [0.9, 0.8, 0.2, 0.1]) == 1.0
    assert balanced_accuracy([1, 1, 0, 0], [0, 0, 0, 0]) == 0.5
    assert matthews_corrcoef([1, 1, 0, 0], [1, 1, 0, 0]) == 1.0
    assert matthews_corrcoef([1, 1, 0, 0], [0, 0, 1, 1]) == -1.0

def test_delong_identical_and_perfect_vs_reversed():
    from ml_statistics_cookbook_fa.recipes.delong_auc import delong_test
    y = [1, 1, 1, 0, 0, 0]
    same = delong_test(y, [0.9, 0.8, 0.7, 0.3, 0.2, 0.1], [0.9, 0.8, 0.7, 0.3, 0.2, 0.1])
    assert same["difference"] == 0.0 and same["p_value"] == 1.0
    res = delong_test(y, [0.9, 0.8, 0.7, 0.3, 0.2, 0.1], [0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
    assert res["auc_a"] == 1.0 and res["auc_b"] == 0.0 and res["difference"] == 1.0

def test_mcnemar_known_values():
    from ml_statistics_cookbook_fa.recipes.mcnemar_test import mcnemar_test
    # b=c=5 -> perfectly balanced discordance -> p=1.
    y = [1] * 10
    res = mcnemar_test(y, [1] * 5 + [0] * 5, [0] * 5 + [1] * 5)
    assert res["b"] == 5 and res["c"] == 5 and res["p_exact"] == 1.0
    # b=10, c=0 -> p = 2 * (1/2)^10.
    res2 = mcnemar_test([1] * 10, [1] * 10, [0] * 10)
    assert abs(res2["p_exact"] - 2 / 1024) < 1e-12

def test_permutation_importance_signal_beats_noise():
    from ml_statistics_cookbook_fa.recipes.permutation_importance import demo
    res = demo()
    assert res["ranking"][0] == "x0_signal"
    assert res["importance"]["x0_signal"] > 0.15
    assert abs(res["importance"]["x2_noise"]) < 0.03

def test_psi_identical_zero_shifted_large():
    import random
    from ml_statistics_cookbook_fa.recipes.drift_psi import population_stability_index
    rng = random.Random(0)
    ref = [rng.gauss(0, 1) for _ in range(2000)]
    assert population_stability_index(ref, ref) < 1e-9
    shifted = [v + 1.0 for v in ref]
    assert population_stability_index(ref, shifted) > 0.25

def test_ks_anchors():
    from ml_statistics_cookbook_fa.recipes.drift_ks import ks_2sample
    same = ks_2sample([1, 2, 3, 4], [1, 2, 3, 4])
    assert same["D"] == 0.0 and same["p_value"] == 1.0
    apart = ks_2sample([1, 2, 3], [10, 20, 30])
    assert apart["D"] == 1.0 and apart["p_value"] < 0.05

def test_bandits_beat_random_regret():
    from ml_statistics_cookbook_fa.recipes.bandits_regret import run_bandit
    probs = [0.10, 0.12, 0.08, 0.09]
    random_res = run_bandit(probs, policy="random", horizon=5000, seed=42)
    ucb = run_bandit(probs, policy="ucb1", horizon=5000, seed=42)
    eps = run_bandit(probs, policy="epsilon_greedy", horizon=5000, seed=42)
    assert ucb["cumulative_regret"] < random_res["cumulative_regret"]
    assert eps["cumulative_regret"] < random_res["cumulative_regret"]
    assert ucb["pulls"][1] == max(ucb["pulls"])  # finds the best arm

def test_roc_auc_anchors():
    from ml_statistics_cookbook_fa.recipes.roc_auc_scratch import roc_auc, roc_curve
    assert roc_auc([1, 1, 0, 0], [0.9, 0.8, 0.2, 0.1]) == 1.0
    assert roc_auc([1, 1, 0, 0], [0.1, 0.2, 0.8, 0.9]) == 0.0
    assert roc_auc([1, 1, 0, 0], [0.9, 0.4, 0.6, 0.1]) == 0.75
    assert roc_auc([1, 0], [0.5, 0.5]) == 0.5  # tie
    curve = roc_curve([1, 0], [0.9, 0.1])
    assert curve[0]["tpr"] == 0.0 and curve[-1]["tpr"] == 1.0

def test_confusion_and_wilson_anchors():
    from ml_statistics_cookbook_fa.recipes.confusion_wilson import (
        threshold_metrics, wilson_ci)
    res = threshold_metrics([1, 1, 0, 0], [0.9, 0.4, 0.6, 0.1], 0.5)
    assert (res["tp"], res["fp"], res["tn"], res["fn"]) == (1, 1, 1, 1)
    assert res["sensitivity"]["value"] == 0.5
    lo, hi = wilson_ci(0, 20)  # zero successes: upper bound still > 0
    assert lo == 0.0 and 0.1 < hi < 0.25
    lo, hi = wilson_ci(50, 100)
    assert lo < 0.5 < hi and abs((lo + hi) / 2 - 0.5) < 1e-9

def test_effect_size_anchors():
    from ml_statistics_cookbook_fa.recipes.effect_sizes import cliffs_delta, cohens_d
    # Means 2 vs 5, pooled SD 1 -> d = -3 exactly.
    assert abs(cohens_d([1, 2, 3], [4, 5, 6]) - (-3.0)) < 1e-12
    assert cliffs_delta([3, 4], [1, 2]) == 1.0
    assert cliffs_delta([1, 2], [1, 2]) == 0.0
    assert cliffs_delta([1], [2]) == -1.0

def test_multiple_testing_known_values():
    from ml_statistics_cookbook_fa.recipes.multiple_testing import (
        benjamini_hochberg, bonferroni, holm)
    ps = [0.01, 0.04, 0.03]
    assert bonferroni(ps) == [0.03, 0.12, 0.09]
    # Holm: sorted 0.01*3=0.03, 0.03*2=0.06, 0.04*1 -> max-so-far 0.06.
    assert holm(ps) == [0.03, 0.06, 0.06]
    # BH: q for 0.01 is 0.03, for 0.03/0.04 is 0.04.
    assert benjamini_hochberg(ps) == [0.03, 0.04, 0.04]

def test_bayesian_ab_anchors():
    from ml_statistics_cookbook_fa.recipes.bayesian_ab import bayesian_ab, beta_cdf
    assert abs(beta_cdf(0.5, 1, 1) - 0.5) < 1e-12  # uniform CDF
    identical = bayesian_ab(50, 500, 50, 500)
    assert abs(identical["prob_b_beats_a"] - 0.5) < 0.01
    strong = bayesian_ab(100, 1000, 200, 1000)
    assert strong["prob_b_beats_a"] > 0.999

def test_peeking_inflates_alpha():
    from ml_statistics_cookbook_fa.recipes.sequential_peeking import simulate_peeking
    res = simulate_peeking(n_looks=10, n_sims=1000, seed=42)
    assert res["false_positive_naive_peeking"] > 0.10  # >> nominal 0.05
    assert res["false_positive_final_look_only"] < 0.09
    assert res["false_positive_pocock_boundary"] < res["false_positive_naive_peeking"]

def test_stratified_split_preserves_ratios():
    from ml_statistics_cookbook_fa.recipes.stratified_split import (
        stratified_train_test_split)
    y = [0] * 900 + [1] * 100
    train, test = stratified_train_test_split(y, test_size=0.2, seed=1)
    assert sorted(train + test) == list(range(1000))
    assert sum(y[i] for i in test) == 20  # exactly 10% of 200
    assert len(test) == 200 and len(train) == 800

def test_scalers_known_values():
    import statistics
    from ml_statistics_cookbook_fa.recipes.feature_scaling import (
        MinMaxScaler, RobustScaler, StandardScaler)
    X = [[1.0], [2.0], [3.0], [4.0]]
    scaled = StandardScaler().fit_transform(X)
    col = [r[0] for r in scaled]
    assert abs(statistics.fmean(col)) < 1e-12
    assert abs(statistics.pstdev(col) - 1.0) < 1e-12
    mm = MinMaxScaler().fit_transform(X)
    assert [r[0] for r in mm] == [0.0, 1 / 3, 2 / 3, 1.0]
    rb = RobustScaler().fit([[1.0], [2.0], [3.0], [1000.0]])
    assert abs(rb.transform([[2.5]])[0][0]) < 0.5  # median-centred, outlier-proof

def test_simpson_paradox_classic_table():
    from ml_statistics_cookbook_fa.recipes.simpson_paradox import (
        pooled_vs_within, simpson_table)
    res = pooled_vs_within(simpson_table())
    assert res["paradox"] is True
    assert res["within_subgroups"]["small_stones"]["A"] > res["within_subgroups"]["small_stones"]["B"]
    assert res["within_subgroups"]["large_stones"]["A"] > res["within_subgroups"]["large_stones"]["B"]
    assert res["pooled"]["A"] < res["pooled"]["B"]

def test_kaplan_meier_hand_computed():
    from ml_statistics_cookbook_fa.recipes.kaplan_meier import (
        kaplan_meier, median_survival, survival_at)
    # t=1: 4 at risk, 1 event -> S=0.75; t=2: 3 at risk (1 censored at 2
    # counted at risk), 1 event -> S=0.75*2/3=0.5; t=3: 1 at risk, event -> 0.
    curve = kaplan_meier([1, 2, 2, 3], [1, 1, 0, 1])
    assert [round(p["survival"], 6) for p in curve] == [0.75, 0.5, 0.0]
    assert median_survival(curve) == 2
    assert survival_at(curve, 1.5) == 0.75
    assert survival_at(curve, 0.5) == 1.0

def test_logistic_regression_learns_separable():
    from ml_statistics_cookbook_fa.recipes.logistic_regression import (
        LogisticRegressionScratch, log_loss)
    X = [[-2.0], [-1.0], [1.0], [2.0]] * 10
    y = [0, 0, 1, 1] * 10
    model = LogisticRegressionScratch(epochs=300).fit(X, y)
    assert model.predict(X) == y
    assert model.loss_history_[-1] < model.loss_history_[0]
    probs = model.predict_proba([[-3.0], [3.0]])
    assert probs[0] < 0.5 < probs[1]
    assert abs(log_loss([1], [0.5]) - 0.693147) < 1e-6

def test_kmeans_recovers_blobs_inertia_decreases():
    from ml_statistics_cookbook_fa.recipes.kmeans_scratch import demo, kmeans
    res = demo()
    assert res["purity_vs_truth"] > 0.95
    assert res["inertia_final"] < res["inertia_first_iter"]
    small = kmeans([[0.0], [0.1], [10.0], [10.1]], k=2, seed=1)
    assert sorted(small["cluster_sizes"]) == [2, 2]
    hist = small["inertia_history"]
    assert all(b <= a + 1e-9 for a, b in zip(hist, hist[1:]))

def test_threshold_cost_known_optimum():
    from ml_statistics_cookbook_fa.recipes.threshold_cost import (
        cost_at_threshold, optimal_threshold)
    y, s = [1, 1, 0, 0], [0.9, 0.4, 0.6, 0.1]
    # Equal costs: t=0.4 gives FP=1,FN=0 cost1; t=0.6 gives FP=1,FN=1 cost2;
    # t=0.9 gives FN=1 cost1 but more FP tie-break prefers fewer FP? t=0.9 FP=0.
    res = optimal_threshold(y, s, cost_fp=1, cost_fn=1)
    assert res["total_cost"] == 1.0
    # FN 10x: must catch the 0.4 positive -> threshold <= 0.4.
    res2 = optimal_threshold(y, s, cost_fp=1, cost_fn=10)
    assert res2["threshold"] <= 0.4 and res2["fn"] == 0
    assert cost_at_threshold(y, s, 0.5, cost_fp=1, cost_fn=10)["total_cost"] == 11.0
