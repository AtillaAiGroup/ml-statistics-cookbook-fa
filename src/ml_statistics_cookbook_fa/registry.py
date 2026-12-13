"""Recipe registry / فهرست دستورها.

FA: کاتالوگ هر ۲۸ دستور: نامک، عنوان فارسی/انگلیسی و دسته.
EN: The catalogue of all 28 recipes: slug, FA/EN titles, category,
and the implementing module under recipes/.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from types import ModuleType

__all__ = ["Recipe", "RECIPES", "get_recipe", "load_module", "run_demo"]


@dataclass(frozen=True)
class Recipe:
    """One cookbook entry."""

    slug: str
    title_fa: str
    title_en: str
    category: str
    module: str


RECIPES: tuple[Recipe, ...] = (
    Recipe(slug='bootstrap-ci', title_fa='فاصلهٔ اطمینان بوت\u200cاسترپ', title_en='Bootstrap confidence interval (percentile + BCa-lite)', category='عدم\u200cقطعیت / Uncertainty', module='bootstrap_ci'),
    Recipe(slug='permutation-test', title_fa='آزمون جایگشت', title_en='Permutation test', category='آزمون فرض / Hypothesis testing', module='permutation_test'),
    Recipe(slug='ab-power-sample-size', title_fa='توان و حجم نمونهٔ آزمون A/B', title_en='A/B test power & sample size', category='آزمایش / Experimentation', module='ab_power'),
    Recipe(slug='calibration-ece', title_fa='کالیبراسیون و ECE', title_en='Calibration & Expected Calibration Error', category='کالیبراسیون / Calibration', module='calibration_ece'),
    Recipe(slug='platt-scaling', title_fa='کالیبراسیون پلات', title_en='Platt scaling', category='کالیبراسیون / Calibration', module='platt_scaling'),
    Recipe(slug='isotonic-regression', title_fa='رگرسیون ایزوتونیک (PAVA)', title_en='Isotonic regression (PAVA)', category='کالیبراسیون / Calibration', module='isotonic_regression'),
    Recipe(slug='split-conformal', title_fa='پیش\u200cبینی همدیس جداشده', title_en='Split conformal prediction', category='عدم\u200cقطعیت / Uncertainty', module='split_conformal'),
    Recipe(slug='cv-leakage', title_fa='دام\u200cهای اعتبارسنجی متقاطع و نشت داده', title_en='Cross-validation pitfalls & leakage demo', category='اعتبارسنجی / Validation', module='cv_leakage'),
    Recipe(slug='class-imbalance-metrics', title_fa='شاخص\u200cهای عدم\u200cتوازن کلاس', title_en='Class-imbalance metrics (PR-AUC, balanced accuracy, MCC)', category='شاخص\u200cها / Metrics', module='class_imbalance'),
    Recipe(slug='delong-auc-test', title_fa='آزمون DeLong برای اختلاف AUC', title_en='DeLong test for paired AUC difference', category='آزمون فرض / Hypothesis testing', module='delong_auc'),
    Recipe(slug='mcnemar-test', title_fa='آزمون McNemar', title_en='McNemar test', category='آزمون فرض / Hypothesis testing', module='mcnemar_test'),
    Recipe(slug='permutation-importance', title_fa='اهمیت جایگشتی ویژگی', title_en='Permutation importance (SHAP-like, model-agnostic)', category='تفسیرپذیری / Interpretability', module='permutation_importance'),
    Recipe(slug='drift-psi', title_fa='تشخیص رانش با PSI', title_en='Drift detection with PSI', category='رانش / Drift & monitoring', module='drift_psi'),
    Recipe(slug='drift-ks-test', title_fa='تشخیص رانش با آزمون KS', title_en='Drift detection with the KS test', category='رانش / Drift & monitoring', module='drift_ks'),
    Recipe(slug='bandits-regret', title_fa='راهزنان چنددسته و پشیمانی', title_en='Multi-armed bandits & regret', category='یادگیری تقویتی / Bandits & RL', module='bandits_regret'),
    Recipe(slug='roc-auc-scratch', title_fa='ROC و AUC از صفر', title_en='ROC / AUC from scratch', category='شاخص\u200cها / Metrics', module='roc_auc_scratch'),
    Recipe(slug='confusion-wilson', title_fa='ماتریس درهم\u200cریختگی و فاصلهٔ ویلسون', title_en='Confusion-matrix metrics + Wilson CI', category='شاخص\u200cها / Metrics', module='confusion_wilson'),
    Recipe(slug='effect-sizes', title_fa='اندازهٔ اثر: کوهن d و دلتای کلیف', title_en='Effect sizes (Cohen d, Cliff delta)', category='آزمون فرض / Hypothesis testing', module='effect_sizes'),
    Recipe(slug='multiple-testing', title_fa='تصحیح آزمون\u200cهای چندگانه', title_en='Multiple-testing correction (Bonferroni/Holm/BH-FDR)', category='آزمون فرض / Hypothesis testing', module='multiple_testing'),
    Recipe(slug='bayesian-ab', title_fa='آزمون A/B بیزی', title_en='Bayesian A/B (Beta posterior)', category='آزمایش / Experimentation', module='bayesian_ab'),
    Recipe(slug='sequential-peeking', title_fa='آزمون ترتیبی و تورم آلفا با نگاه مکرر', title_en='Sequential testing / peeking alpha inflation', category='آزمایش / Experimentation', module='sequential_peeking'),
    Recipe(slug='stratified-split', title_fa='تقسیم طبقه\u200cای آموزش/آزمون', title_en='Stratified train-test split', category='اعتبارسنجی / Validation', module='stratified_split'),
    Recipe(slug='feature-scaling-pitfalls', title_fa='دام\u200cهای مقیاس\u200cبندی ویژگی', title_en='Feature scaling pitfalls', category='پیش\u200cپردازش / Preprocessing', module='feature_scaling'),
    Recipe(slug='simpson-paradox', title_fa='همبستگی، علیت و پارادوکس سیمپسون', title_en='Correlation vs causation (Simpson paradox)', category='علیت / Causality', module='simpson_paradox'),
    Recipe(slug='kaplan-meier', title_fa='بقای کاپلان–مایر', title_en='Survival analysis: Kaplan-Meier', category='بقا / Survival', module='kaplan_meier'),
    Recipe(slug='logistic-regression-scratch', title_fa='رگرسیون لجستیک از صفر', title_en='Logistic regression from scratch', category='مدل\u200cها / Models from scratch', module='logistic_regression'),
    Recipe(slug='kmeans-scratch', title_fa='k-means از صفر', title_en='k-means from scratch', category='مدل\u200cها / Models from scratch', module='kmeans_scratch'),
    Recipe(slug='threshold-cost-optimization', title_fa='بهینه\u200cسازی آستانه با هزینه', title_en='Decision threshold cost optimization', category='تصمیم / Decision-making', module='threshold_cost'),
)

_BY_SLUG = {r.slug: r for r in RECIPES}


def get_recipe(slug: str) -> Recipe:
    """Look up a recipe by slug; raise KeyError with the valid list."""
    try:
        return _BY_SLUG[slug]
    except KeyError:
        raise KeyError(
            f"unknown recipe {slug!r}; valid slugs: "
            + ", ".join(r.slug for r in RECIPES)
        ) from None


def load_module(recipe: Recipe) -> ModuleType:
    """Import the recipe's implementation module."""
    return importlib.import_module(f".recipes.{recipe.module}", __package__)


def run_demo(slug: str, seed: int = 42) -> dict:
    """Run one recipe's seeded demo and return its result dict."""
    return load_module(get_recipe(slug)).demo(seed=seed)
