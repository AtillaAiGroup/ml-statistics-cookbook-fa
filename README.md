# 📖 ML & Statistics Cookbook — کتاب آشپزی یادگیری ماشین و آمار

**۲۸ دستور آزموده‌شدهٔ آمار و یادگیری ماشین که هر دانشمند داده باید بلد باشد — فارسی‌محور، فقط با کتابخانهٔ استاندارد پایتون، بدون هیچ وابستگی خارجی.**

**28 tested statistics & machine-learning recipes every data scientist should know — Persian-first, pure Python standard library, zero dependencies** (no NumPy, no scikit-learn, no SciPy). Every formula is implemented from scratch and documented, every demo is seeded, and every number in the docs was produced by actually running the code.

> ⚠️ **Honest scope / دامنهٔ صادقانه:** This is an **educational cookbook** by [AtillAI](https://atillai.ir), not a production ML framework. Implementations favour clarity and auditability over speed (e.g. DeLong is O(n_pos·n_neg)); all demo data is **synthetic** and labelled `SYNTHETIC` in the output. For production modelling use your usual stack — and use this repo to understand, check, and teach what that stack is doing.
>
> این پروژه یک **کتاب آشپزی آموزشی** از آتیلاست، نه چارچوب تولیدی. پیاده‌سازی‌ها شفافیت و قابلیت ممیزی را به سرعت ترجیح می‌دهند و همهٔ داده‌های دمو **مصنوعی** و برچسب‌خورده‌اند.

![28 recipes by topic, with three measured demo traps](docs/assets/results.svg)

![Anatomy of one recipe: trap, formula, from-scratch code, seeded demo, known-value test, bilingual page](docs/assets/architecture.svg)

*Visuals are generated from the live registry and by running the seeded demos (synthetic data, seed 42): `PYTHONPATH=src python -m ml_statistics_cookbook_fa.plotting`.*

---

## چرا این کتاب آشپزی؟ / Why this cookbook?

- 🇮🇷 بیشتر خطاهای علم داده از مدل نیست؛ از ارزیابی، کالیبراسیون، نشت داده، نگاه مکرر به p و آستانهٔ اشتباه است. این ۲۸ دستور دقیقاً همان جاهایی را پوشش می‌دهد که پروژه‌های واقعی می‌شکنند — با کد کوتاه، آزمون با مقدار مرجع معلوم، و صفحهٔ دوزبانه برای هر دستور.
- 🇬🇧 Most data-science failures are not modelling failures; they are evaluation, calibration, leakage, peeking, and threshold failures. These 28 recipes cover exactly where real projects break — short code, known-value tests, and a bilingual page per recipe.

سه نمونه از درس‌هایی که با عدد واقعی می‌بینید / Three lessons you will see with real numbers:

| دام / Trap | عدد واقعی دمو (بذر ۴۲) / Real demo number (seed 42) |
|---|---|
| نگاه مکرر به p در A/B (۱۰ نگاه) / Peeking at p (10 looks) | خطای نوع اول 20.0% به‌جای ۵٪ اسمی — false positives 20.0% instead of nominal 5% |
| انتخاب ویژگی روی کل داده (نشت) / Feature selection on all data (leakage) | دقت CV کاذب 63.3% روی نویز خالص، در برابر 40.0% صادقانه — 63.3% fake CV accuracy on pure noise vs 40.0% honest |
| بازهٔ همدیس ۹۰٪ / 90% conformal interval | پوشش تجربی 91.2% روی ۲۰۰۰ نمونهٔ آزمون — empirical coverage 91.2% on 2,000 test points |

و البته پارادوکس سیمپسون: درمان A در هر دو زیرگروه بهتر است (93.1% و 73.0%) اما در مجموع بدتر دیده می‌شود (78.0% در برابر 82.6%).

## دستورها / Recipes

| # | دستور / Recipe (FA) | Recipe (EN) | دسته / Category | اجرا / Run |
|---|---|---|---|---|
| 1 | [فاصلهٔ اطمینان بوت‌استرپ](docs/recipes/bootstrap-ci.md) | Bootstrap confidence interval (percentile + BCa-lite) | عدم‌قطعیت / Uncertainty | `atillai-cookbook run bootstrap-ci` |
| 2 | [آزمون جایگشت](docs/recipes/permutation-test.md) | Permutation test | آزمون فرض / Hypothesis testing | `atillai-cookbook run permutation-test` |
| 3 | [توان و حجم نمونهٔ آزمون A/B](docs/recipes/ab-power-sample-size.md) | A/B test power & sample size | آزمایش / Experimentation | `atillai-cookbook run ab-power-sample-size` |
| 4 | [کالیبراسیون و ECE](docs/recipes/calibration-ece.md) | Calibration & Expected Calibration Error | کالیبراسیون / Calibration | `atillai-cookbook run calibration-ece` |
| 5 | [کالیبراسیون پلات](docs/recipes/platt-scaling.md) | Platt scaling | کالیبراسیون / Calibration | `atillai-cookbook run platt-scaling` |
| 6 | [رگرسیون ایزوتونیک (PAVA)](docs/recipes/isotonic-regression.md) | Isotonic regression (PAVA) | کالیبراسیون / Calibration | `atillai-cookbook run isotonic-regression` |
| 7 | [پیش‌بینی همدیس جداشده](docs/recipes/split-conformal.md) | Split conformal prediction | عدم‌قطعیت / Uncertainty | `atillai-cookbook run split-conformal` |
| 8 | [دام‌های اعتبارسنجی متقاطع و نشت داده](docs/recipes/cv-leakage.md) | Cross-validation pitfalls & leakage demo | اعتبارسنجی / Validation | `atillai-cookbook run cv-leakage` |
| 9 | [شاخص‌های عدم‌توازن کلاس](docs/recipes/class-imbalance-metrics.md) | Class-imbalance metrics (PR-AUC, balanced accuracy, MCC) | شاخص‌ها / Metrics | `atillai-cookbook run class-imbalance-metrics` |
| 10 | [آزمون DeLong برای اختلاف AUC](docs/recipes/delong-auc-test.md) | DeLong test for paired AUC difference | آزمون فرض / Hypothesis testing | `atillai-cookbook run delong-auc-test` |
| 11 | [آزمون McNemar](docs/recipes/mcnemar-test.md) | McNemar test | آزمون فرض / Hypothesis testing | `atillai-cookbook run mcnemar-test` |
| 12 | [اهمیت جایگشتی ویژگی](docs/recipes/permutation-importance.md) | Permutation importance (SHAP-like, model-agnostic) | تفسیرپذیری / Interpretability | `atillai-cookbook run permutation-importance` |
| 13 | [تشخیص رانش با PSI](docs/recipes/drift-psi.md) | Drift detection with PSI | رانش / Drift & monitoring | `atillai-cookbook run drift-psi` |
| 14 | [تشخیص رانش با آزمون KS](docs/recipes/drift-ks-test.md) | Drift detection with the KS test | رانش / Drift & monitoring | `atillai-cookbook run drift-ks-test` |
| 15 | [راهزنان چنددسته و پشیمانی](docs/recipes/bandits-regret.md) | Multi-armed bandits & regret | یادگیری تقویتی / Bandits & RL | `atillai-cookbook run bandits-regret` |
| 16 | [ROC و AUC از صفر](docs/recipes/roc-auc-scratch.md) | ROC / AUC from scratch | شاخص‌ها / Metrics | `atillai-cookbook run roc-auc-scratch` |
| 17 | [ماتریس درهم‌ریختگی و فاصلهٔ ویلسون](docs/recipes/confusion-wilson.md) | Confusion-matrix metrics + Wilson CI | شاخص‌ها / Metrics | `atillai-cookbook run confusion-wilson` |
| 18 | [اندازهٔ اثر: کوهن d و دلتای کلیف](docs/recipes/effect-sizes.md) | Effect sizes (Cohen d, Cliff delta) | آزمون فرض / Hypothesis testing | `atillai-cookbook run effect-sizes` |
| 19 | [تصحیح آزمون‌های چندگانه](docs/recipes/multiple-testing.md) | Multiple-testing correction (Bonferroni/Holm/BH-FDR) | آزمون فرض / Hypothesis testing | `atillai-cookbook run multiple-testing` |
| 20 | [آزمون A/B بیزی](docs/recipes/bayesian-ab.md) | Bayesian A/B (Beta posterior) | آزمایش / Experimentation | `atillai-cookbook run bayesian-ab` |
| 21 | [آزمون ترتیبی و تورم آلفا با نگاه مکرر](docs/recipes/sequential-peeking.md) | Sequential testing / peeking alpha inflation | آزمایش / Experimentation | `atillai-cookbook run sequential-peeking` |
| 22 | [تقسیم طبقه‌ای آموزش/آزمون](docs/recipes/stratified-split.md) | Stratified train-test split | اعتبارسنجی / Validation | `atillai-cookbook run stratified-split` |
| 23 | [دام‌های مقیاس‌بندی ویژگی](docs/recipes/feature-scaling-pitfalls.md) | Feature scaling pitfalls | پیش‌پردازش / Preprocessing | `atillai-cookbook run feature-scaling-pitfalls` |
| 24 | [همبستگی، علیت و پارادوکس سیمپسون](docs/recipes/simpson-paradox.md) | Correlation vs causation (Simpson paradox) | علیت / Causality | `atillai-cookbook run simpson-paradox` |
| 25 | [بقای کاپلان–مایر](docs/recipes/kaplan-meier.md) | Survival analysis: Kaplan-Meier | بقا / Survival | `atillai-cookbook run kaplan-meier` |
| 26 | [رگرسیون لجستیک از صفر](docs/recipes/logistic-regression-scratch.md) | Logistic regression from scratch | مدل‌ها / Models from scratch | `atillai-cookbook run logistic-regression-scratch` |
| 27 | [k-means از صفر](docs/recipes/kmeans-scratch.md) | k-means from scratch | مدل‌ها / Models from scratch | `atillai-cookbook run kmeans-scratch` |
| 28 | [بهینه‌سازی آستانه با هزینه](docs/recipes/threshold-cost-optimization.md) | Decision threshold cost optimization | تصمیم / Decision-making | `atillai-cookbook run threshold-cost-optimization` |

## شروع سریع / Quickstart

Python ≥ 3.10. No runtime dependencies.

```bash
git clone <this-repo>
cd ml-statistics-cookbook-fa
pip install -e .            # provides the `atillai-cookbook` command

atillai-cookbook list                       # all 28 recipes
atillai-cookbook run bootstrap-ci           # one seeded demo
atillai-cookbook run-all                    # every demo, real numbers
# …or without installing:
PYTHONPATH=src python -m ml_statistics_cookbook_fa list
```

به‌صورت کتابخانه / As a library:

```python
from ml_statistics_cookbook_fa.recipes.bootstrap_ci import bootstrap_ci
from ml_statistics_cookbook_fa.recipes.roc_auc_scratch import roc_auc
from ml_statistics_cookbook_fa import run_demo

print(roc_auc([1, 1, 0, 0], [0.9, 0.4, 0.6, 0.1]))   # 0.75
print(bootstrap_ci([12.1, 9.4, 15.2, 11.0, 10.3], seed=42)["bca_ci"])
print(run_demo("split-conformal"))                   # seeded, reproducible
```

## ساختار / Layout

```
src/ml_statistics_cookbook_fa/
  registry.py     catalogue of all 28 recipes (slug / FA+EN titles / category)
  cli.py          atillai-cookbook: list | run <slug> | run-all
  _common.py      quantiles, normal CDF/PPF, sigmoid, validation
  recipes/        one self-contained module per recipe, each with demo()
docs/recipes/     one bilingual page per recipe (explanation, pitfalls,
                  usage, real seeded demo output)
tests/            known-value anchor tests per recipe + registry/CLI tests
```

## تست‌ها / Tests

```bash
pip install -e ".[test]"
python -m pytest -q
```

هر دستور دست‌کم یک آزمون با مقدار مرجع معلوم دارد (PAVA روی ‎[3,1,2]‎، هولم/BH دستی، McNemar دقیق، ویلسون، کاپلان–مایر دستی، AUC با گره‌ها…) و CI روی پایتون ۳٫۱۰ تا ۳٫۱۲ به‌همراه دودِ CLI اجرا می‌شود.
Every recipe has at least one known-value anchor test; CI runs Python 3.10–3.12 plus a CLI smoke test (`list` / `run` / `run-all`).

## نسخهٔ تولیدی / Production

This repository is a transparent sample of how AtillAI teaches, builds, and audits statistics/ML code. Production data-science and AI work — model development, rigorous evaluation, Persian-language interfaces, student and industrial projects — lives at **[https://atillai.ir](https://atillai.ir)**.

این مخزن نمونه‌ای شفاف از شیوهٔ آموزش، ساخت و ممیزی کد آمار و یادگیری ماشین در آتیلاست. کار تولیدی علم داده و هوش مصنوعی — توسعهٔ مدل، ارزیابی دقیق، رابط‌های فارسی و پروژه‌های دانشجویی و صنعتی — در **[atillai.ir](https://atillai.ir)** انجام می‌شود.

## مجوز / License

MIT — see [LICENSE](LICENSE). © 2026 AtillAI (https://atillai.ir).
