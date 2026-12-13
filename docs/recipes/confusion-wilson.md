# 17. ماتریس درهم‌ریختگی و فاصلهٔ ویلسون — Confusion-matrix metrics + Wilson CI

> دسته / Category: **شاخص‌ها / Metrics** · نامک / Slug: `confusion-wilson` ·
> کد / Code: [`src/ml_statistics_cookbook_fa/recipes/confusion_wilson.py`](../../src/ml_statistics_cookbook_fa/recipes/confusion_wilson.py) ·
> اجرا / Run: `atillai-cookbook run confusion-wilson`

## توضیح / Explanation

حساسیت، ویژگی، PPV و NPV هرکدام نسبتی با عدم‌قطعیت‌اند؛ گزارش نقطه‌ای بدون فاصله، به‌ویژه با نمونهٔ کم، گمراه‌کننده است. فاصلهٔ ویلسون برای نسبت‌ها، حتی نزدیک ۰ و ۱، رفتار درستی دارد و جایگزین فاصلهٔ والد (نرمال) است.

**EN:** Sensitivity, specificity, PPV, NPV are proportions with uncertainty; point estimates alone mislead, especially at small n. The Wilson interval behaves correctly even near 0 and 1, unlike the Wald (normal) interval.

## چه وقت استفاده کنیم؟ / When to use

- 🇮🇷 گزارش عملکرد در یک آستانهٔ مشخص، به‌ویژه پزشکی/غربالگری با نمونهٔ محدود.
- 🇬🇧 Reporting performance at a fixed threshold, especially medical/screening with limited n.

## دام‌ها / Pitfalls

- PPV/NPV به شیوع وابسته‌اند؛ با شیوع دیگر جابه‌جا می‌شوند. / PPV/NPV depend on prevalence.
- فاصلهٔ والد نزدیک ۰/۱ از بازه بیرون می‌زند؛ ویلسون نمی‌زند. / Wald intervals escape [0,1]; Wilson does not.
- آستانه را پیش از دیدن آزمون ثابت کنید. / Pre-specify the threshold before seeing the test set.

## استفاده / Usage

```python
from ml_statistics_cookbook_fa.recipes.confusion_wilson import threshold_metrics, wilson_ci
print(threshold_metrics(y_true, y_score, threshold=0.5))
print(wilson_ci(successes=87, n=100))
```

## خروجی دمو (واقعی، بذر ۴۲) / Demo output (real, seed 42)

این خروجی با اجرای واقعی `demo(seed=42)` تولید شده و با هر اجرا دقیقاً بازتولید می‌شود؛ داده‌ها مصنوعی و برچسب‌خورده‌اند.
Produced by actually running `demo(seed=42)`; exactly reproducible. Demo data is synthetic and labelled as such.

```json
{
  "data": "SYNTHETIC n=400, 25% positives, threshold 0.5, seed=42",
  "counts": {
    "tp": 68,
    "fp": 36,
    "tn": 283,
    "fn": 13
  },
  "sensitivity": {
    "value": 0.8395,
    "ci_95": [
      0.7445,
      0.9037
    ],
    "n": 81
  },
  "specificity": {
    "value": 0.8871,
    "ci_95": [
      0.8477,
      0.9174
    ],
    "n": 319
  },
  "ppv": {
    "value": 0.6538,
    "ci_95": [
      0.5584,
      0.7383
    ],
    "n": 104
  },
  "npv": {
    "value": 0.9561,
    "ci_95": [
      0.9263,
      0.9742
    ],
    "n": 296
  },
  "f1": 0.7351
}
```

---

[⬆️ فهرست همهٔ دستورها / All recipes](../../README.md#دستورها--recipes) · ⬅️ [ROC و AUC از صفر / ROC / AUC from scratch](roc-auc-scratch.md) · [اندازهٔ اثر: کوهن d و دلتای کلیف / Effect sizes (Cohen d, Cliff delta)](effect-sizes.md) ➡️
