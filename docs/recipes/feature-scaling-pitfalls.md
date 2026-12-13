# 23. دام‌های مقیاس‌بندی ویژگی — Feature scaling pitfalls

> دسته / Category: **پیش‌پردازش / Preprocessing** · نامک / Slug: `feature-scaling-pitfalls` ·
> کد / Code: [`src/ml_statistics_cookbook_fa/recipes/feature_scaling.py`](../../src/ml_statistics_cookbook_fa/recipes/feature_scaling.py) ·
> اجرا / Run: `atillai-cookbook run feature-scaling-pitfalls`

## توضیح / Explanation

مقیاس‌بندی روی کل داده نشت است؛ min-max با یک دادهٔ پرت له می‌شود؛ و مدل‌های درختی اصلاً به مقیاس نیاز ندارند. این دستور استانداردسازی، min-max و مقیاس مقاوم (میانه/IQR) را با دموهای هر دام پیاده می‌کند.

**EN:** Scaling fitted on all data leaks; min-max collapses under one outlier; tree models need no scaling at all. This recipe implements standardisation, min-max, and robust (median/IQR) scaling with a demo of each pitfall.

## چه وقت استفاده کنیم؟ / When to use

- 🇮🇷 مدل‌های فاصله‌محور/گرادیانی (kNN، SVM، لجستیک، شبکهٔ عصبی) و هر خط لولهٔ پیش‌پردازش.
- 🇬🇧 Distance/gradient models (kNN, SVM, logistic, neural nets) and any preprocessing pipeline.

## دام‌ها / Pitfalls

- مقیاس‌گر را فقط روی آموزش برازش و روی آزمون اعمال کنید. / Fit the scaler on train only; apply to test.
- دادهٔ پرت min-max را بی‌اثر می‌کند؛ مقاوم یا برش (clip) بهتر است. / Outliers crush min-max; use robust scaling or clipping.
- درخت‌ها به مقیاس حساس نیستند؛ مقیاس‌بندی بی‌جهت تفسیر را سخت می‌کند. / Trees are scale-invariant; needless scaling hurts interpretability.

## استفاده / Usage

```python
from ml_statistics_cookbook_fa.recipes.feature_scaling import StandardScaler
scaler = StandardScaler().fit(X_train)
X_test_scaled = scaler.transform(X_test)
```

## خروجی دمو (واقعی، بذر ۴۲) / Demo output (real, seed 42)

این خروجی با اجرای واقعی `demo(seed=42)` تولید شده و با هر اجرا دقیقاً بازتولید می‌شود؛ داده‌ها مصنوعی و برچسب‌خورده‌اند.
Produced by actually running `demo(seed=42)`; exactly reproducible. Demo data is synthetic and labelled as such.

```json
{
  "data": "SYNTHETIC train N(100,15), shifted test N(115,15), seed=42",
  "test_mean_scaled_honest_fit_on_train": 0.8819,
  "test_mean_scaled_leaky_fit_on_all": 0.5931,
  "outlier_demo_value_55": {
    "minmax_with_one_outlier_5000": 0.0032,
    "robust_with_one_outlier_5000": 0.8023
  },
  "note_fa": "برازش نشتی، جابه‌جایی واقعی آزمون را پنهان می‌کند."
}
```

---

[⬆️ فهرست همهٔ دستورها / All recipes](../../README.md#دستورها--recipes) · ⬅️ [تقسیم طبقه‌ای آموزش/آزمون / Stratified train-test split](stratified-split.md) · [همبستگی، علیت و پارادوکس سیمپسون / Correlation vs causation (Simpson paradox)](simpson-paradox.md) ➡️
