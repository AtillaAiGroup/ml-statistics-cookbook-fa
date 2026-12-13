# 26. رگرسیون لجستیک از صفر — Logistic regression from scratch

> دسته / Category: **مدل‌ها / Models from scratch** · نامک / Slug: `logistic-regression-scratch` ·
> کد / Code: [`src/ml_statistics_cookbook_fa/recipes/logistic_regression.py`](../../src/ml_statistics_cookbook_fa/recipes/logistic_regression.py) ·
> اجرا / Run: `atillai-cookbook run logistic-regression-scratch`

## توضیح / Explanation

رگرسیون لجستیک با گرادیان نزولی روی زیان لگاریتمی، قلب بسیاری از سیستم‌های تولیدی است: سریع، کالیبره و قابل‌تفسیر. این دستور استانداردسازی داخلی، منظم‌سازی L2 و گزارش log-loss/دقت را از صفر پیاده می‌کند تا هیچ جعبهٔ سیاهی نماند.

**EN:** Logistic regression trained by gradient descent on log-loss powers many production systems: fast, calibrated, interpretable. This recipe implements internal standardisation, L2 regularisation, and log-loss/accuracy reporting from scratch — no black box.

## چه وقت استفاده کنیم؟ / When to use

- 🇮🇷 خط پایهٔ قوی برای طبقه‌بندی جدولی، امتیازدهی قابل‌ممیزی، آموزش سازوکار گرادیان.
- 🇬🇧 A strong tabular-classification baseline, auditable scoring, learning gradient mechanics.

## دام‌ها / Pitfalls

- بدون مقیاس‌بندی، گرادیان نزولی کند/ناپایدار می‌شود. / Without scaling, gradient descent is slow/unstable.
- جدایی کامل بدون منظم‌سازی وزن‌ها را به بی‌نهایت می‌برد. / Perfect separation without regularisation sends weights to infinity.
- ضریب‌ها اثر علّی نیستند؛ هم‌خطی تفسیر را خراب می‌کند. / Coefficients are not causal effects; collinearity breaks interpretation.

## استفاده / Usage

```python
from ml_statistics_cookbook_fa.recipes.logistic_regression import LogisticRegressionScratch
model = LogisticRegressionScratch().fit(X_train, y_train)
probs = model.predict_proba(X_test)
```

## خروجی دمو (واقعی، بذر ۴۲) / Demo output (real, seed 42)

این خروجی با اجرای واقعی `demo(seed=42)` تولید شده و با هر اجرا دقیقاً بازتولید می‌شود؛ داده‌ها مصنوعی و برچسب‌خورده‌اند.
Produced by actually running `demo(seed=42)`; exactly reproducible. Demo data is synthetic and labelled as such.

```json
{
  "data": "SYNTHETIC 2 Gaussians + 1 noise feature, n=600, seed=42",
  "coefficients_standardised": [
    2.9611,
    1.6965,
    -0.2308
  ],
  "train_log_loss_first_epoch": 0.5906,
  "train_log_loss_final": 0.2335,
  "test_accuracy": 0.9067,
  "test_log_loss": 0.2162
}
```

---

[⬆️ فهرست همهٔ دستورها / All recipes](../../README.md#دستورها--recipes) · ⬅️ [بقای کاپلان–مایر / Survival analysis: Kaplan-Meier](kaplan-meier.md) · [k-means از صفر / k-means from scratch](kmeans-scratch.md) ➡️
