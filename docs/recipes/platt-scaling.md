# 5. کالیبراسیون پلات — Platt scaling

> دسته / Category: **کالیبراسیون / Calibration** · نامک / Slug: `platt-scaling` ·
> کد / Code: [`src/ml_statistics_cookbook_fa/recipes/platt_scaling.py`](../../src/ml_statistics_cookbook_fa/recipes/platt_scaling.py) ·
> اجرا / Run: `atillai-cookbook run platt-scaling`

## توضیح / Explanation

پلات اسکیلینگ یک رگرسیون لجستیک یک‌متغیره روی امتیاز خام مدل برازش می‌کند تا امتیازها به احتمال‌های کالیبره تبدیل شوند. با دو پارامتر، روی دادهٔ اعتبارسنجی کوچک هم پایدار است؛ انتخاب اول وقتی بدکالیبرگی شکل سیگموئیدی دارد.

**EN:** Platt scaling fits a one-variable logistic regression on the raw model score, mapping scores to calibrated probabilities. Two parameters, stable on small validation sets; first choice when miscalibration is sigmoid-shaped.

## چه وقت استفاده کنیم؟ / When to use

- 🇮🇷 امتیاز مدل رتبه‌بندی خوبی دارد ولی احتمال نیست (SVM، بوستینگ، شبکهٔ عصبی بیش‌اعتماد).
- 🇬🇧 Scores rank well but are not probabilities (SVM margins, boosting, overconfident nets).

## دام‌ها / Pitfalls

- روی دادهٔ جدا از آموزش برازش کنید، وگرنه کالیبراسیون خوش‌بینانه است. / Fit on held-out data only.
- رتبه‌بندی (AUC) عوض نمی‌شود؛ فقط مقیاس احتمال اصلاح می‌شود. / AUC is unchanged; only the probability scale is fixed.
- اگر شکل بدکالیبرگی نامنظم است، ایزوتونیک بهتر است (دادهٔ بیشتر می‌خواهد). / Irregular miscalibration needs isotonic + more data.

## استفاده / Usage

```python
from ml_statistics_cookbook_fa.recipes.platt_scaling import fit_platt, platt_predict
model = fit_platt(scores_val, y_val)
probs = platt_predict(model, scores_test)
```

## خروجی دمو (واقعی، بذر ۴۲) / Demo output (real, seed 42)

این خروجی با اجرای واقعی `demo(seed=42)` تولید شده و با هر اجرا دقیقاً بازتولید می‌شود؛ داده‌ها مصنوعی و برچسب‌خورده‌اند.
Produced by actually running `demo(seed=42)`; exactly reproducible. Demo data is synthetic and labelled as such.

```json
{
  "data": "SYNTHETIC overconfident scores, cal n=800, test n=2000, seed=42",
  "platt_a": 6.7611,
  "platt_b": -4.7028,
  "ece_before": 0.1888,
  "ece_after": 0.0356
}
```

---

[⬆️ فهرست همهٔ دستورها / All recipes](../../README.md#دستورها--recipes) · ⬅️ [کالیبراسیون و ECE / Calibration & Expected Calibration Error](calibration-ece.md) · [رگرسیون ایزوتونیک (PAVA) / Isotonic regression (PAVA)](isotonic-regression.md) ➡️
