# 4. کالیبراسیون و ECE — Calibration & Expected Calibration Error

> دسته / Category: **کالیبراسیون / Calibration** · نامک / Slug: `calibration-ece` ·
> کد / Code: [`src/ml_statistics_cookbook_fa/recipes/calibration_ece.py`](../../src/ml_statistics_cookbook_fa/recipes/calibration_ece.py) ·
> اجرا / Run: `atillai-cookbook run calibration-ece`

## توضیح / Explanation

مدلی با AUC بالا هم می‌تواند احتمال‌های دروغ بگوید: وقتی می‌گوید «۸۰٪» فقط ۵۰٪ رخ دهد. ECE میانگین وزنی فاصلهٔ احتمال پیش‌بینی‌شده و نرخ واقعی در بازه‌هاست و جدول بازه‌ها نشان می‌دهد کجا و چقدر بدکالیبره‌ایم.

**EN:** A high-AUC model can still lie with its probabilities: '80%' that happens 50% of the time. ECE is the weighted gap between predicted probability and observed rate across bins; the bins table shows where and how badly.

## چه وقت استفاده کنیم؟ / When to use

- 🇮🇷 هرجا خروجی مدل به‌عنوان احتمال مصرف می‌شود: قیمت‌گذاری، تصمیم پزشکی، آستانهٔ هزینه.
- 🇬🇧 Whenever model output is consumed as a probability: pricing, medical decisions, cost thresholds.

## دام‌ها / Pitfalls

- ECE به تعداد/مرز بازه‌ها حساس است؛ جدول بازه‌ها را هم گزارش کنید. / ECE depends on binning — report the bins table too.
- کالیبراسیون روی همان دادهٔ آموزش خوش‌بینانه است؛ روی اعتبارسنجی بسنجید. / Measure on held-out data, not training data.
- AUC خوب ≠ احتمال خوب؛ هر دو را گزارش کنید. / Good AUC is not good probability; report both.

## استفاده / Usage

```python
from ml_statistics_cookbook_fa.recipes.calibration_ece import expected_calibration_error
print(expected_calibration_error([0, 1, 1, 0], [0.1, 0.9, 0.8, 0.2]))
```

## خروجی دمو (واقعی، بذر ۴۲) / Demo output (real, seed 42)

این خروجی با اجرای واقعی `demo(seed=42)` تولید شده و با هر اجرا دقیقاً بازتولید می‌شود؛ داده‌ها مصنوعی و برچسب‌خورده‌اند.
Produced by actually running `demo(seed=42)`; exactly reproducible. Demo data is synthetic and labelled as such.

```json
{
  "data": "SYNTHETIC n=2000 overconfident scores, seed=42",
  "ece_10bins": 0.1893,
  "brier": 0.2378,
  "bins_5": [
    {
      "range": "0.0-0.2",
      "n": 8,
      "mean_pred": 0.158,
      "rate": 0.0
    },
    {
      "range": "0.2-0.4",
      "n": 145,
      "mean_pred": 0.325,
      "rate": 0.138
    },
    {
      "range": "0.4-0.6",
      "n": 461,
      "mean_pred": 0.509,
      "rate": 0.252
    },
    {
      "range": "0.6-0.8",
      "n": 797,
      "mean_pred": 0.701,
      "rate": 0.481
    },
    {
      "range": "0.8-1.0",
      "n": 589,
      "mean_pred": 0.875,
      "rate": 0.779
    }
  ]
}
```

---

[⬆️ فهرست همهٔ دستورها / All recipes](../../README.md#دستورها--recipes) · ⬅️ [توان و حجم نمونهٔ آزمون A/B / A/B test power & sample size](ab-power-sample-size.md) · [کالیبراسیون پلات / Platt scaling](platt-scaling.md) ➡️
