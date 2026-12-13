# 6. رگرسیون ایزوتونیک (PAVA) — Isotonic regression (PAVA)

> دسته / Category: **کالیبراسیون / Calibration** · نامک / Slug: `isotonic-regression` ·
> کد / Code: [`src/ml_statistics_cookbook_fa/recipes/isotonic_regression.py`](../../src/ml_statistics_cookbook_fa/recipes/isotonic_regression.py) ·
> اجرا / Run: `atillai-cookbook run isotonic-regression`

## توضیح / Explanation

رگرسیون ایزوتونیک بهترین برازش یکنواخت (غیرنزولی) را بدون هیچ فرض پارامتری پیدا می‌کند؛ الگوریتم PAVA بلوک‌های ناقض یکنواختی را ادغام و میانگین‌گیری می‌کند. برای کالیبراسیون با دادهٔ کافی، انعطاف‌پذیرتر از پلات است.

**EN:** Isotonic regression finds the best non-decreasing fit with no parametric assumption; PAVA pools adjacent violators and averages them. For calibration with enough data it is more flexible than Platt.

## چه وقت استفاده کنیم؟ / When to use

- 🇮🇷 بدکالیبرگی شکل نامنظم دارد و دست‌کم چند صد نمونهٔ کالیبراسیون دارید.
- 🇬🇧 Miscalibration is irregularly shaped and you have at least a few hundred calibration points.

## دام‌ها / Pitfalls

- با دادهٔ کم بیش‌برازش می‌کند؛ پلات امن‌تر است. / Overfits with little data; Platt is safer.
- خروجی پله‌ای است؛ برای احتمال‌های هموار درون‌یابی لازم است. / Output is stepwise; interpolate for smooth probabilities.
- فقط یکنواختی را تضمین می‌کند، نه درستی رتبه‌بندی مدل پایه را. / It preserves ranking; it cannot fix a bad ranker.

## استفاده / Usage

```python
from ml_statistics_cookbook_fa.recipes.isotonic_regression import fit_isotonic, isotonic_predict
model = fit_isotonic(scores_val, y_val)
probs = isotonic_predict(model, scores_test)
```

## خروجی دمو (واقعی، بذر ۴۲) / Demo output (real, seed 42)

این خروجی با اجرای واقعی `demo(seed=42)` تولید شده و با هر اجرا دقیقاً بازتولید می‌شود؛ داده‌ها مصنوعی و برچسب‌خورده‌اند.
Produced by actually running `demo(seed=42)`; exactly reproducible. Demo data is synthetic and labelled as such.

```json
{
  "data": "SYNTHETIC stretched scores, cal n=1500, test n=2000, seed=42",
  "ece_before": 0.0237,
  "ece_after": 0.0228,
  "pava_example_[3,1,2]": [
    2.0,
    2.0,
    2.0
  ]
}
```

---

[⬆️ فهرست همهٔ دستورها / All recipes](../../README.md#دستورها--recipes) · ⬅️ [کالیبراسیون پلات / Platt scaling](platt-scaling.md) · [پیش‌بینی همدیس جداشده / Split conformal prediction](split-conformal.md) ➡️
