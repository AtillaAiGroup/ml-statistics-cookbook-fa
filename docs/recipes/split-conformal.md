# 7. پیش‌بینی همدیس جداشده — Split conformal prediction

> دسته / Category: **عدم‌قطعیت / Uncertainty** · نامک / Slug: `split-conformal` ·
> کد / Code: [`src/ml_statistics_cookbook_fa/recipes/split_conformal.py`](../../src/ml_statistics_cookbook_fa/recipes/split_conformal.py) ·
> اجرا / Run: `atillai-cookbook run split-conformal`

## توضیح / Explanation

پیش‌بینی همدیس برای هر مدلِ ازپیش‌آموزش‌دیده، بازه‌ای با پوشش تضمینی می‌سازد: روی مجموعهٔ کالیبراسیون، چندکِ اصلاح‌شدهٔ خطاهای مطلق را می‌گیرد و همان را به پیش‌بینی نقطه‌ای اضافه/کم می‌کند. تضمین پوشش، نمونه‌محدود و بدون فرض توزیع است (فقط تبادل‌پذیری).

**EN:** Conformal prediction wraps any pretrained model with intervals of guaranteed coverage: take a finite-sample-corrected quantile of calibration residuals and add/subtract it. The coverage guarantee is distribution-free (exchangeability only).

## چه وقت استفاده کنیم؟ / When to use

- 🇮🇷 وقتی به‌جای عدد نقطه‌ای، بازهٔ قابل‌اعتماد با سطح پوشش مشخص (مثلاً ۹۰٪) لازم است.
- 🇬🇧 When a trustworthy interval with a stated coverage level (e.g. 90%) matters more than a point number.

## دام‌ها / Pitfalls

- پوشش حاشیه‌ای است، نه شرطی برای هر زیرگروه. / Coverage is marginal, not conditional per subgroup.
- دادهٔ کالیبراسیون نباید در آموزش مدل استفاده شده باشد. / Calibration data must not have trained the model.
- با جابه‌جایی توزیع (drift) تضمین از بین می‌رود. / Distribution shift breaks the guarantee.

## استفاده / Usage

```python
from ml_statistics_cookbook_fa.recipes.split_conformal import conformal_quantile, conformal_interval
q = conformal_quantile(cal_residuals, alpha=0.10)
lo, hi = conformal_interval(pred, q)
```

## خروجی دمو (واقعی، بذر ۴۲) / Demo output (real, seed 42)

این خروجی با اجرای واقعی `demo(seed=42)` تولید شده و با هر اجرا دقیقاً بازتولید می‌شود؛ داده‌ها مصنوعی و برچسب‌خورده‌اند.
Produced by actually running `demo(seed=42)`; exactly reproducible. Demo data is synthetic and labelled as such.

```json
{
  "data": "SYNTHETIC y=3x+N(0,2), cal n=500, test n=2000, seed=42",
  "alpha": 0.1,
  "q": 3.3674,
  "interval_half_width": 3.3674,
  "empirical_coverage": 0.912,
  "note_fa": "پوشش تجربی باید نزدیک ۰٫۹۰ یا کمی بالاتر باشد."
}
```

---

[⬆️ فهرست همهٔ دستورها / All recipes](../../README.md#دستورها--recipes) · ⬅️ [رگرسیون ایزوتونیک (PAVA) / Isotonic regression (PAVA)](isotonic-regression.md) · [دام‌های اعتبارسنجی متقاطع و نشت داده / Cross-validation pitfalls & leakage demo](cv-leakage.md) ➡️
