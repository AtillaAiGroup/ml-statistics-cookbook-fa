# 2. آزمون جایگشت — Permutation test

> دسته / Category: **آزمون فرض / Hypothesis testing** · نامک / Slug: `permutation-test` ·
> کد / Code: [`src/ml_statistics_cookbook_fa/recipes/permutation_test.py`](../../src/ml_statistics_cookbook_fa/recipes/permutation_test.py) ·
> اجرا / Run: `atillai-cookbook run permutation-test`

## توضیح / Explanation

آزمون جایگشت فرض صفرِ «برچسب گروه بی‌اثر است» را مستقیم شبیه‌سازی می‌کند: برچسب‌ها را هزاران بار به‌هم می‌ریزد و می‌بیند اختلاف مشاهده‌شده چقدر در توزیع صفر افراطی است. بدون هیچ فرض توزیعی، برای هر آماره‌ای کار می‌کند.

**EN:** The permutation test simulates the null 'group labels do not matter' directly: shuffle labels thousands of times and locate the observed difference in that null distribution. No distributional assumptions, any statistic.

## چه وقت استفاده کنیم؟ / When to use

- 🇮🇷 نمونهٔ کوچک، توزیع نامعلوم/چوله، یا آمارهٔ سفارشی که آزمون کلاسیک ندارد.
- 🇬🇧 Small samples, unknown/skewed distributions, or a custom statistic with no classical test.

## دام‌ها / Pitfalls

- واحد جایگشت باید واحد تصادفی‌سازی باشد (بیمار، نه اندازه‌گیری تکراری). / Permute at the randomisation unit, not repeated measures.
- p را با تصحیح ‎(k+1)/(B+1)‎ گزارش کنید تا هرگز صفر نشود. / Use the (k+1)/(B+1) correction so p is never 0.
- جایگشت، برابری کل توزیع‌ها را می‌آزماید، نه فقط میانگین‌ها را. / It tests equality of distributions, not only means.

## استفاده / Usage

```python
from ml_statistics_cookbook_fa.recipes.permutation_test import permutation_test
print(permutation_test([5.1, 6.2, 5.8], [3.9, 4.4, 4.1], seed=42))
```

## خروجی دمو (واقعی، بذر ۴۲) / Demo output (real, seed 42)

این خروجی با اجرای واقعی `demo(seed=42)` تولید شده و با هر اجرا دقیقاً بازتولید می‌شود؛ داده‌ها مصنوعی و برچسب‌خورده‌اند.
Produced by actually running `demo(seed=42)`; exactly reproducible. Demo data is synthetic and labelled as such.

```json
{
  "data": "SYNTHETIC n=30+30, true shift +1.4, seed=42",
  "mean_treatment": 11.411,
  "mean_control": 10.058,
  "observed_diff": 1.353,
  "p_value": 0.0184
}
```

---

[⬆️ فهرست همهٔ دستورها / All recipes](../../README.md#دستورها--recipes) · ⬅️ [فاصلهٔ اطمینان بوت‌استرپ / Bootstrap confidence interval (percentile + BCa-lite)](bootstrap-ci.md) · [توان و حجم نمونهٔ آزمون A/B / A/B test power & sample size](ab-power-sample-size.md) ➡️
