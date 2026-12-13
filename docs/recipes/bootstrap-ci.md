# 1. فاصلهٔ اطمینان بوت‌استرپ — Bootstrap confidence interval (percentile + BCa-lite)

> دسته / Category: **عدم‌قطعیت / Uncertainty** · نامک / Slug: `bootstrap-ci` ·
> کد / Code: [`src/ml_statistics_cookbook_fa/recipes/bootstrap_ci.py`](../../src/ml_statistics_cookbook_fa/recipes/bootstrap_ci.py) ·
> اجرا / Run: `atillai-cookbook run bootstrap-ci`

## توضیح / Explanation

بوت‌استرپ با نمونه‌گیری مجدد با جایگذاری از خودِ داده، توزیع نمونه‌گیری هر آماره‌ای (میانگین، میانه، AUC و…) را تقریب می‌زند؛ بدون فرض نرمال‌بودن. این دستور هم روش صدکی ساده و هم BCa را پیاده می‌کند؛ BCa با تصحیح سوگیری (z₀) و شتاب جک‌نایف (a) برای توزیع‌های چوله دقیق‌تر است.

**EN:** Resampling with replacement approximates the sampling distribution of any statistic without a normality assumption. This recipe implements both the percentile interval and BCa (bias-corrected and accelerated, via jackknife), which behaves better for skewed statistics.

## چه وقت استفاده کنیم؟ / When to use

- 🇮🇷 وقتی فرمول تحلیلی خطای استاندارد ندارید (میانه، نسبت، AUC، اختلاف دو مدل) یا توزیع چوله است.
- 🇬🇧 When no analytic standard error exists (median, ratio, AUC) or the statistic is skewed.

## دام‌ها / Pitfalls

- بوت‌استرپ دادهٔ بد را خوب نمی‌کند؛ نمونهٔ اریب، فاصلهٔ اریب می‌دهد. / Bootstrap cannot fix a biased sample.
- برای دادهٔ وابسته (سری زمانی، خوشه‌ای) باید بلوکی/خوشه‌ای نمونه بگیرید، نه تکی. / Dependent data needs block/cluster resampling.
- بذر (seed) را ثابت و تعداد تکرار را گزارش کنید تا نتیجه بازتولیدپذیر باشد. / Fix and report the seed and number of resamples.

## استفاده / Usage

```python
from ml_statistics_cookbook_fa.recipes.bootstrap_ci import bootstrap_ci
res = bootstrap_ci([12.1, 9.4, 15.2, 11.0, 10.3], n_bootstrap=2000, seed=42)
print(res['estimate'], res['percentile_ci'], res['bca_ci'])
```

## خروجی دمو (واقعی، بذر ۴۲) / Demo output (real, seed 42)

این خروجی با اجرای واقعی `demo(seed=42)` تولید شده و با هر اجرا دقیقاً بازتولید می‌شود؛ داده‌ها مصنوعی و برچسب‌خورده‌اند.
Produced by actually running `demo(seed=42)`; exactly reproducible. Demo data is synthetic and labelled as such.

```json
{
  "data": "SYNTHETIC log-normal reaction times, n=80, seed=42",
  "mean": 219.77,
  "mean_percentile_95ci": [
    201.42,
    240.12
  ],
  "mean_bca_95ci": [
    203.04,
    242.66
  ],
  "median": 207.34,
  "median_bca_95ci": [
    186.55,
    233.57
  ],
  "note_fa": "چولگی راست باعث می‌شود BCa از صدکی جابه‌جا شود."
}
```

---

[⬆️ فهرست همهٔ دستورها / All recipes](../../README.md#دستورها--recipes) · [آزمون جایگشت / Permutation test](permutation-test.md) ➡️
