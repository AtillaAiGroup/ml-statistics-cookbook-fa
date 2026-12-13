# 25. بقای کاپلان–مایر — Survival analysis: Kaplan-Meier

> دسته / Category: **بقا / Survival** · نامک / Slug: `kaplan-meier` ·
> کد / Code: [`src/ml_statistics_cookbook_fa/recipes/kaplan_meier.py`](../../src/ml_statistics_cookbook_fa/recipes/kaplan_meier.py) ·
> اجرا / Run: `atillai-cookbook run kaplan-meier`

## توضیح / Explanation

وقتی پیامد «زمان تا رویداد» است و بخشی از نمونه سانسور شده‌اند (هنوز رویداد ندیده‌اند)، میانگین ساده غلط است. برآوردگر کاپلان–مایر منحنی بقا را پله‌ای می‌سازد و میانهٔ بقا و خطای گرین‌وود را می‌دهد.

**EN:** When the outcome is time-to-event with censoring (some subjects not yet observed to fail), plain averages are wrong. The Kaplan-Meier estimator builds the stepwise survival curve, with median survival and Greenwood standard errors.

## چه وقت استفاده کنیم؟ / When to use

- 🇮🇷 ریزش مشتری، خرابی دستگاه، بقای بیمار، زمان تا تبدیل — هر «زمان تا…» با سانسور.
- 🇬🇧 Churn, device failure, patient survival, time-to-convert — any censored time-to-event.

## دام‌ها / Pitfalls

- سانسور اطلاع‌رسان (خروج به‌علت بدحالی) برآورد را اریب می‌کند. / Informative censoring biases KM.
- میانهٔ بقا ممکن است تعریف‌نشده باشد اگر منحنی به ۰٫۵ نرسد. / Median is undefined if the curve never reaches 0.5.
- KM توصیفی است؛ برای اثر متغیرها Cox لازم است. / KM is descriptive; covariate effects need Cox.

## استفاده / Usage

```python
from ml_statistics_cookbook_fa.recipes.kaplan_meier import kaplan_meier, median_survival
curve = kaplan_meier(times, events)  # events: 1=event, 0=censored
print(median_survival(curve))
```

## خروجی دمو (واقعی، بذر ۴۲) / Demo output (real, seed 42)

این خروجی با اجرای واقعی `demo(seed=42)` تولید شده و با هر اجرا دقیقاً بازتولید می‌شود؛ داده‌ها مصنوعی و برچسب‌خورده‌اند.
Produced by actually running `demo(seed=42)`; exactly reproducible. Demo data is synthetic and labelled as such.

```json
{
  "data": "SYNTHETIC exponential mean 18mo, censored at 24mo, n=300, seed=42",
  "events_observed": 223,
  "censored": 77,
  "survival_at_6mo": 0.6667,
  "survival_at_12mo": 0.5,
  "survival_at_24mo": 0.2567,
  "median_survival_months": 12.07,
  "true_median_months": 12.48
}
```

---

[⬆️ فهرست همهٔ دستورها / All recipes](../../README.md#دستورها--recipes) · ⬅️ [همبستگی، علیت و پارادوکس سیمپسون / Correlation vs causation (Simpson paradox)](simpson-paradox.md) · [رگرسیون لجستیک از صفر / Logistic regression from scratch](logistic-regression-scratch.md) ➡️
