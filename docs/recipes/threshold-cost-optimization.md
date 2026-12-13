# 28. بهینه‌سازی آستانه با هزینه — Decision threshold cost optimization

> دسته / Category: **تصمیم / Decision-making** · نامک / Slug: `threshold-cost-optimization` ·
> کد / Code: [`src/ml_statistics_cookbook_fa/recipes/threshold_cost.py`](../../src/ml_statistics_cookbook_fa/recipes/threshold_cost.py) ·
> اجرا / Run: `atillai-cookbook run threshold-cost-optimization`

## توضیح / Explanation

آستانهٔ ۰٫۵ فقط وقتی درست است که هزینهٔ خطای مثبت و منفی برابر باشد؛ در تقلب، پزشکی و ریزش تقریباً هرگز برابر نیست. این دستور هزینهٔ کل هر آستانه را حساب و آستانهٔ کمینه‌کنندهٔ هزینه را پیدا می‌کند — تصمیم، نه عادت.

**EN:** Threshold 0.5 is only right when false positives and false negatives cost the same; in fraud, medicine, and churn they almost never do. This recipe computes total cost per threshold and finds the cost-minimising one — a decision, not a habit.

## چه وقت استفاده کنیم؟ / When to use

- 🇮🇷 هر طبقه‌بندی که به اقدام واقعی وصل است و هزینهٔ دو خطا متفاوت است.
- 🇬🇧 Any classifier wired to a real action where the two errors cost differently.

## دام‌ها / Pitfalls

- هزینه‌ها را از کسب‌وکار بگیرید، نه از حدس مدل‌ساز. / Get costs from the business, not the modeller's guess.
- آستانه را روی اعتبارسنجی انتخاب و روی آزمون گزارش کنید. / Pick the threshold on validation, report on test.
- با تغییر شیوع/هزینه، آستانهٔ بهینه جابه‌جا می‌شود؛ بازبینی دوره‌ای لازم است. / Revisit when prevalence or costs drift.

## استفاده / Usage

```python
from ml_statistics_cookbook_fa.recipes.threshold_cost import optimal_threshold
print(optimal_threshold(y_val, scores_val, cost_fp=1, cost_fn=20))
```

## خروجی دمو (واقعی، بذر ۴۲) / Demo output (real, seed 42)

این خروجی با اجرای واقعی `demo(seed=42)` تولید شده و با هر اجرا دقیقاً بازتولید می‌شود؛ داده‌ها مصنوعی و برچسب‌خورده‌اند.
Produced by actually running `demo(seed=42)`; exactly reproducible. Demo data is synthetic and labelled as such.

```json
{
  "data": "SYNTHETIC fraud-like n=3000, 3% positives, seed=42",
  "cost_fp": 1.0,
  "cost_fn": 20.0,
  "optimal_threshold": 0.4786,
  "theoretical_threshold_if_calibrated": 0.0476,
  "total_cost_optimal": 449.0,
  "total_cost_at_0.5": 477.0,
  "fp_at_optimal": 209,
  "fn_at_optimal": 12,
  "note_fa": "آستانهٔ بهینه خیلی پایین‌تر از ۰٫۵ است، چون FN بیست برابر گران‌تر است."
}
```

---

[⬆️ فهرست همهٔ دستورها / All recipes](../../README.md#دستورها--recipes) · ⬅️ [k-means از صفر / k-means from scratch](kmeans-scratch.md)
