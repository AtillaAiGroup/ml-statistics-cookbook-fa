# 9. شاخص‌های عدم‌توازن کلاس — Class-imbalance metrics (PR-AUC, balanced accuracy, MCC)

> دسته / Category: **شاخص‌ها / Metrics** · نامک / Slug: `class-imbalance-metrics` ·
> کد / Code: [`src/ml_statistics_cookbook_fa/recipes/class_imbalance.py`](../../src/ml_statistics_cookbook_fa/recipes/class_imbalance.py) ·
> اجرا / Run: `atillai-cookbook run class-imbalance-metrics`

## توضیح / Explanation

با شیوع ۵٪، مدلی که همیشه «منفی» می‌گوید ۹۵٪ دقت دارد و کاملاً بی‌فایده است. PR-AUC (دقت متوسط)، دقت متوازن و MCC هر سه این تقلب را افشا می‌کنند؛ MCC حتی با یک عدد، هر چهار خانهٔ ماتریس درهم‌ریختگی را خلاصه می‌کند.

**EN:** At 5% prevalence, always predicting 'negative' scores 95% accuracy and is useless. PR-AUC (average precision), balanced accuracy, and MCC all expose that trick; MCC summarises all four confusion cells in one number.

## چه وقت استفاده کنیم؟ / When to use

- 🇮🇷 کلاس مثبت نادر است: تقلب، بیماری، ریزش مشتری، نقص تولید.
- 🇬🇧 The positive class is rare: fraud, disease, churn, manufacturing defects.

## دام‌ها / Pitfalls

- دقت خام را در دادهٔ نامتوازن گزارش نکنید. / Never report raw accuracy on imbalanced data.
- خط پایهٔ PR-AUC برابر شیوع است، نه ۰٫۵. / The PR-AUC baseline is the prevalence, not 0.5.
- متوازن‌سازی آموزش، احتمال‌ها را خراب می‌کند؛ دوباره کالیبره کنید. / Resampling breaks probabilities; recalibrate after.

## استفاده / Usage

```python
from ml_statistics_cookbook_fa.recipes.class_imbalance import average_precision, matthews_corrcoef
print(average_precision(y_true, y_score), matthews_corrcoef(y_true, y_pred))
```

## خروجی دمو (واقعی، بذر ۴۲) / Demo output (real, seed 42)

این خروجی با اجرای واقعی `demo(seed=42)` تولید شده و با هر اجرا دقیقاً بازتولید می‌شود؛ داده‌ها مصنوعی و برچسب‌خورده‌اند.
Produced by actually running `demo(seed=42)`; exactly reproducible. Demo data is synthetic and labelled as such.

```json
{
  "data": "SYNTHETIC n=2000, ~5% positives, seed=42",
  "prevalence": 0.048,
  "trivial_all_negative": {
    "accuracy": 0.952,
    "balanced_accuracy": 0.5,
    "mcc": 0.0
  },
  "real_model": {
    "accuracy": 0.8915,
    "pr_auc": 0.7465,
    "pr_auc_baseline_prevalence": 0.048,
    "balanced_accuracy": 0.8837,
    "mcc": 0.4665
  }
}
```

---

[⬆️ فهرست همهٔ دستورها / All recipes](../../README.md#دستورها--recipes) · ⬅️ [دام‌های اعتبارسنجی متقاطع و نشت داده / Cross-validation pitfalls & leakage demo](cv-leakage.md) · [آزمون DeLong برای اختلاف AUC / DeLong test for paired AUC difference](delong-auc-test.md) ➡️
