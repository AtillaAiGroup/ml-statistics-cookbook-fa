# 16. ROC و AUC از صفر — ROC / AUC from scratch

> دسته / Category: **شاخص‌ها / Metrics** · نامک / Slug: `roc-auc-scratch` ·
> کد / Code: [`src/ml_statistics_cookbook_fa/recipes/roc_auc_scratch.py`](../../src/ml_statistics_cookbook_fa/recipes/roc_auc_scratch.py) ·
> اجرا / Run: `atillai-cookbook run roc-auc-scratch`

## توضیح / Explanation

AUC احتمال این است که یک مثبت تصادفی امتیاز بالاتری از یک منفی تصادفی بگیرد؛ با رتبه‌های میانگین برای گره‌ها دقیق محاسبه می‌شود و منحنی ROC مبادلهٔ حساسیت/ویژگی را در همهٔ آستانه‌ها نشان می‌دهد. این دستور هر دو را از صفر، بدون هیچ کتابخانه‌ای می‌سازد.

**EN:** AUC is the probability that a random positive outranks a random negative; average ranks handle ties exactly, and the ROC curve traces sensitivity vs 1-specificity over all thresholds. Built from scratch here.

## چه وقت استفاده کنیم؟ / When to use

- 🇮🇷 ارزیابی رتبه‌بندی طبقه‌بند، انتخاب آستانه با Youden، آموزش/ممیزی فرمول.
- 🇬🇧 Evaluating classifier ranking, Youden threshold choice, teaching/auditing the formula.

## دام‌ها / Pitfalls

- AUC به کالیبراسیون بی‌تفاوت است. / AUC ignores calibration entirely.
- در شیوع خیلی کم، PR-AUC گویاتر است. / At very low prevalence, PR-AUC is more informative.
- آستانهٔ Youden روی همان دادهٔ ارزیابی خوش‌بینانه است. / Youden on the evaluation set is optimistic.

## استفاده / Usage

```python
from ml_statistics_cookbook_fa.recipes.roc_auc_scratch import roc_auc, roc_curve
print(roc_auc([1, 1, 0, 0], [0.9, 0.4, 0.6, 0.1]))  # 0.75
```

## خروجی دمو (واقعی، بذر ۴۲) / Demo output (real, seed 42)

این خروجی با اجرای واقعی `demo(seed=42)` تولید شده و با هر اجرا دقیقاً بازتولید می‌شود؛ داده‌ها مصنوعی و برچسب‌خورده‌اند.
Produced by actually running `demo(seed=42)`; exactly reproducible. Demo data is synthetic and labelled as such.

```json
{
  "data": "SYNTHETIC n=500, 30% positives, seed=42",
  "auc": 0.9474,
  "youden": {
    "threshold": 0.4967,
    "tpr": 0.8643,
    "fpr": 0.1167,
    "youden_j": 0.7476
  },
  "roc_points": 501
}
```

---

[⬆️ فهرست همهٔ دستورها / All recipes](../../README.md#دستورها--recipes) · ⬅️ [راهزنان چنددسته و پشیمانی / Multi-armed bandits & regret](bandits-regret.md) · [ماتریس درهم‌ریختگی و فاصلهٔ ویلسون / Confusion-matrix metrics + Wilson CI](confusion-wilson.md) ➡️
