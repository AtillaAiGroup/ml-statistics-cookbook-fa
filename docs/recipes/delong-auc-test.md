# 10. آزمون DeLong برای اختلاف AUC — DeLong test for paired AUC difference

> دسته / Category: **آزمون فرض / Hypothesis testing** · نامک / Slug: `delong-auc-test` ·
> کد / Code: [`src/ml_statistics_cookbook_fa/recipes/delong_auc.py`](../../src/ml_statistics_cookbook_fa/recipes/delong_auc.py) ·
> اجرا / Run: `atillai-cookbook run delong-auc-test`

## توضیح / Explanation

دو مدل روی همان بیماران/کاربران سنجیده شده‌اند؛ پس اختلاف AUC آن‌ها همبسته است و آزمون مستقل غلط است. DeLong با مؤلفه‌های ساختاری، واریانس اختلاف را درست حساب می‌کند و p و فاصلهٔ اطمینان می‌دهد.

**EN:** Two models scored on the same patients/users give correlated AUCs, so an independent-samples test is wrong. DeLong uses structural components to get the variance of the difference right, with a p-value and CI.

## چه وقت استفاده کنیم؟ / When to use

- 🇮🇷 مقایسهٔ AUC دو مدل روی یک مجموعهٔ ارزیابی مشترک.
- 🇬🇧 Comparing two models' AUCs on a shared evaluation set.

## دام‌ها / Pitfalls

- فقط برای دادهٔ زوجی (همان نمونه‌ها) است. / Paired data only — same samples for both models.
- معناداری آماری ≠ اهمیت بالینی/تجاری؛ اندازهٔ اختلاف را هم ببینید. / Significance is not importance; report the difference too.
- پیچیدگی O(n_pos × n_neg) است؛ برای میلیون‌ها ردیف مناسب نیست. / O(n_pos*n_neg); not for millions of rows.

## استفاده / Usage

```python
from ml_statistics_cookbook_fa.recipes.delong_auc import delong_test
print(delong_test(y_true, scores_model_a, scores_model_b))
```

## خروجی دمو (واقعی، بذر ۴۲) / Demo output (real, seed 42)

این خروجی با اجرای واقعی `demo(seed=42)` تولید شده و با هر اجرا دقیقاً بازتولید می‌شود؛ داده‌ها مصنوعی و برچسب‌خورده‌اند.
Produced by actually running `demo(seed=42)`; exactly reproducible. Demo data is synthetic and labelled as such.

```json
{
  "data": "SYNTHETIC paired scores n=400, seed=42",
  "auc_a": 0.9651,
  "auc_b": 0.7911,
  "difference": 0.1741,
  "ci_95": [
    0.125,
    0.2232
  ],
  "z": 6.947,
  "p_value": 0.0
}
```

---

[⬆️ فهرست همهٔ دستورها / All recipes](../../README.md#دستورها--recipes) · ⬅️ [شاخص‌های عدم‌توازن کلاس / Class-imbalance metrics (PR-AUC, balanced accuracy, MCC)](class-imbalance-metrics.md) · [آزمون McNemar / McNemar test](mcnemar-test.md) ➡️
