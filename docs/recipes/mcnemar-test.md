# 11. آزمون McNemar — McNemar test

> دسته / Category: **آزمون فرض / Hypothesis testing** · نامک / Slug: `mcnemar-test` ·
> کد / Code: [`src/ml_statistics_cookbook_fa/recipes/mcnemar_test.py`](../../src/ml_statistics_cookbook_fa/recipes/mcnemar_test.py) ·
> اجرا / Run: `atillai-cookbook run mcnemar-test`

## توضیح / Explanation

وقتی دو طبقه‌بند روی همان نمونه‌ها سنجیده می‌شوند، فقط نمونه‌هایی که اختلاف دارند اطلاعات دارند: b نمونه‌ای که فقط A درست گفته و c نمونه‌ای که فقط B درست گفته. McNemar دقیق (دوجمله‌ای) یا کای‌دو با تصحیح پیوستگی، برابری نرخ خطا را می‌آزماید.

**EN:** When two classifiers are evaluated on the same samples, only disagreements carry information: b cases only A got right, c cases only B got right. Exact binomial or continuity-corrected chi-square McNemar tests equal error rates.

## چه وقت استفاده کنیم؟ / When to use

- 🇮🇷 مقایسهٔ دقت دو مدل روی یک مجموعهٔ آزمون مشترک، یا قبل/بعد روی همان افراد.
- 🇬🇧 Comparing two models' accuracy on a shared test set, or before/after on the same people.

## دام‌ها / Pitfalls

- فقط روی اختلاف‌ها کار می‌کند؛ b+c کوچک یعنی توان کم. / Only discordant pairs count; small b+c means low power.
- برای b+c < 25 نسخهٔ دقیق را ترجیح دهید. / Prefer the exact version when b+c < 25.
- اندازهٔ اختلاف دقت را کنار p گزارش کنید. / Report the accuracy difference next to p.

## استفاده / Usage

```python
from ml_statistics_cookbook_fa.recipes.mcnemar_test import mcnemar_test
print(mcnemar_test(y_true, pred_a, pred_b))
```

## خروجی دمو (واقعی، بذر ۴۲) / Demo output (real, seed 42)

این خروجی با اجرای واقعی `demo(seed=42)` تولید شده و با هر اجرا دقیقاً بازتولید می‌شود؛ داده‌ها مصنوعی و برچسب‌خورده‌اند.
Produced by actually running `demo(seed=42)`; exactly reproducible. Demo data is synthetic and labelled as such.

```json
{
  "data": "SYNTHETIC paired predictions n=300, seed=42",
  "b_only_a_correct": 54,
  "c_only_b_correct": 35,
  "accuracy_a": 0.85,
  "accuracy_b": 0.7867,
  "p_exact": 0.0558,
  "p_chi2_cc": 0.0564
}
```

---

[⬆️ فهرست همهٔ دستورها / All recipes](../../README.md#دستورها--recipes) · ⬅️ [آزمون DeLong برای اختلاف AUC / DeLong test for paired AUC difference](delong-auc-test.md) · [اهمیت جایگشتی ویژگی / Permutation importance (SHAP-like, model-agnostic)](permutation-importance.md) ➡️
