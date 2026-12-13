# 12. اهمیت جایگشتی ویژگی — Permutation importance (SHAP-like, model-agnostic)

> دسته / Category: **تفسیرپذیری / Interpretability** · نامک / Slug: `permutation-importance` ·
> کد / Code: [`src/ml_statistics_cookbook_fa/recipes/permutation_importance.py`](../../src/ml_statistics_cookbook_fa/recipes/permutation_importance.py) ·
> اجرا / Run: `atillai-cookbook run permutation-importance`

## توضیح / Explanation

اهمیت جایگشتی می‌پرسد: اگر این ستون را به‌هم بریزم، عملکرد مدل چقدر افت می‌کند؟ افت بزرگ یعنی مدل واقعاً به آن ویژگی تکیه دارد. مدل-ناوابسته است و روی دادهٔ نگه‌داشته‌شده، تصویر صادقانه‌ای از اتکای مدل می‌دهد (نه علیت).

**EN:** Permutation importance asks: shuffle this column — how much does performance drop? A big drop means the model truly relies on that feature. Model-agnostic, and honest on held-out data (reliance, not causation).

## چه وقت استفاده کنیم؟ / When to use

- 🇮🇷 رتبه‌بندی ویژگی‌ها برای هر مدلی، ممیزی اتکای مدل به ستون‌های مشکوک/نشت‌دار.
- 🇬🇧 Ranking features for any model; auditing reliance on suspicious or leaky columns.

## دام‌ها / Pitfalls

- ویژگی‌های همبسته اهمیت هم را می‌دزدند؛ گروهی جایگشت کنید. / Correlated features steal each other's importance; permute groups.
- روی دادهٔ آموزش اهمیت باد می‌کند؛ روی نگه‌داشته‌شده بسنجید. / Measure on held-out data, not training data.
- اهمیت ≠ اثر علّی؛ فقط اتکای مدل است. / Importance is model reliance, not a causal effect.

## استفاده / Usage

```python
from ml_statistics_cookbook_fa.recipes.permutation_importance import permutation_importance
res = permutation_importance(predict_fn, X_test, y_test, seed=42)
```

## خروجی دمو (واقعی، بذر ۴۲) / Demo output (real, seed 42)

این خروجی با اجرای واقعی `demo(seed=42)` تولید شده و با هر اجرا دقیقاً بازتولید می‌شود؛ داده‌ها مصنوعی و برچسب‌خورده‌اند.
Produced by actually running `demo(seed=42)`; exactly reproducible. Demo data is synthetic and labelled as such.

```json
{
  "data": "SYNTHETIC n=600, y from x0+0.4*x1, seed=42",
  "baseline_accuracy": 0.85,
  "importance": {
    "x0_signal": 0.3195,
    "x1_weak": 0.0617,
    "x2_noise": 0.0,
    "x3_noise": 0.0
  },
  "ranking": [
    "x0_signal",
    "x1_weak",
    "x2_noise",
    "x3_noise"
  ]
}
```

---

[⬆️ فهرست همهٔ دستورها / All recipes](../../README.md#دستورها--recipes) · ⬅️ [آزمون McNemar / McNemar test](mcnemar-test.md) · [تشخیص رانش با PSI / Drift detection with PSI](drift-psi.md) ➡️
