# 8. دام‌های اعتبارسنجی متقاطع و نشت داده — Cross-validation pitfalls & leakage demo

> دسته / Category: **اعتبارسنجی / Validation** · نامک / Slug: `cv-leakage` ·
> کد / Code: [`src/ml_statistics_cookbook_fa/recipes/cv_leakage.py`](../../src/ml_statistics_cookbook_fa/recipes/cv_leakage.py) ·
> اجرا / Run: `atillai-cookbook run cv-leakage`

## توضیح / Explanation

نشتی یعنی اطلاعاتِ مجموعهٔ آزمون، پیش از ارزیابی، به آموزش راه پیدا کند: انتخاب ویژگی، مقیاس‌بندی یا کدگذاری هدف روی کل داده. نتیجه، دقتی درخشان در آزمایشگاه و فروپاشی در تولید است. این دمو با انتخاب ویژگی روی کل داده در برابر داخل هر فولد، اندازهٔ خوش‌بینی کاذب را نشان می‌دهد.

**EN:** Leakage is test information reaching training before evaluation: feature selection, scaling, or target encoding fitted on all data. The result shines in the lab and collapses in production. This demo measures the false optimism of selecting features on all data vs inside each fold.

## چه وقت استفاده کنیم؟ / When to use

- 🇮🇷 هر ارزیابی مدلی؛ به‌ویژه با ویژگی‌های زیاد و نمونهٔ کم، جایی که نشت بیشترین سود کاذب را می‌دهد.
- 🇬🇧 Every model evaluation, especially many features + few samples, where leakage pays most.

## دام‌ها / Pitfalls

- هر تبدیلی که از داده یاد می‌گیرد (مقیاس، ایمپیوت، انتخاب ویژگی) باید داخل فولد برازش شود. / Anything fitted from data belongs inside the fold.
- دادهٔ تکراری/گروهی (یک بیمار، چند ردیف) به GroupKFold نیاز دارد. / Repeated/grouped rows need GroupKFold.
- سری زمانی را تصادفی فولد نکنید؛ آینده نباید گذشته را آموزش دهد. / Never shuffle time series into folds.

## استفاده / Usage

```python
from ml_statistics_cookbook_fa.recipes.cv_leakage import kfold_indices
folds = kfold_indices(n=100, n_splits=5, seed=42)  # [(train_idx, test_idx), ...]
```

## خروجی دمو (واقعی، بذر ۴۲) / Demo output (real, seed 42)

این خروجی با اجرای واقعی `demo(seed=42)` تولید شده و با هر اجرا دقیقاً بازتولید می‌شود؛ داده‌ها مصنوعی و برچسب‌خورده‌اند.
Produced by actually running `demo(seed=42)`; exactly reproducible. Demo data is synthetic and labelled as such.

```json
{
  "data": "SYNTHETIC pure noise: n=60, 200 features, random labels, seed=42",
  "true_accuracy": 0.5,
  "leaky_cv_accuracy": 0.6333,
  "honest_cv_accuracy": 0.4,
  "note_fa": "هیچ سیگنالی نیست؛ هر دقت بالاتر از ۰٫۵ در بازوی نشتی، ساختهٔ نشت است."
}
```

---

[⬆️ فهرست همهٔ دستورها / All recipes](../../README.md#دستورها--recipes) · ⬅️ [پیش‌بینی همدیس جداشده / Split conformal prediction](split-conformal.md) · [شاخص‌های عدم‌توازن کلاس / Class-imbalance metrics (PR-AUC, balanced accuracy, MCC)](class-imbalance-metrics.md) ➡️
