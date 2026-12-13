# 22. تقسیم طبقه‌ای آموزش/آزمون — Stratified train-test split

> دسته / Category: **اعتبارسنجی / Validation** · نامک / Slug: `stratified-split` ·
> کد / Code: [`src/ml_statistics_cookbook_fa/recipes/stratified_split.py`](../../src/ml_statistics_cookbook_fa/recipes/stratified_split.py) ·
> اجرا / Run: `atillai-cookbook run stratified-split`

## توضیح / Explanation

تقسیم تصادفی ساده می‌تواند شیوع کلاس را در آزمون جابه‌جا کند و ارزیابی را اریب کند؛ تقسیم طبقه‌ای نسبت هر کلاس را در هر دو بخش حفظ می‌کند. برای کلاس نادر، این تفاوت بین «آزمون معتبر» و «شانس» است.

**EN:** A plain random split can shift class prevalence in the test set and bias evaluation; stratification preserves each class ratio in both parts. For rare classes this is the difference between a valid test and luck.

## چه وقت استفاده کنیم؟ / When to use

- 🇮🇷 هر تقسیم آموزش/آزمون با کلاس نامتوازن یا نمونهٔ کم.
- 🇬🇧 Every train/test split with imbalanced classes or small samples.

## دام‌ها / Pitfalls

- طبقه‌بندی روی برچسب است؛ گروه/زمان را جداگانه مدیریت کنید. / Stratify on the label; handle groups/time separately.
- کلاس با نمونهٔ خیلی کم در آزمون نماینده ندارد؛ حداقل شمارش را چک کنید. / Tiny classes may vanish from test; check counts.
- بذر را ثابت کنید تا تقسیم بازتولیدپذیر باشد. / Fix the seed for a reproducible split.

## استفاده / Usage

```python
from ml_statistics_cookbook_fa.recipes.stratified_split import stratified_train_test_split
train_idx, test_idx = stratified_train_test_split(y, test_size=0.25, seed=42)
```

## خروجی دمو (واقعی، بذر ۴۲) / Demo output (real, seed 42)

این خروجی با اجرای واقعی `demo(seed=42)` تولید شده و با هر اجرا دقیقاً بازتولید می‌شود؛ داده‌ها مصنوعی و برچسب‌خورده‌اند.
Produced by actually running `demo(seed=42)`; exactly reproducible. Demo data is synthetic and labelled as such.

```json
{
  "data": "SYNTHETIC n=1000, ~10% positives, seed=42",
  "overall_positive_share": 0.09,
  "stratified_test_share": 0.088,
  "stratified_train_share": 0.0907,
  "plain_random_test_share": 0.124,
  "test_counts": {
    "0": {
      "n": 228,
      "share": 0.912
    },
    "1": {
      "n": 22,
      "share": 0.088
    }
  }
}
```

---

[⬆️ فهرست همهٔ دستورها / All recipes](../../README.md#دستورها--recipes) · ⬅️ [آزمون ترتیبی و تورم آلفا با نگاه مکرر / Sequential testing / peeking alpha inflation](sequential-peeking.md) · [دام‌های مقیاس‌بندی ویژگی / Feature scaling pitfalls](feature-scaling-pitfalls.md) ➡️
