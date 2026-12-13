# 19. تصحیح آزمون‌های چندگانه — Multiple-testing correction (Bonferroni/Holm/BH-FDR)

> دسته / Category: **آزمون فرض / Hypothesis testing** · نامک / Slug: `multiple-testing` ·
> کد / Code: [`src/ml_statistics_cookbook_fa/recipes/multiple_testing.py`](../../src/ml_statistics_cookbook_fa/recipes/multiple_testing.py) ·
> اجرا / Run: `atillai-cookbook run multiple-testing`

## توضیح / Explanation

بیست آزمون با آلفای ۰٫۰۵ یعنی به‌طور متوسط یک «کشف» کاذب. بونفرونی و هولم خطای خانوادگی (FWER) را کنترل می‌کنند و بنجامینی–هوخ‌برگ نرخ کشف کاذب (FDR) را؛ برای غربالگری‌های بزرگ، FDR توان بسیار بیشتری می‌دهد.

**EN:** Twenty tests at alpha 0.05 mean one false 'discovery' on average. Bonferroni and Holm control family-wise error (FWER); Benjamini-Hochberg controls the false discovery rate (FDR) with far more power for large screens.

## چه وقت استفاده کنیم؟ / When to use

- 🇮🇷 هرجا بیش از یک فرضیه روی همان داده آزموده می‌شود: ویژگی‌ها، زیرگروه‌ها، مدل‌ها.
- 🇬🇧 Whenever more than one hypothesis is tested on the same data: features, subgroups, models.

## دام‌ها / Pitfalls

- هولم همیشه حداقل به‌خوبی بونفرونی است؛ بونفرونی را کنار بگذارید. / Holm dominates Bonferroni; prefer Holm for FWER.
- FDR کنترل نرخ است، نه تضمین تک‌تک کشف‌ها. / FDR controls a rate, not each discovery.
- تعداد آزمون‌ها را صادقانه بشمارید؛ آزمون‌های پنهان تصحیح را بی‌اثر می‌کنند. / Count all tests run, including hidden ones.

## استفاده / Usage

```python
from ml_statistics_cookbook_fa.recipes.multiple_testing import holm, benjamini_hochberg
print(holm([0.01, 0.04, 0.03]))  # adjusted p-values, original order
```

## خروجی دمو (واقعی، بذر ۴۲) / Demo output (real, seed 42)

این خروجی با اجرای واقعی `demo(seed=42)` تولید شده و با هر اجرا دقیقاً بازتولید می‌شود؛ داده‌ها مصنوعی و برچسب‌خورده‌اند.
Produced by actually running `demo(seed=42)`; exactly reproducible. Demo data is synthetic and labelled as such.

```json
{
  "data": "SYNTHETIC 20 null p~U(0,1) + 3 signals, seed=42",
  "n_tests": 23,
  "rejections_at_0.05": {
    "uncorrected": 7,
    "bonferroni": 1,
    "holm": 1,
    "bh_fdr": 3
  },
  "signal_p_values": [
    0.0004,
    0.003,
    0.02
  ],
  "signal_holm_adjusted": [
    0.0092,
    0.066,
    0.4
  ],
  "signal_bh_q": [
    0.0092,
    0.0345,
    0.0979
  ]
}
```

---

[⬆️ فهرست همهٔ دستورها / All recipes](../../README.md#دستورها--recipes) · ⬅️ [اندازهٔ اثر: کوهن d و دلتای کلیف / Effect sizes (Cohen d, Cliff delta)](effect-sizes.md) · [آزمون A/B بیزی / Bayesian A/B (Beta posterior)](bayesian-ab.md) ➡️
