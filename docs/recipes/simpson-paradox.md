# 24. همبستگی، علیت و پارادوکس سیمپسون — Correlation vs causation (Simpson paradox)

> دسته / Category: **علیت / Causality** · نامک / Slug: `simpson-paradox` ·
> کد / Code: [`src/ml_statistics_cookbook_fa/recipes/simpson_paradox.py`](../../src/ml_statistics_cookbook_fa/recipes/simpson_paradox.py) ·
> اجرا / Run: `atillai-cookbook run simpson-paradox`

## توضیح / Explanation

در دادهٔ کلاسیک سنگ کلیه، درمان A در هر دو زیرگروه (سنگ کوچک و بزرگ) بهتر است، اما در مجموع بدتر دیده می‌شود؛ چون موارد سخت‌تر بیشتر به A رسیده‌اند. تجمیع بدون توجه به مخدوش‌گر، نتیجه را وارونه می‌کند — همبستگی تجمیعی، اثر علّی نیست.

**EN:** In the classic kidney-stone data, treatment A beats B in both subgroups (small and large stones) yet looks worse overall, because harder cases went to A. Aggregating over a confounder reverses the conclusion — pooled correlation is not a causal effect.

## چه وقت استفاده کنیم؟ / When to use

- 🇮🇷 مقایسهٔ گروه‌ها با ترکیب متفاوت، داشبوردهای تجمیعی، هر ادعای «اثر» از دادهٔ مشاهده‌ای.
- 🇬🇧 Comparing groups with different mixes, aggregate dashboards, any causal claim from observational data.

## دام‌ها / Pitfalls

- همیشه نرخ‌ها را به‌تفکیک زیرگروه‌های مهم هم ببینید. / Always inspect rates within key subgroups.
- تنظیم برای مخدوش‌گر با تنظیم برای میانجی/برخوردگر فرق دارد. / Adjusting for a confounder differs from a mediator/collider.
- تصادفی‌سازی، مخدوش‌گری را از ریشه حذف می‌کند. / Randomisation removes confounding by design.

## استفاده / Usage

```python
from ml_statistics_cookbook_fa.recipes.simpson_paradox import simpson_table, pooled_vs_within
print(pooled_vs_within(simpson_table()))
```

## خروجی دمو (واقعی، بذر ۴۲) / Demo output (real, seed 42)

این خروجی با اجرای واقعی `demo(seed=42)` تولید شده و با هر اجرا دقیقاً بازتولید می‌شود؛ داده‌ها مصنوعی و برچسب‌خورده‌اند.
Produced by actually running `demo(seed=42)`; exactly reproducible. Demo data is synthetic and labelled as such.

```json
{
  "data": "Classic kidney-stone table (Charig et al. 1986), counts in module",
  "within_subgroups": {
    "small_stones": {
      "A": 0.931,
      "B": 0.8667,
      "better": "A"
    },
    "large_stones": {
      "A": 0.73,
      "B": 0.6875,
      "better": "A"
    }
  },
  "pooled": {
    "A": 0.78,
    "B": 0.8257,
    "better": "B"
  },
  "paradox_present": true,
  "note_fa": "A موارد سخت‌تر (سنگ بزرگ) بیشتری گرفته؛ تجمیع، این را پنهان می‌کند."
}
```

---

[⬆️ فهرست همهٔ دستورها / All recipes](../../README.md#دستورها--recipes) · ⬅️ [دام‌های مقیاس‌بندی ویژگی / Feature scaling pitfalls](feature-scaling-pitfalls.md) · [بقای کاپلان–مایر / Survival analysis: Kaplan-Meier](kaplan-meier.md) ➡️
