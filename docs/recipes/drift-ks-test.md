# 14. تشخیص رانش با آزمون KS — Drift detection with the KS test

> دسته / Category: **رانش / Drift & monitoring** · نامک / Slug: `drift-ks-test` ·
> کد / Code: [`src/ml_statistics_cookbook_fa/recipes/drift_ks.py`](../../src/ml_statistics_cookbook_fa/recipes/drift_ks.py) ·
> اجرا / Run: `atillai-cookbook run drift-ks-test`

## توضیح / Explanation

آزمون کولموگروف–اسمیرنوف دو‌نمونه‌ای، بیشترین فاصلهٔ عمودی بین دو تابع توزیع تجربی (آمارهٔ D) را می‌سنجد و برایش p می‌دهد. مکمل PSI است: D اندازهٔ اثر است و p معناداری؛ با نمونهٔ بزرگ، p همیشه کوچک می‌شود، پس D را جدی‌تر بگیرید.

**EN:** The two-sample Kolmogorov-Smirnov test measures the largest vertical gap D between two empirical CDFs, with a p-value. It complements PSI: D is the effect size, p the significance — with huge samples p is always tiny, so trust D more.

## چه وقت استفاده کنیم؟ / When to use

- 🇮🇷 مقایسهٔ توزیع ویژگی/امتیاز بین دو دوره، با نیاز به آزمون آماری رسمی.
- 🇬🇧 Comparing a feature/score distribution across two windows when a formal test is needed.

## دام‌ها / Pitfalls

- با n بزرگ، رانش بی‌اهمیت هم p کوچک می‌گیرد؛ D را گزارش کنید. / Huge n makes trivial drift 'significant'; report D.
- KS به مرکز توزیع حساس‌تر از دم‌هاست. / KS is most sensitive near the centre, less in the tails.
- برای ده‌ها ویژگی، تصحیح چندگانه لازم است. / Monitoring many features needs multiple-testing correction.

## استفاده / Usage

```python
from ml_statistics_cookbook_fa.recipes.drift_ks import ks_2sample
print(ks_2sample(reference, current))  # {'D': ..., 'p_value': ...}
```

## خروجی دمو (واقعی، بذر ۴۲) / Demo output (real, seed 42)

این خروجی با اجرای واقعی `demo(seed=42)` تولید شده و با هر اجرا دقیقاً بازتولید می‌شود؛ داده‌ها مصنوعی و برچسب‌خورده‌اند.
Produced by actually running `demo(seed=42)`; exactly reproducible. Demo data is synthetic and labelled as such.

```json
{
  "data": "SYNTHETIC reference N(0,1) n=1000, seed=42",
  "stable_window": {
    "D": 0.022,
    "p_value": 0.967244
  },
  "shifted_+0.4sd_window": {
    "D": 0.19,
    "p_value": 0.0
  },
  "note_fa": "D اندازهٔ رانش است؛ p فقط معناداری را می‌گوید."
}
```

---

[⬆️ فهرست همهٔ دستورها / All recipes](../../README.md#دستورها--recipes) · ⬅️ [تشخیص رانش با PSI / Drift detection with PSI](drift-psi.md) · [راهزنان چنددسته و پشیمانی / Multi-armed bandits & regret](bandits-regret.md) ➡️
