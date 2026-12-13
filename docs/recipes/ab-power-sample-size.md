# 3. توان و حجم نمونهٔ آزمون A/B — A/B test power & sample size

> دسته / Category: **آزمایش / Experimentation** · نامک / Slug: `ab-power-sample-size` ·
> کد / Code: [`src/ml_statistics_cookbook_fa/recipes/ab_power.py`](../../src/ml_statistics_cookbook_fa/recipes/ab_power.py) ·
> اجرا / Run: `atillai-cookbook run ab-power-sample-size`

## توضیح / Explanation

قبل از شروع آزمایش باید بدانید برای دیدن یک اثرِ مشخص، چند کاربر لازم است؛ وگرنه آزمایش یا بی‌نتیجه می‌ماند یا هفته‌ها طول می‌کشد. این دستور حجم نمونه، توانِ حجمِ موجود، و حداقل اثر قابل‌تشخیص (MDE) را برای نرخ تبدیل محاسبه می‌کند.

**EN:** Before launching, know how many users are needed to detect a given effect — otherwise the test is inconclusive or runs forever. Computes sample size, power at a given n, and minimum detectable effect (MDE) for conversion rates.

## چه وقت استفاده کنیم؟ / When to use

- 🇮🇷 طراحی هر آزمون A/B با پیامد دودویی (تبدیل، کلیک، خرید).
- 🇬🇧 Designing any A/B test with a binary outcome (conversion, click, purchase).

## دام‌ها / Pitfalls

- MDE را از اثر تجاری معنادار بگیرید، نه از آرزو. / Set the MDE from business relevance, not hope.
- حجم نمونه برای هر بازو است، نه کل آزمایش. / n is per arm, not total.
- نگاه‌کردن مکرر به p حین آزمایش خطای نوع اول را باد می‌کند (دستور sequential-peeking). / Peeking inflates type-I error (see sequential-peeking).

## استفاده / Usage

```python
from ml_statistics_cookbook_fa.recipes.ab_power import sample_size_two_proportions
print(sample_size_two_proportions(0.10, 0.12))  # per arm, 80% power
```

## خروجی دمو (واقعی، بذر ۴۲) / Demo output (real, seed 42)

این خروجی با اجرای واقعی `demo(seed=42)` تولید شده و با هر اجرا دقیقاً بازتولید می‌شود؛ داده‌ها مصنوعی و برچسب‌خورده‌اند.
Produced by actually running `demo(seed=42)`; exactly reproducible. Demo data is synthetic and labelled as such.

```json
{
  "baseline": 0.1,
  "target": 0.12,
  "alpha": 0.05,
  "power_target": 0.8,
  "n_per_arm": 3841,
  "n_total": 7682,
  "power_at_n_2000_per_arm": 0.5245,
  "mde_at_n_2000_per_arm_pp": 2.816,
  "note_fa": "اثر کوچک‌تر، نمونهٔ بسیار بزرگ‌تر می‌خواهد (مربع معکوس)."
}
```

---

[⬆️ فهرست همهٔ دستورها / All recipes](../../README.md#دستورها--recipes) · ⬅️ [آزمون جایگشت / Permutation test](permutation-test.md) · [کالیبراسیون و ECE / Calibration & Expected Calibration Error](calibration-ece.md) ➡️
