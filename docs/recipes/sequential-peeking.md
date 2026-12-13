# 21. آزمون ترتیبی و تورم آلفا با نگاه مکرر — Sequential testing / peeking alpha inflation

> دسته / Category: **آزمایش / Experimentation** · نامک / Slug: `sequential-peeking` ·
> کد / Code: [`src/ml_statistics_cookbook_fa/recipes/sequential_peeking.py`](../../src/ml_statistics_cookbook_fa/recipes/sequential_peeking.py) ·
> اجرا / Run: `atillai-cookbook run sequential-peeking`

## توضیح / Explanation

اگر حین آزمایش A/B هر روز p را نگاه کنید و به‌محض معناداری متوقف شوید، خطای نوع اول از ۵٪ اسمی به‌مراتب بالاتر می‌رود؛ این دمو با شبیه‌سازی زیر فرض صفر، اندازهٔ واقعی تورم را نشان می‌دهد. راه‌حل: حجم نمونهٔ ثابت، یا مرزهای ترتیبی (alpha spending) از پیش تعیین‌شده.

**EN:** Checking the p-value daily and stopping at the first significance inflates type-I error far beyond the nominal 5%; this simulation under the null measures the real inflation. Fix: fixed sample size, or pre-specified alpha-spending boundaries.

## چه وقت استفاده کنیم؟ / When to use

- 🇮🇷 هر آزمایش A/B زنده که داشبوردش روزانه دیده می‌شود (یعنی تقریباً همه).
- 🇬🇧 Any live A/B test whose dashboard is watched daily (i.e. almost all of them).

## دام‌ها / Pitfalls

- «فقط نگاه می‌کنم، تصمیم نمی‌گیرم» هم اگر توقف را جلو بیندازد تورم می‌سازد. / Peeking that can trigger stopping inflates alpha.
- مرز Pocock ثابت است؛ O'Brien-Fleming اول سخت‌گیر و آخر آسان است. / Pocock is constant; O'Brien-Fleming is strict early, lenient late.
- تورم با تعداد نگاه‌ها رشد می‌کند، نه با حجم نمونه. / Inflation grows with the number of looks.

## استفاده / Usage

```python
from ml_statistics_cookbook_fa.recipes.sequential_peeking import simulate_peeking
print(simulate_peeking(n_looks=10, n_sims=2000, seed=42))
```

## خروجی دمو (واقعی، بذر ۴۲) / Demo output (real, seed 42)

این خروجی با اجرای واقعی `demo(seed=42)` تولید شده و با هر اجرا دقیقاً بازتولید می‌شود؛ داده‌ها مصنوعی و برچسب‌خورده‌اند.
Produced by actually running `demo(seed=42)`; exactly reproducible. Demo data is synthetic and labelled as such.

```json
{
  "data": "SYNTHETIC null A/B, both arms 10%, seed=42",
  "n_looks": 10,
  "alpha_nominal": 0.05,
  "false_positive_final_look_only": 0.0545,
  "false_positive_naive_peeking": 0.1995,
  "false_positive_pocock_boundary": 0.052,
  "note_fa": "نگاه مکرر بدون مرز ترتیبی، خطای ۵٪ را چند برابر می‌کند."
}
```

---

[⬆️ فهرست همهٔ دستورها / All recipes](../../README.md#دستورها--recipes) · ⬅️ [آزمون A/B بیزی / Bayesian A/B (Beta posterior)](bayesian-ab.md) · [تقسیم طبقه‌ای آموزش/آزمون / Stratified train-test split](stratified-split.md) ➡️
