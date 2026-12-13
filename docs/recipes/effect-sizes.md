# 18. اندازهٔ اثر: کوهن d و دلتای کلیف — Effect sizes (Cohen d, Cliff delta)

> دسته / Category: **آزمون فرض / Hypothesis testing** · نامک / Slug: `effect-sizes` ·
> کد / Code: [`src/ml_statistics_cookbook_fa/recipes/effect_sizes.py`](../../src/ml_statistics_cookbook_fa/recipes/effect_sizes.py) ·
> اجرا / Run: `atillai-cookbook run effect-sizes`

## توضیح / Explanation

مقدار p فقط می‌گوید «اثری هست یا نه»؛ اندازهٔ اثر می‌گوید «چقدر». d کوهن اختلاف میانگین را در واحد انحراف معیار بیان می‌کند و دلتای کلیف احتمال برتری یک مشاهدهٔ تصادفی از گروه دیگر را — مقاوم به چولگی و دادهٔ پرت.

**EN:** A p-value only says whether an effect exists; effect size says how much. Cohen's d expresses the mean difference in SD units; Cliff's delta is the probability a random draw from one group beats the other — robust to skew and outliers.

## چه وقت استفاده کنیم؟ / When to use

- 🇮🇷 همراه هر آزمون معناداری، برای قضاوت اهمیت عملی و برنامه‌ریزی مطالعهٔ بعدی.
- 🇬🇧 Alongside every significance test, to judge practical importance and plan follow-ups.

## دام‌ها / Pitfalls

- آستانه‌های ۰٫۲/۰٫۵/۰٫۸ کوهن قراردادند؛ زمینه مهم‌تر است. / Cohen's 0.2/0.5/0.8 are conventions; context rules.
- d به واریانس حساس است؛ با چولگی شدید کلیف را هم گزارش کنید. / d is variance-sensitive; add Cliff under skew.
- اندازهٔ اثر بدون فاصلهٔ اطمینان ناقص است. / Report a CI with the effect size.

## استفاده / Usage

```python
from ml_statistics_cookbook_fa.recipes.effect_sizes import cohens_d, cliffs_delta
print(cohens_d(treatment, control), cliffs_delta(treatment, control))
```

## خروجی دمو (واقعی، بذر ۴۲) / Demo output (real, seed 42)

این خروجی با اجرای واقعی `demo(seed=42)` تولید شده و با هر اجرا دقیقاً بازتولید می‌شود؛ داده‌ها مصنوعی و برچسب‌خورده‌اند.
Produced by actually running `demo(seed=42)`; exactly reproducible. Demo data is synthetic and labelled as such.

```json
{
  "data": "SYNTHETIC log-normal n=60+60, seed=42",
  "mean_control": 22.05,
  "mean_treatment": 33.6,
  "cohens_d": 0.8567,
  "hedges_g": 0.8513,
  "cliffs_delta": 0.4539,
  "note_fa": "دلتای کلیف یعنی احتمال برتری مشاهدهٔ درمان بر کنترل منهای برعکس."
}
```

---

[⬆️ فهرست همهٔ دستورها / All recipes](../../README.md#دستورها--recipes) · ⬅️ [ماتریس درهم‌ریختگی و فاصلهٔ ویلسون / Confusion-matrix metrics + Wilson CI](confusion-wilson.md) · [تصحیح آزمون‌های چندگانه / Multiple-testing correction (Bonferroni/Holm/BH-FDR)](multiple-testing.md) ➡️
