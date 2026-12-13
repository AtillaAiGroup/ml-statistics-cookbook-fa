# 20. آزمون A/B بیزی — Bayesian A/B (Beta posterior)

> دسته / Category: **آزمایش / Experimentation** · نامک / Slug: `bayesian-ab` ·
> کد / Code: [`src/ml_statistics_cookbook_fa/recipes/bayesian_ab.py`](../../src/ml_statistics_cookbook_fa/recipes/bayesian_ab.py) ·
> اجرا / Run: `atillai-cookbook run bayesian-ab`

## توضیح / Explanation

به‌جای p و «معنادار/نامعنادار»، پسین بتا مستقیم جواب سؤال مدیر را می‌دهد: احتمال اینکه B بهتر از A باشد چقدر است و uplift محتمل چقدر؟ با پیشین یکنواخت، پسین هر بازو Beta(موفقیت+۱، شکست+۱) است و احتمال برتری با انتگرال‌گیری عددی دقیق حساب می‌شود.

**EN:** Instead of a p-value and a significant/not verdict, the Beta posterior answers the manager's question directly: P(B beats A) and the plausible uplift. With a uniform prior each arm is Beta(successes+1, failures+1); P(B>A) is computed by exact numerical integration.

## چه وقت استفاده کنیم؟ / When to use

- 🇮🇷 گزارش آزمایش به ذی‌نفعان، تصمیم ادامه/توقف با آستانهٔ احتمال مشخص.
- 🇬🇧 Reporting experiments to stakeholders; ship/stop decisions with an explicit probability threshold.

## دام‌ها / Pitfalls

- پیشین را اعلام کنید؛ با دادهٔ کم، پیشین مهم است. / Declare the prior; it matters at small n.
- احتمال برتری بالا با uplift ناچیز هم ممکن است؛ هر دو را ببینید. / High P(B>A) can hide a trivial uplift; report both.
- نگاه مکرر در چارچوب بیزی هم نیازمند قاعدهٔ توقف ازپیش‌تعیین‌شده است. / Repeated peeking still needs a pre-set stopping rule.

## استفاده / Usage

```python
from ml_statistics_cookbook_fa.recipes.bayesian_ab import bayesian_ab
print(bayesian_ab(a_success=120, a_n=1000, b_success=145, b_n=1000))
```

## خروجی دمو (واقعی، بذر ۴۲) / Demo output (real, seed 42)

این خروجی با اجرای واقعی `demo(seed=42)` تولید شده و با هر اجرا دقیقاً بازتولید می‌شود؛ داده‌ها مصنوعی و برچسب‌خورده‌اند.
Produced by actually running `demo(seed=42)`; exactly reproducible. Demo data is synthetic and labelled as such.

```json
{
  "data": "A 120/1000 vs B 145/1000, uniform Beta(1,1) prior",
  "arm_a": {
    "rate": 0.12,
    "posterior_mean": 0.1208,
    "ci_95": [
      0.1013,
      0.1416
    ]
  },
  "arm_b": {
    "rate": 0.145,
    "posterior_mean": 0.1457,
    "ci_95": [
      0.1246,
      0.1682
    ]
  },
  "prob_b_beats_a": 0.9502,
  "note_fa": "احتمال برتری را کنار اندازهٔ uplift بخوانید، نه به‌تنهایی."
}
```

---

[⬆️ فهرست همهٔ دستورها / All recipes](../../README.md#دستورها--recipes) · ⬅️ [تصحیح آزمون‌های چندگانه / Multiple-testing correction (Bonferroni/Holm/BH-FDR)](multiple-testing.md) · [آزمون ترتیبی و تورم آلفا با نگاه مکرر / Sequential testing / peeking alpha inflation](sequential-peeking.md) ➡️
