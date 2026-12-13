# 15. راهزنان چنددسته و پشیمانی — Multi-armed bandits & regret

> دسته / Category: **یادگیری تقویتی / Bandits & RL** · نامک / Slug: `bandits-regret` ·
> کد / Code: [`src/ml_statistics_cookbook_fa/recipes/bandits_regret.py`](../../src/ml_statistics_cookbook_fa/recipes/bandits_regret.py) ·
> اجرا / Run: `atillai-cookbook run bandits-regret`

## توضیح / Explanation

راهزن چنددسته تعادل اکتشاف/بهره‌برداری را حل می‌کند: کدام نسخه/آگهی/قیمت را نشان دهیم تا هم یاد بگیریم هم سود ببریم؟ پشیمانی (regret) فاصلهٔ سود ما از بهترین بازوی ثابت است. این دستور epsilon-greedy و UCB1 را با خط پایهٔ تصادفی مقایسه می‌کند.

**EN:** Bandits solve explore/exploit: which variant/ad/price to show so we learn while earning? Regret is the gap to always playing the best arm. This recipe compares epsilon-greedy and UCB1 against random.

## چه وقت استفاده کنیم؟ / When to use

- 🇮🇷 تصمیم‌های تکرارشونده با بازخورد سریع: رتبه‌بندی، پیشنهاد، قیمت‌گذاری، تخصیص ترافیک.
- 🇬🇧 Repeated decisions with fast feedback: ranking, recommendation, pricing, traffic allocation.

## دام‌ها / Pitfalls

- پاداش تأخیری/ناقص، برآورد بازوها را اریب می‌کند. / Delayed or censored rewards bias arm estimates.
- محیط نایستا (drift) به فراموشی/پنجرهٔ لغزان نیاز دارد. / Non-stationary rewards need discounting or sliding windows.
- UCB در محیط‌های امن خوب است، ولی اکتشافش می‌تواند پرهزینه باشد. / UCB exploration can be expensive in risky settings.

## استفاده / Usage

```python
from ml_statistics_cookbook_fa.recipes.bandits_regret import run_bandit
print(run_bandit([0.10, 0.12, 0.08], policy='ucb1', horizon=5000, seed=42))
```

## خروجی دمو (واقعی، بذر ۴۲) / Demo output (real, seed 42)

این خروجی با اجرای واقعی `demo(seed=42)` تولید شده و با هر اجرا دقیقاً بازتولید می‌شود؛ داده‌ها مصنوعی و برچسب‌خورده‌اند.
Produced by actually running `demo(seed=42)`; exactly reproducible. Demo data is synthetic and labelled as such.

```json
{
  "data": "SYNTHETIC Bernoulli arms [0.10, 0.12, 0.08, 0.09], seed=42",
  "results": {
    "random": {
      "total_reward": 479.0,
      "cumulative_regret": 113.2,
      "pulls": [
        1246,
        1224,
        1235,
        1295
      ]
    },
    "epsilon_greedy": {
      "total_reward": 530.0,
      "cumulative_regret": 41.1,
      "pulls": [
        247,
        3741,
        579,
        433
      ]
    },
    "ucb1": {
      "total_reward": 505.0,
      "cumulative_regret": 83.8,
      "pulls": [
        1163,
        2072,
        759,
        1006
      ]
    }
  },
  "note_fa": "UCB معمولاً کمترین پشیمانی را دارد؛ تصادفی سقف پشیمانی است."
}
```

---

[⬆️ فهرست همهٔ دستورها / All recipes](../../README.md#دستورها--recipes) · ⬅️ [تشخیص رانش با آزمون KS / Drift detection with the KS test](drift-ks-test.md) · [ROC و AUC از صفر / ROC / AUC from scratch](roc-auc-scratch.md) ➡️
