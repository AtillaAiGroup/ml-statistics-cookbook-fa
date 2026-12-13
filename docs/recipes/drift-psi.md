# 13. تشخیص رانش با PSI — Drift detection with PSI

> دسته / Category: **رانش / Drift & monitoring** · نامک / Slug: `drift-psi` ·
> کد / Code: [`src/ml_statistics_cookbook_fa/recipes/drift_psi.py`](../../src/ml_statistics_cookbook_fa/recipes/drift_psi.py) ·
> اجرا / Run: `atillai-cookbook run drift-psi`

## توضیح / Explanation

PSI فاصلهٔ توزیع یک ویژگی (یا امتیاز مدل) بین دورهٔ مرجع و دورهٔ جاری را در یک عدد خلاصه می‌کند. قرارداد رایج صنعت: زیر ۰٫۱ پایدار، ۰٫۱ تا ۰٫۲۵ زیر نظر، بالای ۰٫۲۵ رانش جدی. ساده و قابل‌توضیح برای تیم‌های غیرفنی است.

**EN:** PSI summarises the distribution shift of a feature (or model score) between a reference and current window in one number. Industry convention: <0.1 stable, 0.1-0.25 watch, >0.25 serious drift. Simple and explainable to non-technical teams.

## چه وقت استفاده کنیم؟ / When to use

- 🇮🇷 پایش تولید: ورودی‌ها و امتیاز مدل را هفتگی با مرجع مقایسه کنید.
- 🇬🇧 Production monitoring: compare inputs and model scores weekly against a reference.

## دام‌ها / Pitfalls

- آستانه‌های ۰٫۱/۰٫۲۵ قراردادند، نه قانون آماری؛ با دادهٔ خودتان کالیبره کنید. / The 0.1/0.25 cutoffs are conventions, not laws.
- PSI جهت رانش را نمی‌گوید؛ میانگین/چندک‌ها را کنارش ببینید. / PSI hides direction; inspect means/quantiles too.
- بازه‌بندی بر اساس مرجع ثابت بماند، وگرنه مقایسه بی‌معناست. / Keep bins fixed from the reference window.

## استفاده / Usage

```python
from ml_statistics_cookbook_fa.recipes.drift_psi import population_stability_index
print(population_stability_index(reference_scores, current_scores))
```

## خروجی دمو (واقعی، بذر ۴۲) / Demo output (real, seed 42)

این خروجی با اجرای واقعی `demo(seed=42)` تولید شده و با هر اجرا دقیقاً بازتولید می‌شود؛ داده‌ها مصنوعی و برچسب‌خورده‌اند.
Produced by actually running `demo(seed=42)`; exactly reproducible. Demo data is synthetic and labelled as such.

```json
{
  "data": "SYNTHETIC reference N(0,1) n=5000, seed=42",
  "psi": {
    "stable_same_distribution": {
      "psi": 0.0032,
      "verdict": "stable / پایدار"
    },
    "mean_shift_+0.5sd": {
      "psi": 0.2608,
      "verdict": "drift / رانش جدی"
    },
    "mean_shift_+1.0sd": {
      "psi": 0.9204,
      "verdict": "drift / رانش جدی"
    },
    "variance_x2": {
      "psi": 0.1473,
      "verdict": "watch / زیر نظر"
    }
  }
}
```

---

[⬆️ فهرست همهٔ دستورها / All recipes](../../README.md#دستورها--recipes) · ⬅️ [اهمیت جایگشتی ویژگی / Permutation importance (SHAP-like, model-agnostic)](permutation-importance.md) · [تشخیص رانش با آزمون KS / Drift detection with the KS test](drift-ks-test.md) ➡️
