# 27. k-means از صفر — k-means from scratch

> دسته / Category: **مدل‌ها / Models from scratch** · نامک / Slug: `kmeans-scratch` ·
> کد / Code: [`src/ml_statistics_cookbook_fa/recipes/kmeans_scratch.py`](../../src/ml_statistics_cookbook_fa/recipes/kmeans_scratch.py) ·
> اجرا / Run: `atillai-cookbook run kmeans-scratch`

## توضیح / Explanation

k-means با مقداردهی k-means++ و تکرار انتساب/به‌روزرسانی، داده را به k خوشهٔ کروی تقسیم می‌کند و اینرسی (مجموع مربع فاصله‌ها) در هر تکرار کم می‌شود. این دستور هر دو گام و تاریخچهٔ اینرسی را شفاف پیاده می‌کند.

**EN:** k-means with k-means++ seeding alternates assignment and centroid updates, partitioning data into k spherical clusters while inertia (within-cluster sum of squares) decreases every iteration. Both steps and the inertia history are explicit here.

## چه وقت استفاده کنیم؟ / When to use

- 🇮🇷 بخش‌بندی مشتری، فشرده‌سازی، کشف ساختار اولیهٔ دادهٔ بدون برچسب.
- 🇬🇧 Customer segmentation, compression, first-pass structure discovery on unlabelled data.

## دام‌ها / Pitfalls

- به مقیاس حساس است؛ اول استاندارد کنید. / Scale-sensitive; standardise first.
- خوشه‌های غیرکروی/چگالی متفاوت را خراب می‌کند. / Fails on non-spherical or varying-density clusters.
- k و بذر را با چند اجرای مختلف و اینرسی/سیلوئت انتخاب کنید. / Choose k and seed via multiple restarts.

## استفاده / Usage

```python
from ml_statistics_cookbook_fa.recipes.kmeans_scratch import kmeans
res = kmeans(X, k=3, seed=42)  # labels, centroids, inertia_history
```

## خروجی دمو (واقعی، بذر ۴۲) / Demo output (real, seed 42)

این خروجی با اجرای واقعی `demo(seed=42)` تولید شده و با هر اجرا دقیقاً بازتولید می‌شود؛ داده‌ها مصنوعی و برچسب‌خورده‌اند.
Produced by actually running `demo(seed=42)`; exactly reproducible. Demo data is synthetic and labelled as such.

```json
{
  "data": "SYNTHETIC 3 blobs x100 points, seed=42",
  "cluster_sizes": [
    100,
    100,
    100
  ],
  "centroids": [
    [
      0.12,
      0.07
    ],
    [
      -0.04,
      6.98
    ],
    [
      6.07,
      6.0
    ]
  ],
  "inertia_first_iter": 4087.7,
  "inertia_final": 384.1,
  "n_iter": 4,
  "purity_vs_truth": 1.0
}
```

---

[⬆️ فهرست همهٔ دستورها / All recipes](../../README.md#دستورها--recipes) · ⬅️ [رگرسیون لجستیک از صفر / Logistic regression from scratch](logistic-regression-scratch.md) · [بهینه‌سازی آستانه با هزینه / Decision threshold cost optimization](threshold-cost-optimization.md) ➡️
