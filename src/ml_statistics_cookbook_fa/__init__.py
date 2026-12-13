"""ML & Statistics Cookbook — کتاب آشپزی یادگیری ماشین و آمار.

FA: ۲۸ دستور آزموده‌شدهٔ آمار و یادگیری ماشین، فقط با کتابخانهٔ استاندارد
پایتون و بدون هیچ وابستگی؛ فارسی‌محور، از آتیلا (atillai.ir).
EN: 28 tested statistics / ML recipes in pure standard-library Python
(>= 3.10), zero dependencies, Persian-first, by AtillAI
(https://atillai.ir). Educational sample code: every demo is seeded
and every number in the docs was produced by actually running it.
"""

from .registry import RECIPES, Recipe, get_recipe, run_demo

__version__ = "0.1.0"

__all__ = ["__version__", "RECIPES", "Recipe", "get_recipe", "run_demo"]
