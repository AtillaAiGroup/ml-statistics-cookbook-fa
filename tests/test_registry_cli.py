"""Registry completeness + CLI list/run/run-all smoke tests."""

import pytest

from ml_statistics_cookbook_fa import RECIPES, get_recipe, run_demo
from ml_statistics_cookbook_fa.cli import main
from ml_statistics_cookbook_fa.registry import load_module


def test_registry_has_28_unique_recipes():
    assert len(RECIPES) == 28
    assert len({r.slug for r in RECIPES}) == 28
    assert all(r.title_fa and r.title_en and r.category for r in RECIPES)


def test_every_recipe_module_has_seeded_demo():
    for recipe in RECIPES:
        module = load_module(recipe)
        assert callable(module.demo), recipe.slug
        result = module.demo(seed=42)
        assert isinstance(result, dict) and result, recipe.slug
        assert module.demo(seed=42) == result  # reproducible


def test_get_recipe_unknown_slug():
    with pytest.raises(KeyError):
        get_recipe("no-such-recipe")


def test_cli_list(capsys):
    assert main(["list"]) == 0
    out = capsys.readouterr().out
    assert "bootstrap-ci" in out and "28 recipes" in out


def test_cli_run_one(capsys):
    assert main(["run", "simpson-paradox"]) == 0
    out = capsys.readouterr().out
    assert "paradox_present" in out and "true" in out


def test_cli_run_unknown_returns_2(capsys):
    assert main(["run", "nope"]) == 2
    assert "unknown recipe" in capsys.readouterr().err


def test_cli_run_all(capsys):
    assert main(["run-all"]) == 0
    out = capsys.readouterr().out
    assert "ran 28 recipe demos" in out
    for recipe in RECIPES:
        assert f"## {recipe.slug}" in out
