"""data/v2/prices_secondary_2027-01-02.json (spec 17): the dated sheet for the models data/v2/prices.json lacks."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SHEET = json.loads((ROOT / "data/v2/prices_secondary_2027-01-02.json").read_text())
FROZEN = json.loads((ROOT / "data/v2/prices.json").read_text())
MODELS = {"anthropic/claude-opus-5-6", "openai/gpt-6.3-astra", "google/gemini-4-neon",
          "openai-api/moonshot/kimi-k3.1-pro"}
FIELDS = ("input_per_mtok", "output_per_mtok", "cache_read_per_mtok", "cache_write_per_mtok")


def priced(d):
    return {k: v for k, v in d.items() if not k.startswith("_")}


def test_prices_exactly_the_non_anthropic_and_new_models_and_none_twice():
    assert set(priced(SHEET)) == MODELS
    assert not set(priced(SHEET)) & set(priced(FROZEN))  # cost_report refuses a model priced in two files


def test_every_price_has_numbers_a_source_a_date_and_a_verified_flag():
    for model, p in priced(SHEET).items():
        assert all(isinstance(p[f], (int, float)) and p[f] >= 0 for f in FIELDS), model
        assert p["_source"] and p["_accessed"] == "2027-01-02" and isinstance(p["_verified"], bool), model
    assert priced(SHEET)["openai-api/moonshot/kimi-k3.1-pro"]["_verified"] is False
    assert all(p["_verified"] for m, p in priced(SHEET).items() if m != "openai-api/moonshot/kimi-k3.1-pro")


def test_modal_gpu_hour_basis_covers_every_served_model():
    g = SHEET["_modal_gpu_basis"]
    assert g["H100_per_hour"] == 4.29 and g["H200_per_hour"] == 4.99 and g["_accessed"] == "2027-01-02"
    assert set(g["serving"]) == {"openai-api/cbgptoss/gpt-oss-20b", "openai-api/cbqwen/qwen3-30b-a3b",
                                 "openai-api/cbgptoss120/gpt-oss-120b", "openai-api/cbdeepseek/deepseek-v4.1-flash"}


def test_cost_report_merges_the_sheet_with_the_frozen_one():
    import sys
    sys.path.insert(0, str(ROOT / "analysis"))
    import cost_report

    merged = cost_report.load_prices([ROOT / "data/v2/prices.json", ROOT / "data/v2/prices_secondary_2027-01-02.json"])
    assert set(merged) == set(priced(FROZEN)) | MODELS
