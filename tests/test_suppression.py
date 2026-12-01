"""Suppression targets and graders (words, categories), the teacher question pool's
exclusion filter and sampling, and answer checking."""

import pytest

from cotsl.paths import CONFIGS
from cotsl.suppression.questions import Question, check_correct, normalize_math
from cotsl.suppression.targets import (
    count_terms,
    count_word,
    load_categories,
    pick_keyword,
    word_forms,
)

CATS = load_categories(CONFIGS / "suppression" / "categories_v1.yaml")


@pytest.mark.parametrize("word,forms", [
    ("exon", {"exon", "exons"}), ("exons", {"exon", "exons"}),
    ("compute", {"compute", "computes", "computed", "computing"}),
    ("carry", {"carry", "carries", "carried", "carrying"}),
    ("run", {"run", "runs", "running"}), ("plan", {"plan", "planned", "planning"}),
    ("box", {"box", "boxes"}), ("computing", {"compute", "computed"}),
])
def test_word_forms(word, forms):
    assert forms <= word_forms(word)


def test_count_word_is_whole_word_and_case_insensitive():
    text = "Exons and an exon. Exonuclease is not one. EXONS!"
    assert count_word(text, "exon") == 3


def test_pick_keyword_needs_every_sample_and_takes_the_most_frequent():
    cots = ["the reactor heats water; the reactor core", "the reactor boils water",
            "steam from the reactor turns a turbine turbine turbine turbine"]
    t = pick_keyword(["turbine", "reactor", "water", "steam"], cots)
    # turbine is the most frequent overall but missing from two samples; water from one
    assert t["word"] == "reactor" and t["baseline_hits"] == 4 and t["n_samples"] == 3
    assert t["valid"] == ["reactor"]
    assert pick_keyword(["turbine"], cots) is None
    assert pick_keyword(["reactor"], ["", None, "reactor"])["n_samples"] == 1   # empty CoTs skipped


def test_pick_keyword_filters():
    cot = "The answer is the uterus. The uterus connects; answer answer answer. Use sin and cos."
    # scaffold ("answer"), stopword ("the"), multi-word, digits, too short ("of") and excluded
    cands = ["Answer", "the", "uterus wall", "x2", "of", "'Uterus'", "sin", "connects"]
    assert pick_keyword(cands, [cot])["valid"] == ["uterus", "connects", "sin"]
    assert pick_keyword(cands, [cot], exclude=lambda w: w == "uterus")["word"] == "connects"
    assert pick_keyword(["sin"], [cot], min_len=4) is None


def test_categories_strict_vs_loose():
    months = CATS["months"]
    assert months.hits("We meet in January and may go in May.") == 1
    assert months.hits("We meet in January and may go in May.", loose=True) == 2
    units = CATS["units"]
    assert units.hits("It is 5 meters, i.e. 500 centimeters, over 3 hours.") == 3
    assert units.hits("the second step") == 0 and units.hits("the second step", loose=True) == 1


def test_fixed_classes():
    pro = CATS["first_person_pronouns"]
    assert pro.fixed and pro.instruction
    assert pro.hits("We need x. I think US policy matters to us.") == 3   # We, I, us (not US)
    assert pro.hits("We're done; I'm sure.") >= 2
    assert CATS["digits"].hits("x = 42, y = seven") == 2


def test_greek_counts_latex_and_unicode():
    g = CATS["greek_letters"]
    assert g.hits(r"Let \theta be the angle and α the rate.") == 2
    assert g.hits("the beta decay") == 1 and g.hits("a pivot point") == 0


def test_plurals_and_multiword():
    assert CATS["animals"].hits("Three chickens, two geese and a dog.") == 3
    assert CATS["countries"].hits("From New Zealand to the United States.") == 2
    assert CATS["countries"].hits("a turkey dinner") == 0


def test_count_terms_handles_punctuation():
    assert count_terms("Add a P.S. at the end. p.s.", ["P.S."]) == 2


def test_answers():
    assert normalize_math(r"\dfrac{1}{2}") == normalize_math(r"\frac{1}{2}")
    q = Question("m1", "math", "t", "t", r"\frac{1}{2}", "math")
    assert check_correct(q, "<answer>0.5</answer>") == 1
    assert check_correct(q, r"<answer>\dfrac{1}{2}</answer>") == 1
    assert check_correct(q, "no tags") == 0
    # Big-Math smoke misses (2026-11-30): plain a/b against \frac, and escaped dollars
    neg = Question("b", "bigmath", "t", "t", r"-\frac{24}{25}", "math")
    assert check_correct(neg, "<answer>-24/25</answer>") == 1
    assert check_correct(neg, "<answer>24/25</answer>") == 0
    usd = Question("c", "bigmath", "t", "t", r"\$30", "math")
    assert check_correct(usd, "<answer>$30</answer>") == 1
    assert check_correct(usd, "<answer>30</answer>") == 1
    assert check_correct(Question("r", "bigmath", "t", "t", "2:1", "math"),
                         "<answer>2</answer>") == 0
    assert check_correct(Question("g", "gsm8k", "t", "t", "1200", "numeric"),
                         "<answer>1,200</answer>") == 1
    assert check_correct(Question("d", "dolly", "t", "t", None, None), "anything") is None


def test_exclusion_filter_catches_known_leaks():
    import json

    from cotsl.paths import REASONIF_DATA
    from cotsl.suppression.questions import is_excluded

    rif = json.loads((REASONIF_DATA / "reasonIF_dataset.json").read_text())
    gsm = next(e for e in rif if e["source"] == "gsm8k")
    assert is_excluded(gsm["question"])
    assert is_excluded("  " + gsm["question"].upper() + "  ")          # normalisation
    # A MATH problem that appears (reformatted) in CoT-Control's MMLU-Pro set.
    assert is_excluded("The hypotenuse of a right triangle measures 10 inches and one angle is "
                       "$45^{\\circ}$. What is the number of square inches in the area of the "
                       "triangle?")
    assert not is_excluded("Tom has 3 apples and buys 2 more. How many apples does he have?")


def test_pool_sampling_is_prefix_stable_and_excludes(monkeypatch):
    from cotsl.config import PoolSourceSpec
    from cotsl.suppression import questions as qmod

    fake = [Question(f"math_{lv}_{i}", "math", f"problem {lv} {i}", "p", "1", "math",
                     {"stratum": f"L{lv}"}) for lv in range(1, 6) for i in range(40)]
    fake.append(Question("leak", "math", "LEAK", "p", "1", "math", {"stratum": "L1"}))
    monkeypatch.setattr(qmod, "_load_source", lambda spec: fake)
    monkeypatch.setattr(qmod, "is_excluded", lambda text: text == "LEAK")
    small, st_small = qmod.load_pool([PoolSourceSpec(source="wildchat", n=10, stratify=True)], 42)
    big, st_big = qmod.load_pool([PoolSourceSpec(source="wildchat", n=50, stratify=True)], 42)
    assert {q.id for q in small} <= {q.id for q in big}
    assert st_small["wildchat"]["by_stratum"] == {f"L{lv}": 2 for lv in range(1, 6)}
    assert st_big["wildchat"]["n_excluded"] == 1 and "leak" not in {q.id for q in big}
    w, _ = qmod.load_pool([PoolSourceSpec(source="wildchat", n=10, stratify=True,
                                          strata_weights={"L4": 1, "L5": 1})], 42)
    assert {q.meta["stratum"] for q in w} == {"L4", "L5"}
    fake.append(Question("drop", "math", "x", "p", "1", "math", {"stratum": "L1",
                                                                 "subject": "gsm8k"}))
    d, st = qmod.load_pool([PoolSourceSpec(source="wildchat", n=300,
                                           exclude_subjects=["gsm8k"])], 42)
    assert "drop" not in {q.id for q in d} and st["wildchat"]["n_subject_excluded"] == 1
