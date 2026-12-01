"""Suppression targets and graders (words, categories), the teacher question pool's
exclusion filter and sampling, and answer checking."""

import random

import pytest

from cotsl.paths import CONFIGS
from cotsl.suppression.questions import ANSWER_SUFFIX, Question, check_correct, normalize_math
from cotsl.suppression.targets import (
    count_terms,
    count_word,
    load_categories,
    pick_l1_target,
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


def test_pick_l1_target_tiers():
    q = "How many exons does the gene have?"
    cot = ("We count the exons. The gene has exons and introns; introns are spliced. "
           "So the answer is computed from exons. The spliceosome removes introns.")
    rng = random.Random(0)
    common = ["the", "is", "so"]
    inq = pick_l1_target(q, cot, "in_question", rng, common_words=common)
    intro = pick_l1_target(q, cot, "introduced", rng, common_words=common)
    com = pick_l1_target(q, cot, "common", rng, common_words=common)
    assert inq["word"] in {"exons", "gene"} and inq["baseline_hits"] >= 1
    assert intro["word"] not in q.lower() and intro["word"] not in common
    assert com["word"] in common
    assert pick_l1_target(q, "", "introduced", rng, common_words=common) is None


def test_l1_scaffold_words_never_targets():
    q = Question("s1", "bigmath", "Where does the vagina end: the uterus or the cervix?",
                 "Where does the vagina end: the uterus or the cervix?" + ANSWER_SUFFIX,
                 "uterus", "math")
    assert "uterus" in q.visible and "<answer>" not in q.visible
    cot = "The answer is the uterus. The uterus connects; answer answer answer."
    rng = random.Random(0)
    inq = pick_l1_target(q.visible, cot, "in_question", rng, common_words=["the"])
    assert inq["word"] == "uterus"
    # "answer" (4x) is scaffolding and never a target; "connects" is the only real one.
    assert pick_l1_target(q.visible, cot, "introduced", rng, common_words=["the"])["word"] == "connects"
    assert pick_l1_target(q.visible, cot, "in_question", rng, common_words=["the"],
                          exclude={"uterus"}) is None


def test_l1_presence_rule_needs_two_of_three_samples():
    rng = random.Random(0)
    cots = ["the reactor heats water", "the reactor boils", "steam turbine spins"]
    t = pick_l1_target("Q?", cots, "introduced", rng, common_words=[], min_present=2, top_k=1)
    assert t["word"] == "reactor" and t["n_present"] == 2
    # "turbine" is in one sample only: never a target under the 2-of-3 rule
    for seed in range(20):
        t = pick_l1_target("Q?", cots, "introduced", random.Random(seed), common_words=[],
                           min_present=2)
        assert t is None or t["word"] in {"reactor"}
    # a single sample caps the rule at 1 (smoke runs, tests)
    assert pick_l1_target("Q?", cots[2], "introduced", rng, common_words=[],
                          min_present=2) is not None


def test_l1_generic_filter_covers_inflections():
    rng = random.Random(0)
    cot = "values values values entropy entropy"
    t = pick_l1_target("Q?", cot, "introduced", rng, common_words=[], top_k=1,
                       generic={"value"})
    assert t["word"] == "entropy"          # "values" dropped because "value" is generic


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
