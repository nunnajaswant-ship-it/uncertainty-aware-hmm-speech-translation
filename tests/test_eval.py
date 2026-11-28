"""Contract tests for src/eval.py."""
import pytest

from src.eval import bleu, bootstrap_ci, chrf, corpus_wer, wer


# ---------------------------------------------------------------------- WER
def test_wer_identical_is_zero() -> None:
    assert wer("a b c", "a b c") == 0.0


def test_wer_one_substitution_in_four_words() -> None:
    assert wer("a b c d", "a x c d") == pytest.approx(0.25)


def test_wer_deletion_and_insertion() -> None:
    assert wer("a b c", "a b") == pytest.approx(1.0 / 3.0)
    assert wer("a b", "a b c") == pytest.approx(0.5)


def test_wer_ignores_case_and_repeated_spaces() -> None:
    assert wer("The  Cat", "the cat") == 0.0


def test_wer_empty_inputs() -> None:
    assert wer("", "") == 0.0
    assert wer("a b", "") == pytest.approx(1.0)


def test_corpus_wer_counts_are_consistent() -> None:
    refs = ["a b c d", "e f"]
    hyps = ["a x c d", "e f g"]
    out = corpus_wer(refs, hyps)
    assert out["sub"] == 1
    assert out["del"] == 0
    assert out["ins"] == 1
    assert out["n_ref"] == 6
    assert out["n_ref"] == sum(len(r.split()) for r in refs)
    assert out["wer"] == pytest.approx((out["sub"] + out["del"] + out["ins"]) / out["n_ref"])
    assert out["wer"] == pytest.approx(2.0 / 6.0)
    assert all(isinstance(out[k], int) for k in ("sub", "del", "ins", "n_ref"))
    assert isinstance(out["wer"], float)


def test_corpus_wer_perfect_corpus_has_zero_errors() -> None:
    refs = ["the cat sat", "on the mat"]
    out = corpus_wer(refs, ["THE cat sat", "on the mat"])
    assert out == {"wer": 0.0, "sub": 0, "del": 0, "ins": 0, "n_ref": 6}


def test_corpus_wer_on_empty_corpus() -> None:
    assert corpus_wer([], [])["wer"] == 0.0


def test_corpus_wer_length_mismatch_raises() -> None:
    with pytest.raises(ValueError):
        corpus_wer(["a"], ["a", "b"])


# ---------------------------------------------------------------- BLEU/chrF
def test_bleu_identical_is_100() -> None:
    assert bleu(["a b"], ["a b"]) == pytest.approx(100.0)


def test_bleu_perfect_corpus_is_100() -> None:
    refs = ["the cat sat on the mat", "a dog barked loudly"]
    assert bleu(refs, refs) == pytest.approx(100.0)


def test_bleu_is_lower_for_wrong_hypothesis() -> None:
    score = bleu(["the cat sat on the mat"], ["a dog barked at the moon"])
    assert 0.0 <= score < 100.0


def test_bleu_matches_sacrebleu_default_on_a_realistic_corpus() -> None:
    """effective_order only bites when the corpus has no higher-order matches at all."""
    import sacrebleu

    refs = ["the cat sat on the mat", "a dog barked at the moon",
            "she sells sea shells by the shore"]
    hyps = ["the cat sat on a mat", "a dog barked at the moon",
            "she sells sea shells by shore"]
    expected = sacrebleu.corpus_bleu(hyps, [refs]).score
    assert bleu(hyps, refs) == pytest.approx(expected)


def test_chrf_identical_is_100() -> None:
    assert chrf(["a b"], ["a b"]) == pytest.approx(100.0)


def test_chrf_perfect_corpus_is_100() -> None:
    refs = ["the cat sat on the mat", "der Hund bellte laut"]
    assert chrf(refs, refs) == pytest.approx(100.0)


def test_chrf_in_range_for_partial_match() -> None:
    score = chrf(["the cat sat"], ["the cat sits"])
    assert 0.0 < score < 100.0


def test_sacrebleu_helpers_handle_empty_corpus() -> None:
    assert bleu([], []) == 0.0
    assert chrf([], []) == 0.0


def test_bleu_and_chrf_length_mismatch_raises() -> None:
    with pytest.raises(ValueError):
        bleu(["a"], ["a", "b"])
    with pytest.raises(ValueError):
        chrf(["a"], ["a", "b"])


# ---------------------------------------------------------------- bootstrap
REFS = [
    "the cat sat on the mat",
    "a dog barked at the moon",
    "she sells sea shells",
    "the quick brown fox jumps",
    "over the lazy dog",
    "hello world again",
]
HYPS = [
    "the cat sat on the mat",
    "a dog barked at a moon",
    "she sells sea shells",
    "the quick brown fox jumped",
    "over the lazy dog",
    "hello word again",
]
SPEAKERS = ["spk1", "spk1", "spk1", "spk2", "spk2", "spk3"]


def test_bootstrap_interval_brackets_point_and_is_reproducible() -> None:
    metric = lambda r, h: corpus_wer(r, h)["wer"]  # noqa: E731
    first = bootstrap_ci(metric, REFS, HYPS, SPEAKERS, n_boot=200, seed=13)
    second = bootstrap_ci(metric, REFS, HYPS, SPEAKERS, n_boot=200, seed=13)

    assert first == second
    assert set(first) == {"point", "lo", "hi", "n_boot"}
    assert first["n_boot"] == 200
    assert first["lo"] <= first["point"] <= first["hi"]
    assert first["point"] == pytest.approx(corpus_wer(REFS, HYPS)["wer"])


def test_bootstrap_accepts_dict_returning_metric() -> None:
    via_dict = bootstrap_ci(corpus_wer, REFS, HYPS, SPEAKERS, n_boot=50, seed=5)
    via_float = bootstrap_ci(lambda r, h: corpus_wer(r, h)["wer"],
                             REFS, HYPS, SPEAKERS, n_boot=50, seed=5)
    assert via_dict == via_float


def test_bootstrap_resamples_speakers_not_utterances() -> None:
    refs = ["a"] * 11
    hyps = ["a"] * 11
    speakers = ["solo"] + ["big"] * 10  # cluster sizes 1 and 10
    sizes: list[int] = []

    def metric(r: list[str], h: list[str]) -> float:
        sizes.append(len(r))
        return float(len(r))

    out = bootstrap_ci(metric, refs, hyps, speakers, n_boot=40, seed=3)
    drawn = sizes[1:]  # sizes[0] is the point estimate on the full set
    assert out["point"] == 11.0
    assert len(drawn) == 40
    # Two speaker draws: either (1,1), (1,10) or (10,10) utterances.
    assert set(drawn) <= {2, 11, 20}


def test_bootstrap_over_bleu_with_wrapped_argument_order() -> None:
    out = bootstrap_ci(lambda r, h: bleu(h, r), REFS, HYPS, SPEAKERS,
                       n_boot=25, seed=2)
    assert out["lo"] <= out["point"] <= out["hi"]
    assert out["point"] == pytest.approx(bleu(HYPS, REFS))


def test_bootstrap_degenerate_corpus_has_zero_width_interval() -> None:
    refs = ["a b", "c d", "e f"]
    hyps = list(refs)
    out = bootstrap_ci(lambda r, h: wer(" ".join(r), " ".join(h)),
                       refs, hyps, ["s1", "s2", "s3"], n_boot=30, seed=1)
    assert out["point"] == 0.0
    assert out["lo"] == 0.0 and out["hi"] == 0.0


def test_bootstrap_warns_for_a_single_speaker_cluster() -> None:
    with pytest.warns(RuntimeWarning):
        out = bootstrap_ci(corpus_wer, REFS, HYPS, ["only"] * len(REFS),
                           n_boot=10, seed=0)
    assert out["lo"] == out["hi"] == out["point"]


def test_bootstrap_rejects_bad_input() -> None:
    with pytest.raises(ValueError):
        bootstrap_ci(lambda r, h: 0.0, REFS[:2], HYPS[:2], SPEAKERS[:3])
    with pytest.raises(ValueError):
        bootstrap_ci(lambda r, h: 0.0, [], [], [])
    with pytest.raises(ValueError):
        bootstrap_ci(lambda r, h: 0.0, REFS, HYPS, SPEAKERS, n_boot=0)
