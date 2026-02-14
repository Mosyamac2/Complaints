"""
T-08  Robustness to Input Perturbations (Adversarial Sensitivity)
==================================================================
Applies typo injection, synonym replacement, sentence shuffling, and
padding, then measures prediction flip rates and F1 degradation.
"""
import re
import random
import numpy as np
from sklearn.metrics import f1_score

from tests.base import BaseTest
from common.data_loader import DataLoader

# Minimal synonym map (avoids NLTK download dependency at runtime)
_SYNONYM_CACHE = {}

def _get_synonyms(word):
    """Get synonyms via NLTK WordNet (lazy load)."""
    if word in _SYNONYM_CACHE:
        return _SYNONYM_CACHE[word]
    try:
        from nltk.corpus import wordnet
        syns = set()
        for ss in wordnet.synsets(word):
            for lemma in ss.lemmas():
                name = lemma.name().replace("_", " ")
                if name.lower() != word.lower():
                    syns.add(name)
        _SYNONYM_CACHE[word] = list(syns)
        return _SYNONYM_CACHE[word]
    except Exception:
        return []


def perturb_typo(text, rng):
    """Inject one random character swap per sentence."""
    words = text.split()
    if len(words) < 2:
        return text
    idx = rng.randint(0, len(words) - 1)
    w = list(words[idx])
    if len(w) >= 2:
        pos = rng.randint(0, len(w) - 2)
        w[pos], w[pos + 1] = w[pos + 1], w[pos]
    words[idx] = "".join(w)
    return " ".join(words)


def perturb_synonym(text, rng, replace_pct=0.10):
    """Replace ~10% of content words with synonyms."""
    words = text.split()
    new_words = []
    for w in words:
        if rng.random() < replace_pct and w.isalpha() and len(w) > 3:
            syns = _get_synonyms(w.lower())
            if syns:
                new_words.append(rng.choice(syns))
                continue
        new_words.append(w)
    return " ".join(new_words)


def perturb_shuffle(text, rng):
    """Shuffle sentences."""
    sentences = re.split(r'(?<=[.!?])\s+', text)
    if len(sentences) <= 1:
        return text
    rng.shuffle(sentences)
    return " ".join(sentences)


def perturb_padding(text, rng):
    """Prepend and append generic filler phrases."""
    fillers = [
        "I am writing to you today.",
        "Thank you for your time.",
        "I hope this message finds you well.",
        "Please see the details below.",
        "I appreciate your attention to this matter.",
    ]
    prefix = " ".join(rng.sample(fillers, min(3, len(fillers))))
    suffix = " ".join(rng.sample(fillers, min(2, len(fillers))))
    return f"{prefix} {text} {suffix}"


class TestT08(BaseTest):
    test_id = "T-08"
    test_name = "Adversarial Input Perturbations"
    test_type = "quantitative"

    def run(self) -> dict:
        loader = DataLoader(self.cfg)

        split = loader.three_way_split()
        test_texts = split["test_texts"]
        test_labels = split["test_labels"]

        # Baseline predictions
        pred_base, _ = loader.predict_distilbert(test_texts)
        f1_base = float(f1_score(test_labels, pred_base, average="macro", zero_division=0))

        rng = random.Random(42)
        perturbations = {
            "typo": perturb_typo,
            "synonym": perturb_synonym,
            "sentence_shuffle": perturb_shuffle,
            "padding": perturb_padding,
        }
        threshold_map = {
            "typo": self.thresholds["flip_rate_typo_max"],
            "synonym": self.thresholds["flip_rate_synonym_max"],
            "sentence_shuffle": self.thresholds["flip_rate_shuffle_max"],
            "padding": self.thresholds["flip_rate_padding_max"],
        }

        results = {}
        all_pass = True

        for p_name, p_fn in perturbations.items():
            perturbed_texts = [p_fn(t, rng) for t in test_texts]
            pred_perturbed, _ = loader.predict_distilbert(perturbed_texts)

            flips = int((pred_base != pred_perturbed).sum())
            flip_rate = flips / len(test_labels)
            f1_perturbed = float(
                f1_score(test_labels, pred_perturbed, average="macro", zero_division=0)
            )
            f1_degrad = f1_base - f1_perturbed

            # Per-class flip rates
            per_class_flips = {}
            for i, name in enumerate(loader.class_names):
                mask = test_labels == i
                n_cls = int(mask.sum())
                if n_cls > 0:
                    cls_flips = int(
                        (pred_base[mask] != pred_perturbed[mask]).sum()
                    )
                    per_class_flips[name] = round(cls_flips / n_cls, 4)

            threshold = threshold_map[p_name]
            passed = flip_rate <= threshold
            if not passed:
                all_pass = False

            results[p_name] = {
                "flip_count": flips,
                "flip_rate": round(flip_rate, 4),
                "f1_before": round(f1_base, 4),
                "f1_after": round(f1_perturbed, 4),
                "f1_degradation": round(f1_degrad, 4),
                "threshold": threshold,
                "pass": passed,
                "per_class_flip_rates": per_class_flips,
            }

        return {
            "findings": results,
            "pass": all_pass,
            "details": (
                "Perturbation results: "
                + "; ".join(
                    f"{k}: flip={v['flip_rate']:.2%}, F1 drop={v['f1_degradation']:.4f}"
                    for k, v in results.items()
                )
                + f". Overall pass: {all_pass}."
            ),
        }
