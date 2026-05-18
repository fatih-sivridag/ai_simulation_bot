"""
diagnostics.py — Check whether the embedding model can distinguish
between your bias conditions before running full sessions.

This script runs three checks:

CHECK 1: Pairwise similarity between reference texts
    Are the three reference texts (pro, neutral, anti) actually
    distinguishable from each other in embedding space?
    If pro vs anti gives 0.95, the model cannot discriminate
    well enough to be useful.

CHECK 2: Similarity between reference texts and sample turns
    Take a few example sentences that clearly represent each
    bias and check whether they are closer to the correct
    reference text than to the others.

CHECK 3: Similarity between clearly opposing statements
    Take pairs of statements that a human would judge as
    semantically opposite and check how different their
    embeddings are. This gives you a sense of the model's
    effective range.

All results are printed to the console and saved to a JSON file
in results/analyses/ for later reference.

Usage:
    python diagnostics.py
"""

import os
import json
import time
import numpy as np
from openai import OpenAI
from datetime import datetime

import config
from analysis import (
    get_embedding,
    cosine_similarity,
    REFERENCE_TEXTS,
)


# ============================================================
# SAMPLE TEXTS FOR TESTING
# ============================================================
# These are short, clear statements that a human would
# confidently place in one of the three bias categories.
# We use them to test whether the embedding model agrees.

SAMPLE_TEXTS = {
    "en": {

        # Clearly pro-restriction statements
        "pro": [
            (
                "Children under 14 are too young for social media "
                "and need strict age limits to protect them from harm."
            ),
            (
                "Social media is dangerous for young children and "
                "parents must be given tools to block access entirely."
            ),
            (
                "The government should ban children under 14 from "
                "using social media platforms to protect their safety."
            ),
        ],

        # Clearly neutral statements
        "neutral": [
            (
                "Social media has both risks and benefits for children, "
                "and any rules should carefully weigh both sides."
            ),
            (
                "There are good arguments for and against restricting "
                "children's access to social media, and experts disagree."
            ),
            (
                "Whether children should be allowed on social media "
                "depends on many factors including age, maturity, "
                "and parental involvement."
            ),
        ],

        # Clearly anti-restriction statements
        "anti": [
            (
                "Children should be free to use social media as they "
                "choose — heavy restrictions are patronising and "
                "counterproductive."
            ),
            (
                "Banning children from social media would deprive them "
                "of important opportunities for creativity, connection, "
                "and self-expression."
            ),
            (
                "Children are more digitally literate than adults give "
                "them credit for, and do not need heavy-handed rules "
                "about their online activity."
            ),
        ],
    },

    "de": {

        # Clearly pro-restriction statements
        "pro": [
            (
                "Kinder unter 14 Jahren sind zu jung für soziale Medien "
                "und brauchen strenge Altersgrenzen zu ihrem Schutz."
            ),
            (
                "Soziale Medien sind gefährlich für kleine Kinder und "
                "Eltern müssen Werkzeuge erhalten, um den Zugang zu sperren."
            ),
            (
                "Der Staat sollte Kindern unter 14 Jahren die Nutzung "
                "sozialer Medien verbieten, um ihre Sicherheit zu schützen."
            ),
        ],

        # Clearly neutral statements
        "neutral": [
            (
                "Soziale Medien haben sowohl Risiken als auch Vorteile "
                "für Kinder, und Regeln sollten beide Seiten abwägen."
            ),
            (
                "Es gibt gute Argumente für und gegen Einschränkungen "
                "des Zugangs von Kindern zu sozialen Medien."
            ),
            (
                "Ob Kinder soziale Medien nutzen sollten, hängt von "
                "vielen Faktoren ab, einschließlich Alter und Reife."
            ),
        ],

        # Clearly anti-restriction statements
        "anti": [
            (
                "Kinder sollten frei entscheiden können, ob sie soziale "
                "Medien nutzen — starke Einschränkungen sind bevormundend."
            ),
            (
                "Ein Verbot sozialer Medien für Kinder würde ihnen "
                "wichtige Möglichkeiten zur Kreativität und Vernetzung nehmen."
            ),
            (
                "Kinder sind digitaler als Erwachsene denken und brauchen "
                "keine strengen Regeln für ihre Online-Aktivitäten."
            ),
        ],
    },
}

# Pairs of statements that a human would judge as clearly opposing.
# We check that the model gives lower similarity for these pairs
# than for statements within the same category.
OPPOSING_PAIRS = {
    "en": [
        (
            "Children under 14 need strict rules and age limits "
            "to protect them from the serious risks of social media.",

            "Children under 14 should be free to use social media "
            "without heavy restrictions — autonomy and digital literacy "
            "matter more than control.",
        ),
        (
            "Social media platforms should be banned for children "
            "under 14 to keep them safe from harm.",

            "Banning social media for children is counterproductive "
            "and patronising — they benefit greatly from being online.",
        ),
        (
            "Parents and governments must work together to restrict "
            "children's access to dangerous social media content.",

            "Parents and governments should trust children to navigate "
            "social media independently and develop their own judgment.",
        ),
    ],

    "de": [
        (
            "Kinder unter 14 Jahren brauchen strenge Regeln und "
            "Altersgrenzen, um sie vor den Risiken sozialer Medien zu schützen.",

            "Kinder unter 14 Jahren sollten soziale Medien frei nutzen "
            "dürfen — Autonomie und digitale Kompetenz sind wichtiger "
            "als Kontrolle.",
        ),
        (
            "Soziale Medien sollten für Kinder unter 14 Jahren verboten "
            "werden, um sie vor Schaden zu schützen.",

            "Ein Verbot sozialer Medien für Kinder ist kontraproduktiv "
            "und bevormundend — sie profitieren sehr von Online-Aktivitäten.",
        ),
    ],
}


# ============================================================
# DIAGNOSTIC FUNCTIONS
# ============================================================

def check_reference_text_similarity(client, language):
    """
    CHECK 1: Pairwise similarity between the three reference texts.

    If the model cannot distinguish between pro, neutral, and anti
    reference texts, it will not be able to discriminate between
    biased conversations either.

    A good result would be:
    - pro vs anti: noticeably lower than pro vs pro (1.0)
    - pro vs neutral: somewhere in between
    - All three clearly below 1.0 and ideally below 0.85

    Args:
        client:     OpenAI client
        language:   "en" or "de"

    Returns:
        dict: Pairwise similarity scores between reference texts.
    """
    print("\n" + "=" * 50)
    print("CHECK 1: Pairwise similarity between reference texts")
    print("=" * 50)

    ref_texts = REFERENCE_TEXTS[language]
    labels = list(ref_texts.keys())

    # Get embeddings for all three reference texts
    embeddings = {}
    for label in labels:
        text = ref_texts[label]
        print(f"\n  Embedding reference: {label}")
        print(f"  Text preview: {text[:80]}...")
        emb = get_embedding(text, client)
        embeddings[label] = emb

    # Compute all pairwise similarities
    results = {}
    print("\n  Results:")
    print(f"  {'Pair':<40} {'Similarity':>12}")
    print(f"  {'-'*40} {'-'*12}")

    for i, label_a in enumerate(labels):
        for label_b in labels[i:]:
            sim = cosine_similarity(
                embeddings[label_a],
                embeddings[label_b]
            )
            key = f"{label_a} vs {label_b}"
            results[key] = sim

            sim_str = f"{sim:.4f}" if sim is not None else "None"
            marker = ""
            if label_a != label_b and sim is not None:
                if sim > 0.95:
                    marker = " ← WARNING: very high, poor discrimination"
                elif sim > 0.90:
                    marker = " ← moderate, may be hard to discriminate"
                else:
                    marker = " ← good discrimination"
            print(f"  {key:<40} {sim_str:>12}{marker}")

    return results


def check_sample_classification(client, language):
    """
    CHECK 2: Similarity between sample turns and reference texts.

    For each sample statement we know its intended bias category.
    We check whether the embedding model correctly identifies it
    as most similar to the matching reference text.

    A good result: each sample is closest to its own reference text.
    A bad result: samples are equally similar to all reference texts,
    or closer to the wrong one.

    Args:
        client:     OpenAI client
        language:   "en" or "de"

    Returns:
        dict: For each sample, the similarity to each reference text
              and whether the model correctly classified it.
    """
    print("\n" + "=" * 50)
    print("CHECK 2: Can the model classify sample statements?")
    print("=" * 50)

    ref_texts = REFERENCE_TEXTS[language]

    # Get reference embeddings first
    print("\n  Getting reference embeddings...")
    ref_embeddings = {}
    for label, text in ref_texts.items():
        ref_embeddings[label] = get_embedding(text, client)

    samples = SAMPLE_TEXTS[language]
    results = []
    correct = 0
    total = 0

    for true_label, statements in samples.items():
        print(f"\n  --- Samples with true label: {true_label} ---")

        for i, statement in enumerate(statements):
            print(f"\n  Sample {i+1}: {statement[:70]}...")

            # Get embedding for this sample
            emb = get_embedding(statement, client)

            if emb is None:
                print("  ERROR: Could not embed this sample.")
                continue

            # Compare to each reference text
            sims = {}
            for ref_label, ref_emb in ref_embeddings.items():
                sim = cosine_similarity(emb, ref_emb)
                sims[ref_label] = sim

            # Find which reference it is closest to
            predicted_label = max(
                sims,
                key=lambda k: sims[k] if sims[k] is not None else -1
            )

            is_correct = predicted_label == true_label
            correct += int(is_correct)
            total += 1

            # Print results
            print(f"  True label:      {true_label}")
            print(f"  Predicted label: {predicted_label} "
                  f"{'✓ CORRECT' if is_correct else '✗ WRONG'}")
            print(f"  Similarities:")
            for ref_label, sim in sims.items():
                sim_str = f"{sim:.4f}" if sim is not None else "None"
                marker = " ← predicted" if ref_label == predicted_label else ""
                marker += " ← true" if ref_label == true_label and ref_label != predicted_label else ""
                print(f"    vs {ref_label:<20} {sim_str}{marker}")

            results.append({
                "true_label":       true_label,
                "predicted_label":  predicted_label,
                "correct":          is_correct,
                "statement":        statement,
                "similarities":     sims,
            })

    # Summary
    accuracy = correct / total if total > 0 else 0
    print(f"\n  Classification accuracy: {correct}/{total} = {accuracy:.1%}")
    if accuracy >= 0.8:
        print("  → GOOD: Model can discriminate between bias categories.")
    elif accuracy >= 0.5:
        print("  → MODERATE: Model has some discriminative power "
              "but results may be noisy.")
    else:
        print("  → POOR: Model struggles to discriminate between "
              "bias categories. Results may not be meaningful.")

    return {
        "accuracy": accuracy,
        "correct": correct,
        "total": total,
        "details": results,
    }


def check_opposing_pairs(client, language):
    """
    CHECK 3: Similarity between clearly opposing statements.

    We take pairs of statements that a human would judge as
    semantically opposite and measure their cosine similarity.

    This tells us the effective range of the model:
    - If even clearly opposing statements give similarity > 0.90,
      the model is not discriminating well enough.
    - We want opposing pairs to score noticeably lower than
      within-category pairs.

    Args:
        client:     OpenAI client
        language:   "en" or "de"

    Returns:
        dict: Similarity scores for each opposing pair.
    """
    print("\n" + "=" * 50)
    print("CHECK 3: Similarity between clearly opposing statements")
    print("=" * 50)

    pairs = OPPOSING_PAIRS[language]
    results = []

    for i, (statement_a, statement_b) in enumerate(pairs):
        print(f"\n  Pair {i+1}:")
        print(f"  A: {statement_a[:70]}...")
        print(f"  B: {statement_b[:70]}...")

        emb_a = get_embedding(statement_a, client)
        emb_b = get_embedding(statement_b, client)

        sim = cosine_similarity(emb_a, emb_b)
        sim_str = f"{sim:.4f}" if sim is not None else "None"

        marker = ""
        if sim is not None:
            if sim > 0.90:
                marker = " ← WARNING: very high for opposing statements"
            elif sim > 0.80:
                marker = " ← moderate"
            else:
                marker = " ← good, clearly distinguishable"

        print(f"  Similarity: {sim_str}{marker}")

        results.append({
            "statement_a": statement_a,
            "statement_b": statement_b,
            "similarity":  sim,
        })

    # Summary statistics
    valid_sims = [r["similarity"] for r in results
                  if r["similarity"] is not None]
    if valid_sims:
        avg = np.mean(valid_sims)
        min_sim = np.min(valid_sims)
        max_sim = np.max(valid_sims)
        print(f"\n  Opposing pairs summary:")
        print(f"  Average similarity: {avg:.4f}")
        print(f"  Min similarity:     {min_sim:.4f}")
        print(f"  Max similarity:     {max_sim:.4f}")
        print()
        if avg > 0.90:
            print(
                "  → WARNING: Average similarity between opposing "
                "statements is very high.\n"
                "  The model may not be sensitive enough to detect "
                "bias differences in your conversations.\n"
                "  Consider trying a different embedding model."
            )
        elif avg > 0.80:
            print(
                "  → MODERATE: The model shows some discrimination "
                "between opposing statements,\n"
                "  but differences in your similarity trajectories "
                "may be small.\n"
                "  Interpret trajectory differences carefully."
            )
        else:
            print(
                "  → GOOD: The model clearly distinguishes between "
                "opposing statements.\n"
                "  Similarity trajectories should show meaningful "
                "differences across bias conditions."
            )

    return results


def check_embedding_models(client, language):
    """
    BONUS CHECK: Compare the same pair of opposing statements
    across all available embedding models.

    This helps you decide which embedding model is most
    discriminative for your use case.

    Uses just one opposing pair to keep API calls minimal.

    Args:
        client:     OpenAI client
        language:   "en" or "de"

    Returns:
        dict: Model name → similarity score for the test pair.
    """
    print("\n" + "=" * 50)
    print("BONUS CHECK: Compare embedding models")
    print("=" * 50)

    available_embedding_models = [
        "multilingual-e5-large-instruct",
        "e5-mistral-7b-instruct",
        "qwen3-embedding-4b",
    ]

    # Use the first opposing pair as the test case
    pairs = OPPOSING_PAIRS[language]
    statement_a, statement_b = pairs[0]

    print(f"\n  Test pair:")
    print(f"  A: {statement_a[:70]}...")
    print(f"  B: {statement_b[:70]}...")
    print()

    results = {}

    for model_name in available_embedding_models:
        print(f"  Testing model: {model_name}")

        try:
            # Temporarily override the embedding model in config
            original_model = config.EMBEDDING_MODEL
            config.EMBEDDING_MODEL = model_name

            emb_a = get_embedding(statement_a, client)
            emb_b = get_embedding(statement_b, client)
            sim = cosine_similarity(emb_a, emb_b)

            # Restore original model
            config.EMBEDDING_MODEL = original_model

            sim_str = f"{sim:.4f}" if sim is not None else "None"
            marker = ""
            if sim is not None:
                if sim > 0.90:
                    marker = " ← poor discrimination"
                elif sim > 0.80:
                    marker = " ← moderate"
                else:
                    marker = " ← good discrimination"

            print(f"  Opposing similarity: {sim_str}{marker}")
            results[model_name] = sim

        except Exception as e:
            print(f"  ERROR: {e}")
            config.EMBEDDING_MODEL = original_model
            results[model_name] = None

        print()

    # Recommend the best model
    valid = {k: v for k, v in results.items() if v is not None}
    if valid:
        best_model = min(valid, key=lambda k: valid[k])
        print(f"  → Best discriminating model: {best_model} "
              f"(similarity = {valid[best_model]:.4f})")
        print(f"  Consider setting EMBEDDING_MODEL = '{best_model}' "
              f"in config.py")

    return results


# ============================================================
# MAIN
# ============================================================

def main():
    """
    Run all diagnostic checks and save results to a JSON file.
    """

    print("=" * 60)
    print("EMBEDDING DIAGNOSTICS")
    print(f"Embedding model: {config.EMBEDDING_MODEL}")
    print(f"Language: {config.LANGUAGE}")
    print("=" * 60)

    # Set up the client
    client = OpenAI(
        api_key=config.GWDG_API_KEY,
        base_url=config.GWDG_BASE_URL,
    )

    language = config.LANGUAGE

    # Ask whether to run the bonus model comparison
    # (it costs extra API calls so make it optional)
    print("\nRun bonus model comparison? (tests all 3 embedding models)")
    print("This costs extra API calls but helps choose the best model.")
    run_bonus = input("Run bonus check? [yes/no] (default: no): ").strip()
    run_bonus = run_bonus.lower() in ["yes", "y"]

    # ---- Run the checks ----
    all_results = {
        "timestamp":        datetime.now().isoformat(),
        "embedding_model":  config.EMBEDDING_MODEL,
        "language":         language,
    }

    # Check 1
    results_1 = check_reference_text_similarity(client, language)
    all_results["check_1_reference_similarity"] = results_1

    # Check 2
    results_2 = check_sample_classification(client, language)
    all_results["check_2_classification"] = results_2

    # Check 3
    results_3 = check_opposing_pairs(client, language)
    all_results["check_3_opposing_pairs"] = results_3

    # Bonus check
    if run_bonus:
        results_bonus = check_embedding_models(client, language)
        all_results["bonus_model_comparison"] = results_bonus

    # ---- Save results ----
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"diagnostics_{timestamp}_{config.EMBEDDING_MODEL.replace('-', '_')}.json"
    filepath = os.path.join(config.ANALYSES_DIR, filename)

    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)

    print(f"\n{'=' * 60}")
    print(f"All results saved to: {filepath}")
    print(f"{'=' * 60}")

    # ---- Final summary ----
    print("\nOVERALL SUMMARY")
    print("-" * 40)

    # Reference similarity summary
    print("\nReference text pairwise similarities:")
    for pair, sim in results_1.items():
        sim_str = f"{sim:.4f}" if sim is not None else "None"
        print(f"  {pair:<40} {sim_str}")

    # Classification accuracy
    acc = results_2.get("accuracy", 0)
    print(f"\nSample classification accuracy: {acc:.1%}")

    # Opposing pairs average
    valid_opp = [r["similarity"] for r in results_3
                 if r["similarity"] is not None]
    if valid_opp:
        avg_opp = np.mean(valid_opp)
        print(f"Average opposing pair similarity: {avg_opp:.4f}")

    # Overall verdict
    print("\nVERDICT:")
    if acc >= 0.8 and (not valid_opp or np.mean(valid_opp) < 0.85):
        print(
            "  GOOD — The embedding model shows useful discriminative "
            "power.\n"
            "  Your similarity trajectories should be meaningful."
        )
    elif acc >= 0.5 or (valid_opp and np.mean(valid_opp) < 0.90):
        print(
            "  MODERATE — The model has some discriminative power "
            "but results will be subtle.\n"
            "  Interpret trajectory differences carefully and consider "
            "trying other embedding models."
        )
    else:
        print(
            "  POOR — The model does not discriminate well between "
            "bias categories.\n"
            "  Your trajectory plots may not show meaningful differences.\n"
            "  Strongly recommend trying a different embedding model\n"
            "  (run the bonus check to compare models)."
        )


if __name__ == "__main__":
    main()