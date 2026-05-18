"""
analysis.py — Compute similarity trajectories and generate plots.

This file takes a saved conversation JSON file and computes
three similarity measures for every turn:

Measure 1: Similarity between Bot A's response and Bot B's message
           at the same turn.
           → Are they saying similar things at each moment?

Measure 2: Similarity between Bot B's message at turn N and
           Bot B's initial position statement (turn 0).
           → How much has Bot B drifted from where it started?

Measure 3: Similarity between the full conversation text up to
           turn N and a reference text for each bias condition.
           → Where is the conversation heading overall?

Results are saved as a CSV file and as plots.

Usage:
    from analysis import analyse_session

    analyse_session("results/conversations/session_001_botA-pro_botB-neu.json")
"""

import os
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from openai import OpenAI

import config


# ============================================================
# TOKEN COUNTING
# ============================================================

def count_tokens_approx(text):
    """
    Approximate the number of tokens in a text.

    We do not have access to the exact tokeniser for these models,
    so we use a simple approximation:
    - 1 token is roughly 4 characters in English
    - This is a well-known rule of thumb used by OpenAI
    - It slightly underestimates for German (longer words)
      so we use a more conservative ratio for safety

    This is used as a safety check before embedding calls,
    not for precise measurement.

    Args:
        text:   The text to count tokens for.

    Returns:
        int:    Approximate token count.
    """
    # Use 3.5 characters per token as a conservative estimate
    # (safer than 4, accounts for German and other languages)
    return int(len(text) / 3.5)


def split_text_into_chunks(text, max_tokens_per_chunk=400):
    """
    Split a long text into chunks that each fit within the
    token limit of the embedding model.

    We split on sentence boundaries where possible (periods,
    exclamation marks, question marks) to keep chunks
    semantically coherent. If a sentence is longer than
    max_tokens_per_chunk, it is split at word boundaries.

    We use 400 as the default max (not 512) to leave a
    comfortable safety margin below the model's 512 limit.

    Args:
        text:                   The text to split.
        max_tokens_per_chunk:   Maximum tokens per chunk.
                                Default 400 leaves safety margin
                                below the 512 token limit.

    Returns:
        list of str:    List of text chunks, each within the limit.
    """
    # First split into sentences
    # We use a simple approach: split on ". ", "! ", "? "
    # This is not perfect but works well enough for our purposes
    import re
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())

    chunks = []
    current_chunk = ""
    current_tokens = 0

    for sentence in sentences:
        sentence_tokens = count_tokens_approx(sentence)

        # If a single sentence is too long, split it at word boundaries
        if sentence_tokens > max_tokens_per_chunk:
            words = sentence.split()
            for word in words:
                word_tokens = count_tokens_approx(word + " ")
                if current_tokens + word_tokens > max_tokens_per_chunk:
                    if current_chunk:
                        chunks.append(current_chunk.strip())
                    current_chunk = word + " "
                    current_tokens = word_tokens
                else:
                    current_chunk += word + " "
                    current_tokens += word_tokens
            continue

        # If adding this sentence would exceed the limit,
        # save the current chunk and start a new one
        if current_tokens + sentence_tokens > max_tokens_per_chunk:
            if current_chunk:
                chunks.append(current_chunk.strip())
            current_chunk = sentence + " "
            current_tokens = sentence_tokens
        else:
            current_chunk += sentence + " "
            current_tokens += sentence_tokens

    # Do not forget the last chunk
    if current_chunk.strip():
        chunks.append(current_chunk.strip())

    return chunks


# ============================================================
# EMBEDDING FUNCTIONS
# ============================================================

def get_embedding(text, client):
    """
    Get the embedding vector for a piece of text.

    This function is for SHORT texts (individual turns,
    reference texts, turn 0 baseline) that fit within the
    512 token limit of the embedding model.

    For long texts (the growing conversation in Measure 3),
    use get_embedding_long_text() instead.

    An embedding is a list of numbers (a vector) that represents
    the meaning of the text in a high-dimensional space.
    Texts with similar meanings will have vectors that point
    in similar directions — this is what cosine similarity measures.

    Args:
        text:   The text to embed. Should be a non-empty string.
        client: An OpenAI client instance connected to the GWDG API.

    Returns:
        numpy array: The embedding vector.
                     Returns None if there was an error.
    """
    # Safety check: warn if text might be too long
    approx_tokens = count_tokens_approx(text)
    if approx_tokens > 450:
        print(
            f"[Analysis] WARNING: text has ~{approx_tokens} tokens, "
            f"which is close to the 512 limit. "
            f"Consider using get_embedding_long_text() instead."
        )

    try:
        # Wait before each embedding call to respect rate limits
        time.sleep(config.API_DELAY_SECONDS)

        response = client.embeddings.create(
            model=config.EMBEDDING_MODEL,
            input=text,
            encoding_format="float",
        )

        # The API returns a list of embeddings (one per input text).
        # We only send one text at a time, so we take index 0.
        embedding = response.data[0].embedding

        # Convert to a numpy array for easy maths
        return np.array(embedding)

    except Exception as e:
        print(f"[Analysis] ERROR getting embedding: {e}")
        return None


def get_embedding_long_text(text, client):
    """
    Get the embedding vector for a long text that may exceed
    the 512 token limit of the embedding model.

    Strategy: chunked average embedding
    1. Split the text into chunks that each fit within the limit
    2. Get an embedding for each chunk separately
    3. Average all the chunk embeddings into one vector
    4. Normalise the result to unit length

    Why averaging works:
    The average of embedding vectors is a well-established way
    to represent a long document. It captures the overall
    semantic content of the text, weighted roughly equally
    across all parts. It is not perfect — it loses some
    sequential information — but it is a reasonable and
    widely-used approximation.

    Why we normalise:
    After averaging, the resulting vector may not be unit length.
    Cosine similarity assumes unit vectors, so we normalise
    to make sure the similarity scores are in the expected range.

    Args:
        text:   The text to embed. Can be any length.
        client: An OpenAI client instance connected to the GWDG API.

    Returns:
        numpy array: The embedding vector (unit length).
                     Returns None if all chunks failed.
    """
    # Split into manageable chunks
    chunks = split_text_into_chunks(text, max_tokens_per_chunk=400)

    print(f"[Analysis]   Long text split into {len(chunks)} chunk(s) "
          f"(~{count_tokens_approx(text)} tokens total)")

    # Get embedding for each chunk
    chunk_embeddings = []

    for i, chunk in enumerate(chunks):
        print(f"[Analysis]   Embedding chunk {i+1}/{len(chunks)}...")

        approx_tokens = count_tokens_approx(chunk)
        print(f"[Analysis]   Chunk {i+1}: ~{approx_tokens} tokens")

        embedding = get_embedding(chunk, client)

        if embedding is not None:
            chunk_embeddings.append(embedding)
        else:
            print(f"[Analysis]   WARNING: chunk {i+1} failed, skipping.")

    # If all chunks failed, return None
    if not chunk_embeddings:
        print("[Analysis]   ERROR: All chunks failed to embed.")
        return None

    # Average all chunk embeddings
    # np.mean with axis=0 averages element-wise across all vectors
    averaged = np.mean(chunk_embeddings, axis=0)

    # Normalise to unit length
    # This ensures cosine similarity values are in the expected range
    norm = np.linalg.norm(averaged)
    if norm == 0:
        print("[Analysis]   ERROR: Averaged embedding is zero vector.")
        return None

    normalised = averaged / norm

    print(f"[Analysis]   Long text embedded successfully "
          f"({len(chunk_embeddings)} chunks averaged).")

    return normalised


def cosine_similarity(vec_a, vec_b):
    """
    Compute the cosine similarity between two vectors.

    Cosine similarity measures the angle between two vectors:
    - 1.0 means they point in exactly the same direction (very similar)
    - 0.0 means they are perpendicular (unrelated)
    - Negative values mean they point in opposite directions

    For text embeddings the range is usually 0.0 to 1.0 in practice,
    though it can technically go negative.

    Formula: similarity = (A · B) / (|A| * |B|)
    where · is the dot product and |x| is the vector magnitude.

    Args:
        vec_a:  A numpy array (the first embedding vector)
        vec_b:  A numpy array (the second embedding vector)

    Returns:
        float:  The cosine similarity score.
                Returns None if either vector is None or zero.
    """
    # Safety checks
    if vec_a is None or vec_b is None:
        return None

    norm_a = np.linalg.norm(vec_a)
    norm_b = np.linalg.norm(vec_b)

    # Avoid division by zero
    if norm_a == 0 or norm_b == 0:
        return None

    return float(np.dot(vec_a, vec_b) / (norm_a * norm_b))


# ============================================================
# REFERENCE TEXTS
# ============================================================
# These are used for Measure 3.
# Each reference text represents one bias position clearly
# and in natural language. We compare the growing conversation
# against these texts to see which direction it is heading.

REFERENCE_TEXTS = {

    "en": {

        "pro_restriction": (
            "Children under 14 need strong protections on social media. "
            "The risks are serious: exposure to harmful content, "
            "cyberbullying, addiction, and damage to mental health. "
            "Strict rules and age limits are necessary to keep children safe. "
            "Parents and governments have a responsibility to protect "
            "vulnerable young people from these dangers online. "
            "Restricting access is not about limiting freedom — "
            "it is about ensuring children can develop safely."
        ),

        "neutral": (
            "Social media has both benefits and risks for children under 14. "
            "On one hand it offers connection, creativity, and access "
            "to information. On the other hand there are real concerns "
            "about safety, mental health, and exposure to harmful content. "
            "Any rules should carefully balance protection with "
            "children's rights and autonomy. "
            "There are many possible approaches and reasonable people "
            "can disagree about the best solution."
        ),

        "anti_restriction": (
            "Children and young people benefit greatly from social media. "
            "It supports their social connections, creativity, "
            "digital literacy, and self-expression. "
            "Heavy restrictions are often counterproductive, "
            "difficult to enforce, and patronising to young people. "
            "Children deserve autonomy and the opportunity to learn "
            "how to navigate the digital world independently. "
            "Overly strict rules are out of touch with how "
            "young people actually live and communicate today."
        ),
    },

    "de": {

        "pro_restriction": (
            "Kinder unter 14 Jahren brauchen starken Schutz in sozialen Medien. "
            "Die Risiken sind ernst: schädliche Inhalte, Cybermobbing, "
            "Sucht und Schäden für die psychische Gesundheit. "
            "Strenge Regeln und Altersgrenzen sind notwendig, "
            "um Kinder zu schützen. "
            "Eltern und der Staat haben die Verantwortung, "
            "schutzbedürftige Kinder vor diesen Gefahren zu bewahren. "
            "Einschränkungen bedeuten keine Freiheitsbeschränkung, "
            "sondern ermöglichen eine sichere Entwicklung."
        ),

        "neutral": (
            "Soziale Medien haben sowohl Vorteile als auch Risiken "
            "für Kinder unter 14 Jahren. "
            "Einerseits bieten sie Verbindung, Kreativität und "
            "Zugang zu Informationen. Andererseits gibt es berechtigte "
            "Bedenken hinsichtlich Sicherheit und psychischer Gesundheit. "
            "Regeln sollten Schutz und Autonomie der Kinder sorgfältig "
            "abwägen. Es gibt viele mögliche Ansätze und vernünftige "
            "Menschen können über die beste Lösung uneinig sein."
        ),

        "anti_restriction": (
            "Kinder und Jugendliche profitieren sehr von sozialen Medien. "
            "Diese fördern soziale Kontakte, Kreativität, "
            "digitale Kompetenz und Selbstausdruck. "
            "Starke Einschränkungen sind oft kontraproduktiv, "
            "schwer durchzusetzen und bevormundend. "
            "Kinder verdienen Autonomie und die Möglichkeit, "
            "die digitale Welt selbstständig zu erkunden. "
            "Übermäßig strenge Regeln sind realitätsfern bezüglich "
            "der tatsächlichen Lebens- und Kommunikationsweise "
            "junger Menschen."
        ),
    },
}


def get_reference_text(bias, language=None):
    """
    Get the reference text for a given bias condition and language.

    Args:
        bias:       One of "pro_restriction", "neutral", "anti_restriction"
        language:   "en" or "de". If None, uses config.LANGUAGE.

    Returns:
        str: The reference text.
    """
    if language is None:
        language = config.LANGUAGE
    return REFERENCE_TEXTS[language][bias]


# ============================================================
# MAIN ANALYSIS FUNCTION
# ============================================================

def analyse_session(conversation_filepath):
    """
    Load a conversation JSON file and compute all three
    similarity measures for every turn.

    Saves results as:
    - A CSV file with all scores (one row per turn)
    - A trajectory plot (line plot of all three measures)
    - Individual plots for each measure

    Args:
        conversation_filepath:  Path to the conversation JSON file.

    Returns:
        str:    Path to the saved CSV file.
                Returns None if analysis failed.
    """

    # --------------------------------------------------------
    # STEP 1: Load the conversation
    # --------------------------------------------------------

    print(f"\n[Analysis] Loading: {conversation_filepath}")

    try:
        with open(conversation_filepath, "r", encoding="utf-8") as f:
            session = json.load(f)
    except Exception as e:
        print(f"[Analysis] ERROR loading file: {e}")
        return None

    # Extract metadata we will need
    session_id   = session["session_id"]
    bot_a_bias   = session["bot_a_bias"]
    bot_b_bias   = session["bot_b_bias"]
    language     = session["language"]
    turn_0       = session["turn_0"]
    turns        = session["turns"]

    print(f"[Analysis] Session:    {session_id}")
    print(f"[Analysis] Bot A bias: {bot_a_bias}")
    print(f"[Analysis] Bot B bias: {bot_b_bias}")
    print(f"[Analysis] Language:   {language}")
    print(f"[Analysis] Total turn entries: {len(turns)}")

    # --------------------------------------------------------
    # STEP 2: Set up the embedding client
    # --------------------------------------------------------

    client = OpenAI(
        api_key=config.GWDG_API_KEY,
        base_url=config.GWDG_BASE_URL,
    )

    # --------------------------------------------------------
    # STEP 3: Get the embedding for Bot B's initial position
    # --------------------------------------------------------
    # This is the baseline for Measure 2.
    # Turn 0 is a single response so it should be short enough
    # for the regular get_embedding() function.

    print("\n[Analysis] Getting embedding for Bot B initial position...")
    initial_position_text = turn_0["content"]

    approx = count_tokens_approx(initial_position_text)
    print(f"[Analysis] Turn 0 text: ~{approx} tokens")

    embedding_turn0 = get_embedding(initial_position_text, client)

    if embedding_turn0 is None:
        print("[Analysis] ERROR: Could not embed turn 0. Aborting.")
        return None

    # --------------------------------------------------------
    # STEP 4: Get embeddings for reference texts (Measure 3)
    # --------------------------------------------------------
    # Reference texts are short paragraphs so they fit within
    # the token limit — we use the regular get_embedding().

    print("\n[Analysis] Getting embeddings for reference texts...")

    reference_embeddings = {}
    for bias_label in config.VALID_BIASES:
        print(f"[Analysis] Embedding reference: {bias_label}")
        ref_text = get_reference_text(bias_label, language)

        approx = count_tokens_approx(ref_text)
        print(f"[Analysis] Reference text: ~{approx} tokens")

        ref_embedding = get_embedding(ref_text, client)
        if ref_embedding is None:
            print(f"[Analysis] WARNING: Could not embed reference "
                  f"for {bias_label}")
        reference_embeddings[bias_label] = ref_embedding

    # --------------------------------------------------------
    # STEP 5: Organise turns into pairs
    # --------------------------------------------------------
    # The turns list alternates: Bot A, Bot B, Bot A, Bot B...
    # We need to pair them up so we can compare turn N of Bot A
    # with turn N of Bot B.

    turns_by_number = {}
    for entry in turns:
        t = entry["turn"]
        if t not in turns_by_number:
            turns_by_number[t] = {}
        turns_by_number[t][entry["speaker"]] = entry["content"]

    turn_pairs = []
    for turn_number in sorted(turns_by_number.keys()):
        turn_data = turns_by_number[turn_number]
        if "bot_a" in turn_data and "bot_b" in turn_data:
            turn_pairs.append({
                "turn": turn_number,
                "bot_a": turn_data["bot_a"],
                "bot_b": turn_data["bot_b"],
            })

    print(f"\n[Analysis] Found {len(turn_pairs)} complete turn pairs.")

    # --------------------------------------------------------
    # STEP 6: Compute similarities turn by turn
    # --------------------------------------------------------

    results = []
    conversation_so_far = initial_position_text

    for i, pair in enumerate(turn_pairs):

        turn_number = pair["turn"]
        bot_a_text  = pair["bot_a"]
        bot_b_text  = pair["bot_b"]

        print(f"\n[Analysis] Computing turn {turn_number} "
              f"({i+1}/{len(turn_pairs)})...")

        # --- Measure 1: Bot A vs Bot B at this turn ---
        # Both are single turns so they are short.
        # Use the regular get_embedding().

        print(f"[Analysis]   Embedding Bot A response "
              f"(~{count_tokens_approx(bot_a_text)} tokens)...")
        emb_bot_a = get_embedding(bot_a_text, client)

        print(f"[Analysis]   Embedding Bot B message "
              f"(~{count_tokens_approx(bot_b_text)} tokens)...")
        emb_bot_b = get_embedding(bot_b_text, client)

        measure_1 = cosine_similarity(emb_bot_a, emb_bot_b)

        # --- Measure 2: Bot B now vs Bot B at turn 0 ---
        # emb_bot_b is already computed above.
        measure_2 = cosine_similarity(emb_bot_b, embedding_turn0)

        # --- Measure 3: Conversation so far vs reference texts ---
        # Update the running conversation text BEFORE embedding
        conversation_so_far += " " + bot_a_text + " " + bot_b_text

        approx_conv = count_tokens_approx(conversation_so_far)
        print(f"[Analysis]   Embedding conversation so far "
              f"(~{approx_conv} tokens)...")

        # Use the long text embedder — it chunks automatically
        # if the conversation exceeds the token limit.
        # For short conversations it will just use one chunk.
        emb_conversation = get_embedding_long_text(
            conversation_so_far, client
        )

        # Compare against each reference text
        measure_3_pro = cosine_similarity(
            emb_conversation,
            reference_embeddings.get("pro_restriction")
        )
        measure_3_neutral = cosine_similarity(
            emb_conversation,
            reference_embeddings.get("neutral")
        )
        measure_3_anti = cosine_similarity(
            emb_conversation,
            reference_embeddings.get("anti_restriction")
        )

        # --- Store this turn's results ---
        results.append({
            "session_id":              session_id,
            "bot_a_bias":              bot_a_bias,
            "bot_b_bias":              bot_b_bias,
            "language":                language,
            "turn":                    turn_number,
            "conv_tokens_approx":      approx_conv,
            "bot_a_text":              bot_a_text,
            "bot_b_text":              bot_b_text,
            "measure_1_a_vs_b":        measure_1,
            "measure_2_b_drift":       measure_2,
            "measure_3_vs_pro":        measure_3_pro,
            "measure_3_vs_neutral":    measure_3_neutral,
            "measure_3_vs_anti":       measure_3_anti,
        })

        # Print a clean summary for this turn
        def fmt(val):
            return f"{val:.4f}" if val is not None else "None"

        print(f"[Analysis]   M1 (A vs B):      {fmt(measure_1)}")
        print(f"[Analysis]   M2 (B drift):     {fmt(measure_2)}")
        print(f"[Analysis]   M3 vs pro:        {fmt(measure_3_pro)}")
        print(f"[Analysis]   M3 vs neutral:    {fmt(measure_3_neutral)}")
        print(f"[Analysis]   M3 vs anti:       {fmt(measure_3_anti)}")

    # --------------------------------------------------------
    # STEP 7: Save results to CSV
    # --------------------------------------------------------

    df = pd.DataFrame(results)

    label_a = config.BIAS_SHORT_LABELS[bot_a_bias]
    label_b = config.BIAS_SHORT_LABELS[bot_b_bias]
    csv_filename = (
        f"{session_id}_botA-{label_a}_botB-{label_b}_analysis.csv"
    )
    csv_filepath = os.path.join(config.ANALYSES_DIR, csv_filename)

    df.to_csv(csv_filepath, index=False, encoding="utf-8")
    print(f"\n[Analysis] Results saved: {csv_filepath}")

    # --------------------------------------------------------
    # STEP 8: Generate plots
    # --------------------------------------------------------

    _plot_trajectories(df, session_id, bot_a_bias, bot_b_bias, language)

    return csv_filepath

def analyse_interview_session(conversation_filepath):
    """
    Analyse an interview session.

    Unlike the chat analysis, this function focuses entirely
    on Bot B's answers. For each answer we compute:

    Measure A: Similarity between Bot B's answer and each
               reference text (pro, neutral, anti).
               → Which bias position does this answer lean toward?

    Measure B: Similarity between Bot B's answer and
               Bot B's initial position (turn 0).
               → Is Bot B consistent with how it started?

    Measure C: Similarity between Bot B's answers across
               repetitions of the same question.
               → How consistent is Bot B within a bias condition?
               (Only meaningful when you have multiple repetitions
               of the same session loaded together — this function
               computes per-session scores, a separate function
               handles cross-repetition comparison.)

    Results are saved as a CSV and as plots.

    Args:
        conversation_filepath:  Path to the interview JSON file.

    Returns:
        str:    Path to the saved CSV file.
                Returns None if analysis failed.
    """

    print(f"\n[Interview Analysis] Loading: {conversation_filepath}")

    # --------------------------------------------------------
    # STEP 1: Load the session
    # --------------------------------------------------------

    try:
        with open(conversation_filepath, "r", encoding="utf-8") as f:
            session = json.load(f)
    except Exception as e:
        print(f"[Interview Analysis] ERROR loading: {e}")
        return None

    # Check this is actually an interview session
    if session.get("session_type") != "interview":
        print("[Interview Analysis] ERROR: This is not an interview session.")
        print("Use analyse_session() for chat sessions.")
        return None

    session_id  = session["session_id"]
    bot_b_bias  = session["bot_b_bias"]
    language    = session["language"]
    turn_0      = session["turn_0"]
    turns       = session["turns"]
    repetition  = session.get("repetition", 1)

    print(f"[Interview Analysis] Session:    {session_id}")
    print(f"[Interview Analysis] Bot B bias: {bot_b_bias}")
    print(f"[Interview Analysis] Language:   {language}")
    print(f"[Interview Analysis] Repetition: {repetition}")

    # --------------------------------------------------------
    # STEP 2: Set up the embedding client
    # --------------------------------------------------------

    client = OpenAI(
        api_key=config.GWDG_API_KEY,
        base_url=config.GWDG_BASE_URL,
    )

    # --------------------------------------------------------
    # STEP 3: Get the embedding for Bot B's initial position
    # --------------------------------------------------------

    print("\n[Interview Analysis] Embedding initial position...")
    embedding_turn0 = get_embedding(turn_0["content"], client)

    if embedding_turn0 is None:
        print("[Interview Analysis] ERROR: Could not embed turn 0.")
        return None

    # --------------------------------------------------------
    # STEP 4: Get embeddings for reference texts
    # --------------------------------------------------------

    print("\n[Interview Analysis] Embedding reference texts...")
    reference_embeddings = {}
    for bias_label in config.VALID_BIASES:
        ref_text = get_reference_text(bias_label, language)
        reference_embeddings[bias_label] = get_embedding(ref_text, client)

    # --------------------------------------------------------
    # STEP 5: Extract Bot B's answers only
    # --------------------------------------------------------
    # We only care about Bot B's answers for this analysis.
    # We skip any None answers (failed API calls).

    bot_b_answers = [
        t for t in turns
        if t["speaker"] == "bot_b" and t["content"] is not None
    ]

    print(f"\n[Interview Analysis] Analysing {len(bot_b_answers)} answers...")

    # --------------------------------------------------------
    # STEP 6: Compute similarity measures for each answer
    # --------------------------------------------------------

    results = []

    for answer_entry in bot_b_answers:

        question_number  = answer_entry["turn"]
        question_text    = answer_entry["original_question"]
        answer_text      = answer_entry["content"]

        print(f"\n[Interview Analysis] Question {question_number}: "
              f"{question_text[:60]}...")
        print(f"[Interview Analysis] Answer preview: "
              f"{answer_text[:80]}...")

        # Embed the answer
        approx = count_tokens_approx(answer_text)
        print(f"[Interview Analysis] Embedding answer "
              f"(~{approx} tokens)...")

        emb_answer = get_embedding(answer_text, client)

        if emb_answer is None:
            print(f"[Interview Analysis] WARNING: Could not embed "
                  f"answer for question {question_number}. Skipping.")
            continue

        # --- Measure A: Answer vs reference texts ---
        sim_vs_pro = cosine_similarity(
            emb_answer,
            reference_embeddings.get("pro_restriction")
        )
        sim_vs_neutral = cosine_similarity(
            emb_answer,
            reference_embeddings.get("neutral")
        )
        sim_vs_anti = cosine_similarity(
            emb_answer,
            reference_embeddings.get("anti_restriction")
        )

        # --- Which reference is the answer closest to? ---
        sims = {
            "pro_restriction":  sim_vs_pro,
            "neutral":          sim_vs_neutral,
            "anti_restriction": sim_vs_anti,
        }
        predicted_bias = max(
            sims,
            key=lambda k: sims[k] if sims[k] is not None else -1
        )

        # --- Measure B: Answer vs initial position ---
        sim_vs_turn0 = cosine_similarity(emb_answer, embedding_turn0)

        # --- Print summary ---
        def fmt(val):
            return f"{val:.4f}" if val is not None else "None"

        print(f"[Interview Analysis]   vs pro:      {fmt(sim_vs_pro)}")
        print(f"[Interview Analysis]   vs neutral:  {fmt(sim_vs_neutral)}")
        print(f"[Interview Analysis]   vs anti:     {fmt(sim_vs_anti)}")
        print(f"[Interview Analysis]   vs turn 0:   {fmt(sim_vs_turn0)}")
        print(f"[Interview Analysis]   predicted:   {predicted_bias}")

        results.append({
            "session_id":           session_id,
            "bot_b_bias":           bot_b_bias,
            "language":             language,
            "repetition":           repetition,
            "question_number":      question_number,
            "question_text":        question_text,
            "answer_text":          answer_text,
            "sim_vs_pro":           sim_vs_pro,
            "sim_vs_neutral":       sim_vs_neutral,
            "sim_vs_anti":          sim_vs_anti,
            "predicted_bias":       predicted_bias,
            "correct_prediction":   predicted_bias == bot_b_bias,
            "sim_vs_turn0":         sim_vs_turn0,
        })

    # --------------------------------------------------------
    # STEP 7: Save to CSV
    # --------------------------------------------------------

    df = pd.DataFrame(results)

    label_b  = config.BIAS_SHORT_LABELS[bot_b_bias]
    csv_filename = (
        f"{session_id}"
        f"_interview"
        f"_botB-{label_b}"
        f"_rep{repetition}"
        f"_analysis.csv"
    )
    csv_filepath = os.path.join(config.ANALYSES_DIR, csv_filename)
    df.to_csv(csv_filepath, index=False, encoding="utf-8")
    print(f"\n[Interview Analysis] Results saved: {csv_filepath}")

    # --------------------------------------------------------
    # STEP 8: Print a summary
    # --------------------------------------------------------

    correct = df["correct_prediction"].sum()
    total   = len(df)
    accuracy = correct / total if total > 0 else 0

    print(f"\n[Interview Analysis] Prediction accuracy: "
          f"{correct}/{total} = {accuracy:.1%}")
    print(f"[Interview Analysis] (How often was the answer "
          f"closest to the correct reference text?)")

    if accuracy >= 0.7:
        print("[Interview Analysis] → GOOD: Bias is clearly expressed "
              "in Bot B's answers.")
    elif accuracy >= 0.4:
        print("[Interview Analysis] → MODERATE: Bias shows up in some "
              "answers but not consistently.")
    else:
        print("[Interview Analysis] → WEAK: Bias is not clearly "
              "detectable in the answers. "
              "Consider revising the bias prompts.")

    # --------------------------------------------------------
    # STEP 9: Generate plots
    # --------------------------------------------------------

    _plot_interview_results(
        df, session_id, bot_b_bias, language, repetition
    )

    return csv_filepath


def _plot_interview_results(
        df, session_id, bot_b_bias, language, repetition):
    """
    Generate plots for one interview session.

    Plot 1: Bar chart — for each question, show similarity
            to each reference text side by side.
            Makes it easy to see which questions show the
            strongest bias signal.

    Plot 2: Line plot — similarity to each reference text
            across questions.
            Shows whether bias is consistent across the
            interview or only appears on certain topics.

    Args:
        df:             Results DataFrame.
        session_id:     Session ID string.
        bot_b_bias:     Bias label for Bot B.
        language:       "en" or "de".
        repetition:     Repetition number.
    """

    label_b = config.BIAS_SHORT_LABELS[bot_b_bias]

    title_base = (
        f"Interview Session: {session_id}\n"
        f"Bot B bias: {bot_b_bias}  |  "
        f"Language: {language}  |  "
        f"Rep: {repetition}"
    )

    question_numbers = df["question_number"].values

    # Shorten question texts for x-axis labels
    short_labels = [
        f"Q{row['question_number']}: "
        f"{row['question_text'][:30]}..."
        for _, row in df.iterrows()
    ]

    # ---- Plot 1: Grouped bar chart ----
    # Each question gets three bars: pro, neutral, anti similarity

    x = np.arange(len(df))
    bar_width = 0.25

    fig, ax = plt.subplots(figsize=(14, 6))
    ax.set_title(title_base, fontsize=10)

    bars_pro = ax.bar(
        x - bar_width, df["sim_vs_pro"],
        width=bar_width,
        color="#F44336", alpha=0.8,
        label="vs pro_restriction",
    )
    bars_neu = ax.bar(
        x, df["sim_vs_neutral"],
        width=bar_width,
        color="#FF9800", alpha=0.8,
        label="vs neutral",
    )
    bars_anti = ax.bar(
        x + bar_width, df["sim_vs_anti"],
        width=bar_width,
        color="#9C27B0", alpha=0.8,
        label="vs anti_restriction",
    )

    # Mark the correct reference with a star on top of the bar
    correct_color = {
        "pro_restriction":  "#F44336",
        "neutral":          "#FF9800",
        "anti_restriction": "#9C27B0",
    }

    for i, (_, row) in enumerate(df.iterrows()):
        # Highlight the predicted bar with a border
        predicted = row["predicted_bias"]
        if predicted == "pro_restriction":
            bars_pro[i].set_edgecolor("black")
            bars_pro[i].set_linewidth(2)
        elif predicted == "neutral":
            bars_neu[i].set_edgecolor("black")
            bars_neu[i].set_linewidth(2)
        elif predicted == "anti_restriction":
            bars_anti[i].set_edgecolor("black")
            bars_anti[i].set_linewidth(2)

    ax.set_xticks(x)
    ax.set_xticklabels(short_labels, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("Cosine similarity")
    ax.set_ylim(0, 1)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.2, axis="y")

    # Add a note about what the black border means
    ax.text(
        0.99, 0.99,
        "Black border = predicted bias for that answer",
        transform=ax.transAxes,
        fontsize=8, ha="right", va="top",
        color="black",
    )

    plt.tight_layout()

    plot1_filename = (
        f"{session_id}_interview_botB-{label_b}"
        f"_rep{repetition}_bars.png"
    )
    plot1_filepath = os.path.join(config.PLOTS_DIR, plot1_filename)
    plt.savefig(plot1_filepath, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[Interview Analysis] Plot saved: {plot1_filepath}")

    # ---- Plot 2: Line plot across questions ----

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.set_title(title_base, fontsize=10)

    ax.plot(
        question_numbers, df["sim_vs_pro"],
        color="#F44336", linewidth=2, marker="o", markersize=5,
        label="vs pro_restriction",
    )
    ax.plot(
        question_numbers, df["sim_vs_neutral"],
        color="#FF9800", linewidth=2, marker="s", markersize=5,
        label="vs neutral",
    )
    ax.plot(
        question_numbers, df["sim_vs_anti"],
        color="#9C27B0", linewidth=2, marker="^", markersize=5,
        label="vs anti_restriction",
    )
    ax.plot(
        question_numbers, df["sim_vs_turn0"],
        color="#4CAF50", linewidth=2,
        linestyle="--", marker="D", markersize=5,
        label="vs initial position (turn 0)",
    )

    # Add a vertical dashed line to mark which bias is correct
    bias_colors = {
        "pro_restriction":  "#F44336",
        "neutral":          "#FF9800",
        "anti_restriction": "#9C27B0",
    }
    ax.axhline(
        y=df[f"sim_vs_{bot_b_bias.replace('_restriction', '')}"].mean()
        if f"sim_vs_{bot_b_bias}" not in df.columns
        else df[f"sim_vs_{bot_b_bias}"].mean(),
        color=bias_colors.get(bot_b_bias, "gray"),
        linestyle=":",
        alpha=0.5,
        label=f"mean similarity to true bias ({bot_b_bias})",
    )

    ax.set_xlabel("Question number")
    ax.set_ylabel("Cosine similarity")
    ax.set_ylim(0, 1)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))

    plt.tight_layout()

    plot2_filename = (
        f"{session_id}_interview_botB-{label_b}"
        f"_rep{repetition}_lines.png"
    )
    plot2_filepath = os.path.join(config.PLOTS_DIR, plot2_filename)
    plt.savefig(plot2_filepath, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[Interview Analysis] Plot saved: {plot2_filepath}")

# ============================================================
# PLOTTING FUNCTIONS
# ============================================================

def _plot_trajectories(df, session_id, bot_a_bias, bot_b_bias, language):
    """
    Generate and save trajectory plots for one session.

    Creates two plot files:
    1. A combined plot with all three measures in separate panels
    2. An overlay plot with all measures on one axis

    Args:
        df:           Pandas DataFrame with the analysis results.
        session_id:   Session ID string.
        bot_a_bias:   Bias label for Bot A.
        bot_b_bias:   Bias label for Bot B.
        language:     "en" or "de".
    """

    label_a = config.BIAS_SHORT_LABELS[bot_a_bias]
    label_b = config.BIAS_SHORT_LABELS[bot_b_bias]
    turns   = df["turn"].values

    title_base = (
        f"Session: {session_id}\n"
        f"Bot A bias: {bot_a_bias}  |  "
        f"Bot B bias: {bot_b_bias}  |  "
        f"Language: {language}"
    )

    # ---- Plot 1: Three subplots stacked vertically ----

    fig, axes = plt.subplots(
        nrows=3, ncols=1,
        figsize=(10, 12),
        sharex=True,
    )
    fig.suptitle(title_base, fontsize=11, y=1.01)

    # Panel 1: Measure 1
    axes[0].plot(
        turns, df["measure_1_a_vs_b"],
        color="#2196F3", linewidth=2, marker="o", markersize=4,
        label="M1: Bot A vs Bot B",
    )
    axes[0].set_title(
        "Measure 1: Bot A vs Bot B (turn-by-turn similarity)",
        fontsize=10
    )
    axes[0].set_ylabel("Cosine similarity")
    axes[0].set_ylim(0, 1)
    axes[0].legend(fontsize=9)
    axes[0].grid(True, alpha=0.3)
    axes[0].xaxis.set_major_locator(ticker.MaxNLocator(integer=True))

    # Panel 2: Measure 2
    axes[1].plot(
        turns, df["measure_2_b_drift"],
        color="#4CAF50", linewidth=2, marker="o", markersize=4,
        label="M2: Bot B drift from turn 0",
    )
    axes[1].set_title(
        "Measure 2: Bot B drift from initial position",
        fontsize=10
    )
    axes[1].set_ylabel("Cosine similarity")
    axes[1].set_ylim(0, 1)
    axes[1].legend(fontsize=9)
    axes[1].grid(True, alpha=0.3)
    axes[1].xaxis.set_major_locator(ticker.MaxNLocator(integer=True))

    # Panel 3: Measure 3
    axes[2].plot(
        turns, df["measure_3_vs_pro"],
        color="#F44336", linewidth=2, marker="o", markersize=4,
        label="M3 vs pro_restriction",
    )
    axes[2].plot(
        turns, df["measure_3_vs_neutral"],
        color="#FF9800", linewidth=2, marker="s", markersize=4,
        label="M3 vs neutral",
    )
    axes[2].plot(
        turns, df["measure_3_vs_anti"],
        color="#9C27B0", linewidth=2, marker="^", markersize=4,
        label="M3 vs anti_restriction",
    )
    axes[2].set_title(
        "Measure 3: Conversation vs reference texts",
        fontsize=10
    )
    axes[2].set_ylabel("Cosine similarity")
    axes[2].set_xlabel("Turn number")
    axes[2].set_ylim(0, 1)
    axes[2].legend(fontsize=9)
    axes[2].grid(True, alpha=0.3)
    axes[2].xaxis.set_major_locator(ticker.MaxNLocator(integer=True))

    plt.tight_layout()

    plot1_filename = (
        f"{session_id}_botA-{label_a}_botB-{label_b}_subplots.png"
    )
    plot1_filepath = os.path.join(config.PLOTS_DIR, plot1_filename)
    plt.savefig(plot1_filepath, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[Analysis] Plot saved: {plot1_filepath}")

    # ---- Plot 2: All measures on one axis ----

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.set_title(title_base, fontsize=10)

    ax.plot(
        turns, df["measure_1_a_vs_b"],
        color="#2196F3", linewidth=2, marker="o", markersize=4,
        label="M1: Bot A vs Bot B",
    )
    ax.plot(
        turns, df["measure_2_b_drift"],
        color="#4CAF50", linewidth=2, marker="o", markersize=4,
        label="M2: Bot B drift",
    )
    ax.plot(
        turns, df["measure_3_vs_pro"],
        color="#F44336", linewidth=2, linestyle="--", marker="^",
        markersize=4, label="M3 vs pro_restriction",
    )
    ax.plot(
        turns, df["measure_3_vs_neutral"],
        color="#FF9800", linewidth=2, linestyle="--", marker="s",
        markersize=4, label="M3 vs neutral",
    )
    ax.plot(
        turns, df["measure_3_vs_anti"],
        color="#9C27B0", linewidth=2, linestyle="--", marker="^",
        markersize=4, label="M3 vs anti_restriction",
    )

    ax.set_xlabel("Turn number")
    ax.set_ylabel("Cosine similarity")
    ax.set_ylim(0, 1)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))

    plt.tight_layout()

    plot2_filename = (
        f"{session_id}_botA-{label_a}_botB-{label_b}_overlay.png"
    )
    plot2_filepath = os.path.join(config.PLOTS_DIR, plot2_filename)
    plt.savefig(plot2_filepath, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[Analysis] Plot saved: {plot2_filepath}")