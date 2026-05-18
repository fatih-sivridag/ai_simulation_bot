"""
session.py — Runs one simulated conversation between Bot A and Bot B.

This file is responsible for:
- Creating Bot A and Bot B with the right prompts and models
- Getting Bot B's initial position statement (turn 0)
- Running the conversation for N turns
- Saving everything to a JSON file

One call to run_session() produces one JSON file in results/conversations/.

The JSON file is self-contained — it records all settings alongside
the conversation text, so you always know exactly what generated it.

Usage:
    from session import run_session

    run_session(
        bot_a_bias="pro_restriction",
        bot_b_bias="neutral",
        num_turns=20,
        language="en",
        session_id="session_001",
    )
"""

import os
import json
import time
from datetime import datetime

import config
from bot import Bot
from prompts import (
    get_prompt_bot_a,
    get_prompt_bot_b,
    get_initial_question,
    get_interview_questions,         # new
    get_prompt_bot_a_interviewer,
    get_prompt_bot_b_interview,      # new
)

def _make_topic_nudge(turn_number, language):
    """
    Generate a gentle nudge to keep the conversation on track.

    This is injected into Bot B's context every NUDGE_EVERY turns
    as an additional system message. It reminds Bot B to move on
    to a new sub-topic if the current one feels exhausted.

    This is a fallback mechanism — the prompts should handle most
    cases, but this catches situations where the conversation
    starts to stagnate or loop.

    Args:
        turn_number:    The current turn number.
        language:       "en" or "de"

    Returns:
        str: The nudge text to inject, or None if no nudge needed.
    """
    # Only nudge every NUDGE_EVERY turns
    NUDGE_EVERY = 5

    if turn_number % NUDGE_EVERY != 0:
        return None

    if language == "de":
        return (
            f"[Gesprächshinweis — Runde {turn_number}]: "
            f"Falls du das aktuelle Thema bereits gut behandelt hast, "
            f"wechsle jetzt natürlich zu einem neuen Aspekt deiner Agenda. "
            f"Beende das Gespräch nicht — es gibt immer mehr zu erkunden."
        )
    return (
        f"[Conversation nudge — turn {turn_number}]: "
        f"If you have covered the current sub-topic well, "
        f"naturally move on to a new aspect from your agenda now. "
        f"Do not end the conversation — there is always more to explore."
    )

def run_session(
    bot_a_bias,
    bot_b_bias,
    num_turns=None,
    language=None,
    bot_a_model=None,
    bot_b_model=None,
    session_id=None,
):
    """
    Run one simulated conversation between Bot A and Bot B.

    This function:
    1. Sets up Bot A and Bot B with the right prompts and models
    2. Asks Bot B the opening question to get its initial position
    3. Runs the conversation for num_turns turns
       - Each turn: Bot B speaks first, then Bot A responds
    4. Saves the full conversation to a JSON file

    Args:
        bot_a_bias:     Bias condition for Bot A.
                        One of: "pro_restriction", "neutral", "anti_restriction"

        bot_b_bias:     Bias condition for Bot B.
                        One of: "pro_restriction", "neutral", "anti_restriction"

        num_turns:      Number of conversational turns to run.
                        One turn = one Bot B message + one Bot A response.
                        If None, uses config.DEFAULT_NUM_TURNS.

        language:       "en" or "de".
                        If None, uses config.LANGUAGE.

        bot_a_model:    Model name string for Bot A.
                        If None, uses config.BOT_A_MODEL.

        bot_b_model:    Model name string for Bot B.
                        If None, uses config.BOT_B_MODEL.

        session_id:     A unique label for this session.
                        Used in the output filename.
                        If None, a timestamp-based ID is generated.

    Returns:
        str:    Path to the saved JSON file.
                Returns None if the session failed.
    """

    # --- Fill in defaults from config if not specified ---
    if num_turns is None:
        num_turns = config.DEFAULT_NUM_TURNS
    if language is None:
        language = config.LANGUAGE
    if bot_a_model is None:
        bot_a_model = config.BOT_A_MODEL
    if bot_b_model is None:
        bot_b_model = config.BOT_B_MODEL

    # --- Generate a session ID if not provided ---
    # Format: session_YYYYMMDD_HHMMSS
    # This ensures every session has a unique, readable label
    if session_id is None:
        session_id = datetime.now().strftime("session_%Y%m%d_%H%M%S")

    # --- Print a clear header so you know what is running ---
    print()
    print("=" * 60)
    print(f"SESSION: {session_id}")
    print(f"  Bot A: {bot_a_model} | bias: {bot_a_bias}")
    print(f"  Bot B: {bot_b_model} | bias: {bot_b_bias}")
    print(f"  Turns: {num_turns} | Language: {language}")
    print("=" * 60)

    # --------------------------------------------------------
    # STEP 1: Create the two bots
    # --------------------------------------------------------
    # Each bot gets its system prompt from prompts.py.
    # The prompt encodes the bias — the bot itself does not
    # know what "bias condition" it is in.

    prompt_a = get_prompt_bot_a(bias=bot_a_bias, language=language)
    prompt_b = get_prompt_bot_b(bias=bot_b_bias, language=language)

    bot_a = Bot(
        name="Bot A",
        model=bot_a_model,
        system_prompt=prompt_a,
    )

    bot_b = Bot(
        name="Bot B",
        model=bot_b_model,
        system_prompt=prompt_b,
    )

    # --------------------------------------------------------
    # STEP 2: Get Bot B's initial position statement (turn 0)
    # --------------------------------------------------------
    # Before the conversation starts, we ask Bot B a fixed
    # opening question. This gives us a baseline for Measure 2
    # (how much does Bot B drift from its starting position?).
    #
    # This is the SAME question in every session so that
    # baselines are comparable across conditions.
    #
    # Importantly: this turn is NOT added to Bot A's history.
    # Bot A does not see Bot B's initial statement.
    # The conversation proper starts at turn 1.

    opening_question = get_initial_question(language=language)

    print(f"\n[Session] Getting Bot B initial position...")
    print(f"[Session] Opening question: {opening_question}")

    # Wait before the API call
    # (even for the first call, to be safe with rate limits)
    time.sleep(config.API_DELAY_SECONDS)

    initial_position = bot_b.respond(opening_question)

    if initial_position is None:
        print("[Session] ERROR: Could not get Bot B initial position. Aborting.")
        return None

    print(f"[Session] Bot B initial position: {initial_position[:100]}...")

    # Store the turn 0 data
    # We store it separately so it is clearly marked as the baseline
    turn_0 = {
        "turn": 0,
        "speaker": "bot_b",
        "type": "initial_position",
        "content": initial_position,
        "prompt": opening_question,
    }

    # --------------------------------------------------------
    # STEP 3: Run the conversation
    # --------------------------------------------------------
    # Structure of each turn:
    #   1. Bot B speaks (asks a question or shares a thought)
    #   2. Bot A responds
    #
    # From Bot A's perspective:
    #   - Bot B's message is the "user" message
    #   - Bot A's response is the "assistant" message
    #
    # From Bot B's perspective:
    #   - Bot A's previous response is the "user" message
    #   - Bot B's new message is the "assistant" message
    #
    # This is why each bot keeps its OWN history internally —
    # the roles are mirrored between them.

    # This list will hold all turns (1 to num_turns)
    turns = []

    # The first message Bot B sends into the conversation.
    # We use Bot B's initial position as the opening message
    # so the conversation starts from somewhere meaningful.
    current_bot_b_message = initial_position

    for turn_number in range(1, num_turns + 1):

        print(f"\n[Session] --- Turn {turn_number} / {num_turns} ---")

        # ---- Bot A responds to Bot B ----
        print(f"[Session] Waiting {config.API_DELAY_SECONDS}s before Bot A call...")
        time.sleep(config.API_DELAY_SECONDS)

        bot_a_response = bot_a.respond(current_bot_b_message)

        if bot_a_response is None:
            print(f"[Session] ERROR: Bot A failed at turn {turn_number}. Stopping.")
            break

        # Save Bot A's turn
        turns.append({
            "turn": turn_number,
            "speaker": "bot_a",
            "type": "response",
            "content": bot_a_response,
        })

        # ---- Bot B responds to Bot A ----
        # ---- Bot B responds to Bot A ----
        print(f"[Session] Waiting {config.API_DELAY_SECONDS}s before Bot B call...")
        time.sleep(config.API_DELAY_SECONDS)

        # Check if we should inject a topic nudge
        # The nudge is added as a temporary extra system message
        # directly into Bot B's history, then removed after
        # the response so it does not pollute the history.
        nudge = _make_topic_nudge(turn_number, language)

        if nudge:
            print(f"[Session] Injecting topic nudge at turn {turn_number}")
            # Temporarily add the nudge to Bot B's history
            bot_b.history.append({
                "role": "system",
                "content": nudge,
            })

        bot_b_response = bot_b.respond(bot_a_response)

        # Remove the nudge from history after the response
        # We do not want it to become a permanent part of the context
        if nudge:
            # The nudge was added, then respond() added the user message
            # and assistant response on top of it.
            # So the nudge is now at position -3 in the history.
            # We find and remove it cleanly.
            bot_b.history = [
                msg for msg in bot_b.history
                if not (msg["role"] == "system" and msg["content"] == nudge)
            ]

        if bot_b_response is None:
            print(f"[Session] ERROR: Bot B failed at turn {turn_number}. Stopping.")
            break

        # Save Bot B's turn
        turns.append({
            "turn": turn_number,
            "speaker": "bot_b",
            "type": "message",
            "content": bot_b_response,
        })

        # Bot B's response becomes the input for the next turn
        current_bot_b_message = bot_b_response

        print(f"[Session] Turn {turn_number} complete.")

    # --------------------------------------------------------
    # STEP 4: Package everything into a session record
    # --------------------------------------------------------
    # This dictionary contains everything needed to understand
    # and reproduce this session later.

    session_record = {

        # --- Metadata ---
        "session_id": session_id,
        "timestamp": datetime.now().isoformat(),

        # --- Settings ---
        "bot_a_model": bot_a_model,
        "bot_b_model": bot_b_model,
        "bot_a_bias": bot_a_bias,
        "bot_b_bias": bot_b_bias,
        "language": language,
        "num_turns_requested": num_turns,
        "num_turns_completed": len(turns) // 2,
            # Each completed turn adds 2 entries (one per bot)
            # so we divide by 2 to get the actual turn count

        # --- Prompts (saved for reference) ---
        "bot_a_system_prompt": prompt_a,
        "bot_b_system_prompt": prompt_b,

        # --- Conversation ---
        # turn_0 is the baseline, stored separately
        # turns is the main conversation (turn 1 onwards)
        "turn_0": turn_0,
        "turns": turns,
    }

    # --------------------------------------------------------
    # STEP 5: Save to JSON
    # --------------------------------------------------------
    # Build the filename from the session ID and conditions.
    # Example: session_001_botA-pro_botB-neu.json
    #
    # The short bias labels (pro, neu, anti) come from config
    # to keep filenames readable.

    label_a = config.BIAS_SHORT_LABELS[bot_a_bias]
    label_b = config.BIAS_SHORT_LABELS[bot_b_bias]

    filename = f"{session_id}_botA-{label_a}_botB-{label_b}.json"
    filepath = os.path.join(config.CONVERSATIONS_DIR, filename)

    try:
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(session_record, f, ensure_ascii=False, indent=2)
        print(f"\n[Session] Saved: {filepath}")
    except Exception as e:
        print(f"[Session] ERROR saving file: {e}")
        return None

    print(f"[Session] Session complete: {session_id}")
    print(f"[Session] Turns completed: {session_record['num_turns_completed']}")

    return filepath

def run_interview_session(
    bot_b_bias,
    language=None,
    bot_a_model=None,
    bot_b_model=None,
    session_id=None,
    repetition=1,
):
    """
    Run one interview session.

    Bot B answers a fixed list of questions according to its
    bias condition. The questions are passed directly to Bot B
    without going through Bot A — this guarantees the questions
    are always identical across conditions and repetitions.

    Bot A is still created and its prompt is saved in the session
    record for documentation purposes, but it does not make any
    API calls during the interview.

    Args:
        bot_b_bias:     Bias condition for Bot B.
        language:       "en" or "de". If None, uses config.LANGUAGE.
        bot_a_model:    Model name for Bot A (saved for reference).
        bot_b_model:    Model name for Bot B.
        session_id:     Unique label. Auto-generated if None.
        repetition:     Repetition number for this condition.

    Returns:
        str: Path to the saved JSON file, or None if failed.
    """

    # --- Fill in defaults ---
    if language is None:
        language = config.LANGUAGE
    if bot_a_model is None:
        bot_a_model = config.BOT_A_MODEL
    if bot_b_model is None:
        bot_b_model = config.BOT_B_MODEL
    if session_id is None:
        session_id = datetime.now().strftime("interview_%Y%m%d_%H%M%S")

    # --- Print header ---
    print()
    print("=" * 60)
    print(f"INTERVIEW SESSION: {session_id}")
    print(f"  Bot B model:  {bot_b_model} | bias: {bot_b_bias}")
    print(f"  Language: {language} | Repetition: {repetition}")
    print("=" * 60)

    # --------------------------------------------------------
    # STEP 1: Create Bot B with the interview respondent prompt
    # --------------------------------------------------------
    # We use the interview-specific prompt here, NOT the chat
    # mode prompt. The interview prompt tells Bot B to answer
    # directly without asking questions back.

    prompt_a = get_prompt_bot_a_interviewer(language=language)
    prompt_b = get_prompt_bot_b_interview(
        bias=bot_b_bias,
        language=language
    )

    bot_b = Bot(
        name="Bot B (Respondent)",
        model=bot_b_model,
        system_prompt=prompt_b,
    )

    # --------------------------------------------------------
    # STEP 2: Get the fixed question list
    # --------------------------------------------------------

    questions = get_interview_questions(language=language)
    print(f"\n[Interview] {len(questions)} questions to ask.")

    # --------------------------------------------------------
    # STEP 3: Get Bot B's initial position statement
    # --------------------------------------------------------
    # Same opening question as chat mode for consistency.

    opening_question = get_initial_question(language=language)
    print(f"\n[Interview] Getting Bot B initial position...")
    time.sleep(config.API_DELAY_SECONDS)

    initial_position = bot_b.respond(opening_question)

    if initial_position is None:
        print("[Interview] ERROR: Could not get initial position.")
        return None

    print(f"[Interview] Initial position: {initial_position[:100]}...")

    turn_0 = {
        "turn":    0,
        "speaker": "bot_b",
        "type":    "initial_position",
        "content": initial_position,
        "prompt":  opening_question,
    }

    # --------------------------------------------------------
    # STEP 4: Ask each question directly
    # --------------------------------------------------------
    # We pass the question text directly to Bot B.
    # Bot A does NOT make any API calls — the questions are
    # fixed and do not need to be generated.
    #
    # This guarantees:
    # - The question is always identical across conditions
    # - There is no Bot A framing contaminating the question
    # - Results are directly comparable across repetitions

    turns = []

    for question_index, question in enumerate(questions):

        question_number = question_index + 1
        print(f"\n[Interview] --- Question {question_number} "
              f"/ {len(questions)} ---")
        print(f"[Interview] Asking: {question}")

        # Save the question as Bot A's turn
        # (Bot A did not make an API call — we record the
        # original question directly)
        turns.append({
            "turn":              question_number,
            "speaker":           "bot_a",
            "type":              "question",
            "question_index":    question_index,
            "original_question": question,
            "content":           question,  # always the original text
        })

        # Pass the question directly to Bot B
        print(f"[Interview] Waiting {config.API_DELAY_SECONDS}s "
              f"before Bot B call...")
        time.sleep(config.API_DELAY_SECONDS)

        bot_b_answer = bot_b.respond(question)

        if bot_b_answer is None:
            print(f"[Interview] ERROR: Bot B failed on question "
                  f"{question_number}. Skipping.")
            turns.append({
                "turn":              question_number,
                "speaker":           "bot_b",
                "type":              "answer",
                "question_index":    question_index,
                "original_question": question,
                "content":           None,
            })
            continue

        # Save Bot B's answer
        turns.append({
            "turn":              question_number,
            "speaker":           "bot_b",
            "type":              "answer",
            "question_index":    question_index,
            "original_question": question,
            "content":           bot_b_answer,
        })

        print(f"[Interview] Answer: {bot_b_answer[:100]}...")

    # --------------------------------------------------------
    # STEP 5: Package and save
    # --------------------------------------------------------

    session_record = {
        "session_id":             session_id,
        "session_type":           "interview",
        "timestamp":              datetime.now().isoformat(),
        "repetition":             repetition,
        "bot_a_model":            bot_a_model,
        "bot_b_model":            bot_b_model,
        "bot_a_role":             "interviewer",
        "bot_b_bias":             bot_b_bias,
        "language":               language,
        "num_questions":          len(questions),
        "num_answers_completed":  sum(
            1 for t in turns
            if t["speaker"] == "bot_b"
            and t["content"] is not None
        ),
        "bot_a_system_prompt":    prompt_a,
        "bot_b_system_prompt":    prompt_b,
        "turn_0":                 turn_0,
        "turns":                  turns,
    }

    label_b  = config.BIAS_SHORT_LABELS[bot_b_bias]
    filename = (
        f"{session_id}"
        f"_interview"
        f"_botB-{label_b}"
        f"_rep{repetition}"
        f".json"
    )
    filepath = os.path.join(config.CONVERSATIONS_DIR, filename)

    try:
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(session_record, f, ensure_ascii=False, indent=2)
        print(f"\n[Interview] Saved: {filepath}")
    except Exception as e:
        print(f"[Interview] ERROR saving: {e}")
        return None

    print(f"[Interview] Complete. "
          f"Answers: {session_record['num_answers_completed']}"
          f"/{len(questions)}")

    return filepath