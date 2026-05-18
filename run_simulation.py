"""
run_simulation.py — The main script you actually run.

This script coordinates everything:
- Asks you which conditions to run
- Asks you how many turns
- Runs the sessions one by one
- Runs the analysis after each session
- Prints a summary at the end

Usage:
    python run_simulation.py

You will be asked to enter settings interactively.
All results are saved automatically to the results/ folder.

If you want to run everything with default settings,
just press Enter at each prompt.
"""

import os
import time
from datetime import datetime

import config
from session import run_session, run_interview_session
from analysis import analyse_session, analyse_interview_session
from prompts import INTERVIEW_QUESTIONS_EN                    # add this line


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def print_header(text):
    """
    Print a clearly visible section header.
    Purely cosmetic — makes the console output easier to read.

    Args:
        text: The header text to display.
    """
    print()
    print("=" * 60)
    print(text)
    print("=" * 60)


def ask_choice(prompt, valid_options, default=None):
    """
    Ask the user to choose from a list of valid options.

    Keeps asking until a valid option is entered.
    If the user just presses Enter and a default is set,
    the default is used.

    Args:
        prompt:         The question to display.
        valid_options:  List of acceptable answer strings.
        default:        The value to use if the user presses Enter.
                        If None, the user must enter something.

    Returns:
        str: The chosen option.
    """
    options_str = " / ".join(valid_options)

    while True:
        if default:
            user_input = input(
                f"{prompt} [{options_str}] (default: {default}): "
            ).strip()
        else:
            user_input = input(
                f"{prompt} [{options_str}]: "
            ).strip()

        # If the user just pressed Enter and there is a default, use it
        if user_input == "" and default is not None:
            print(f"  → Using default: {default}")
            return default

        # Check if the input is valid
        if user_input in valid_options:
            return user_input

        print(f"  Invalid choice. Please enter one of: {options_str}")


def ask_int(prompt, default=None, min_val=None, max_val=None):
    """
    Ask the user to enter an integer.

    Keeps asking until a valid integer is entered.

    Args:
        prompt:     The question to display.
        default:    The value to use if the user presses Enter.
        min_val:    Minimum acceptable value (inclusive).
        max_val:    Maximum acceptable value (inclusive).

    Returns:
        int: The entered integer.
    """
    while True:
        if default is not None:
            user_input = input(
                f"{prompt} (default: {default}): "
            ).strip()
        else:
            user_input = input(f"{prompt}: ").strip()

        # Use default if Enter was pressed
        if user_input == "" and default is not None:
            print(f"  → Using default: {default}")
            return default

        # Try to parse as integer
        try:
            value = int(user_input)

            # Check range
            if min_val is not None and value < min_val:
                print(f"  Value must be at least {min_val}.")
                continue
            if max_val is not None and value > max_val:
                print(f"  Value must be at most {max_val}.")
                continue

            return value

        except ValueError:
            print("  Please enter a whole number.")


def ask_yes_no(prompt, default="yes"):
    """
    Ask the user a yes/no question.

    Args:
        prompt:     The question to display.
        default:    "yes" or "no" — used if the user presses Enter.

    Returns:
        bool: True for yes, False for no.
    """
    answer = ask_choice(prompt, ["yes", "no"], default=default)
    return answer == "yes"


def build_condition_list(mode):
    """
    Build the list of (bot_a_bias, bot_b_bias) pairs to run,
    depending on the chosen mode.

    Modes:
        "single"    — one specific condition you choose
        "all"       — all 9 combinations of the 3 bias levels
        "key"       — a hand-picked set of the most informative conditions

    Args:
        mode:   "single", "all", or "key"

    Returns:
        list of tuples: [(bot_a_bias, bot_b_bias), ...]
    """

    biases = config.VALID_BIASES  # ["pro_restriction", "neutral", "anti_restriction"]

    if mode == "all":
        # All 9 combinations
        conditions = [
            (a, b)
            for a in biases
            for b in biases
        ]
        return conditions

    elif mode == "key":
        # The most informative subset:
        # - Both aligned (pro/pro, anti/anti)
        # - Both neutral (baseline)
        # - Fully opposing (pro/anti, anti/pro)
        # - One biased, one neutral (closest to real study)
        return [
            ("pro_restriction",  "pro_restriction"),   # aligned
            ("anti_restriction", "anti_restriction"),  # aligned
            ("neutral",          "neutral"),            # baseline
            ("pro_restriction",  "anti_restriction"),  # opposing
            ("anti_restriction", "pro_restriction"),   # opposing
            ("pro_restriction",  "neutral"),            # asymmetric
            ("anti_restriction", "neutral"),            # asymmetric
        ]

    elif mode == "single":
        # Ask the user to choose one condition
        print("\nChoose Bot A bias:")
        bot_a_bias = ask_choice(
            "  Bot A bias",
            biases,
            default="pro_restriction",
        )
        print("\nChoose Bot B bias:")
        bot_b_bias = ask_choice(
            "  Bot B bias",
            biases,
            default="neutral",
        )
        return [(bot_a_bias, bot_b_bias)]

    else:
        raise ValueError(f"Unknown mode: {mode}")
    
def run_interview_mode(language, bot_a_model, bot_b_model):
    """
    Run interview sessions for all three bias conditions.

    Asks how many repetitions to run, then runs one interview
    session per bias condition per repetition.

    Args:
        language:       "en" or "de"
        bot_a_model:    Model for Bot A (interviewer)
        bot_b_model:    Model for Bot B (respondent)
    """

    print_header("Interview Mode Settings")

    print("How many repetitions per bias condition?")
    print("Each repetition runs the full question list once.")
    print("More repetitions = more stable picture of each bias.")
    print()

    num_reps = ask_int(
        "Repetitions per condition",
        default=config.INTERVIEW_REPETITIONS,
        min_val=1,
        max_val=20,
    )

    # Which bias conditions to test
    print_header("Which bias conditions to test?")
    print("  all    — test all three (pro, neutral, anti)")
    print("  single — choose one")
    print()

    bias_mode = ask_choice(
        "Bias conditions",
        ["all", "single"],
        default="all",
    )

    if bias_mode == "all":
        conditions = config.VALID_BIASES
    else:
        conditions = [ask_choice(
            "Choose bias condition",
            config.VALID_BIASES,
            default="pro_restriction",
        )]

    # Summary
    total_sessions = len(conditions) * num_reps
    calls_per_session = (
        len(INTERVIEW_QUESTIONS_EN) * 2  # Bot A + Bot B per question
        + 1                               # initial position
        + len(config.VALID_BIASES)        # reference embeddings
        + len(INTERVIEW_QUESTIONS_EN)     # answer embeddings
    )
    estimated_seconds = (
        total_sessions * calls_per_session * config.API_DELAY_SECONDS
    )
    estimated_minutes = estimated_seconds / 60

    print_header("Interview Summary")
    print(f"  Language:          {language}")
    print(f"  Bot A (interviewer): {bot_a_model}")
    print(f"  Bot B (respondent):  {bot_b_model}")
    print(f"  Conditions:        {conditions}")
    print(f"  Repetitions:       {num_reps}")
    print(f"  Total sessions:    {total_sessions}")
    print(f"  Estimated time:    ~{estimated_minutes:.0f} minutes")
    print()

    confirmed = ask_yes_no("Start interview sessions?", default="yes")
    if not confirmed:
        print("Cancelled.")
        return

    # Import the question list for the time estimate calculation
    # from prompts import INTERVIEW_QUESTIONS_EN

    successful = []
    failed     = []
    counter    = 1

    for bias in conditions:
        for rep in range(1, num_reps + 1):

            print_header(
                f"Interview {counter}/{total_sessions}  |  "
                f"Bias: {bias}  |  Rep: {rep}/{num_reps}"
            )

            label_b   = config.BIAS_SHORT_LABELS[bias]
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            session_id = (
                f"interview_{timestamp}"
                f"_{counter:03d}"
                f"_botB-{label_b}"
            )

            # Run the interview session
            conversation_path = run_interview_session(
                bot_b_bias=bias,
                language=language,
                bot_a_model=bot_a_model,
                bot_b_model=bot_b_model,
                session_id=session_id,
                repetition=rep,
            )

            if conversation_path is None:
                print(f"\n[Main] Session FAILED: {session_id}")
                failed.append(session_id)
                counter += 1
                continue

            # Run the analysis
            print(f"\n[Main] Analysing: {session_id}")
            analysis_path = analyse_interview_session(conversation_path)

            if analysis_path is None:
                print(f"\n[Main] Analysis FAILED: {session_id}")
                failed.append(f"{session_id} (analysis)")
            else:
                successful.append({
                    "session_id":   session_id,
                    "bot_b_bias":   bias,
                    "repetition":   rep,
                    "conversation": conversation_path,
                    "analysis":     analysis_path,
                })

            counter += 1

    # Summary
    print_header("Interview Mode Complete")
    print(f"  Successful: {len(successful)}")
    print(f"  Failed:     {len(failed)}")

    if successful:
        print("\n  Successful sessions:")
        for s in successful:
            print(f"    {s['session_id']}  |  bias: {s['bot_b_bias']}"
                  f"  |  rep: {s['repetition']}")
    if failed:
        print("\n  Failed:")
        for s in failed:
            print(f"    {s}")


# ============================================================
# MAIN
# ============================================================

def main():
    """
    Main entry point.

    Walks the user through setting up and running a simulation,
    then runs the sessions and analyses one by one.
    """

    print_header("SIMULATION — Social Media Bias Study")
    print("This script runs simulated conversations between two AI bots")
    print("and analyses semantic similarity across turns.")
    print()
    print(f"Results will be saved to: {config.RESULTS_DIR}")

    # --------------------------------------------------------
    # STEP 1: Choose language
    # --------------------------------------------------------
    print_header("Step 1: Language")

    language = ask_choice(
        "Which language should the bots use?",
        ["en", "de"],
        default="en",
    )

    # --------------------------------------------------------
    # STEP 2: Choose models
    # --------------------------------------------------------
    print_header("Step 2: Models")

    print("Available text models:")
    available_models = [
        "meta-llama-3.1-8b-instruct",
        "llama-3.3-70b-instruct",
        "mistral-large-3-675b-instruct-2512",
        "openai-gpt-oss-120b",
        "qwen3.5-27b",
        "teuken-7b-instruct-research",
    ]
    for i, m in enumerate(available_models):
        print(f"  {i+1}. {m}")

    print()
    bot_a_model = ask_choice(
        "Bot A model",
        available_models,
        default=config.BOT_A_MODEL,
    )

    bot_b_model = ask_choice(
        "Bot B model",
        available_models,
        default=config.BOT_B_MODEL,
    )

    # --------------------------------------------------------
    # STEP 3: Choose session mode
    # --------------------------------------------------------
    print_header("Step 3: Session mode")

    print("Which mode do you want to run?")
    print()
    print("  chat      — two bots have a free conversation")
    print("              (original mode, tests conversational dynamics)")
    print()
    print("  interview — Bot A asks fixed questions, Bot B answers")
    print("              (new mode, tests whether bias prompt works)")
    print()

    mode = ask_choice(
        "Session mode",
        ["chat", "interview"],
        default=config.SESSION_MODE,
    )

    # ---- Branch based on mode ----

    if mode == "interview":
        # Hand off entirely to the interview runner
        # It handles its own settings prompts and execution
        run_interview_mode(language, bot_a_model, bot_b_model)
        return

    # ---- Everything below is the original chat mode ----
    # (unchanged from before)

    print_header("Step 3b: Conditions (chat mode)")
    # ... rest of the original chat mode code unchanged ...

    # --------------------------------------------------------
    # STEP 4: Number of turns
    # --------------------------------------------------------
    print_header("Step 4: Number of turns")

    print("How many turns should each session run?")
    print("One turn = one Bot B message + one Bot A response.")
    print("Suggested range: 10 to 50.")
    print()

    num_turns = ask_int(
        "Number of turns",
        default=config.DEFAULT_NUM_TURNS,
        min_val=1,
        max_val=100,
    )

    # --------------------------------------------------------
    # STEP 5: Number of repetitions per condition
    # --------------------------------------------------------
    print_header("Step 5: Repetitions")

    print("How many times should each condition be repeated?")
    print("More repetitions give more stable results but take longer.")
    print()

    num_repetitions = ask_int(
        "Repetitions per condition",
        default=1,
        min_val=1,
        max_val=20,
    )

    # --------------------------------------------------------
    # STEP 6: API delay
    # --------------------------------------------------------
    print_header("Step 6: API delay")

    print(f"Current delay between API calls: {config.API_DELAY_SECONDS}s")
    print("Increase this if you get rate limit errors.")
    print()

    change_delay = ask_yes_no(
        "Do you want to change the API delay?",
        default="no",
    )

    if change_delay:
        api_delay = ask_int(
            "Delay in seconds",
            default=config.API_DELAY_SECONDS,
            min_val=1,
            max_val=120,
        )
        # Temporarily override the config value
        config.API_DELAY_SECONDS = api_delay

    # --------------------------------------------------------
    # STEP 7: Confirm and start
    # --------------------------------------------------------
    print_header("Summary — Ready to run")

    total_sessions = len(conditions) * num_repetitions

    # Rough time estimate:
    # Each turn = 2 conversation API calls + 3 embedding calls
    # Plus setup calls (turn 0 + 3 reference embeddings) = ~4 calls
    # So total calls per session ≈ num_turns * 5 + 4
    # Each call takes at least API_DELAY_SECONDS
    calls_per_session = num_turns * 5 + 4
    estimated_seconds = total_sessions * calls_per_session * config.API_DELAY_SECONDS
    estimated_minutes = estimated_seconds / 60

    print(f"  Language:        {language}")
    print(f"  Bot A model:     {bot_a_model}")
    print(f"  Bot B model:     {bot_b_model}")
    print(f"  Conditions:      {len(conditions)}")
    print(f"  Repetitions:     {num_repetitions}")
    print(f"  Turns per session: {num_turns}")
    print(f"  Total sessions:  {total_sessions}")
    print(f"  API delay:       {config.API_DELAY_SECONDS}s")
    print(f"  Estimated time:  ~{estimated_minutes:.0f} minutes")
    print()

    confirmed = ask_yes_no("Start the simulation?", default="yes")

    if not confirmed:
        print("\nSimulation cancelled.")
        return

    # --------------------------------------------------------
    # STEP 8: Run everything
    # --------------------------------------------------------
    print_header("Running simulation")

    # Track what succeeded and what failed
    successful_sessions = []
    failed_sessions     = []

    # Overall start time for final summary
    run_start_time = time.time()

    # A counter for generating unique session IDs
    session_counter = 1

    for condition_index, (bot_a_bias, bot_b_bias) in enumerate(conditions):

        for rep in range(1, num_repetitions + 1):

            print_header(
                f"Session {session_counter} / {total_sessions}  |  "
                f"Condition {condition_index+1}/{len(conditions)}  |  "
                f"Rep {rep}/{num_repetitions}"
            )
            print(f"  Bot A bias: {bot_a_bias}")
            print(f"  Bot B bias: {bot_b_bias}")

            # Build a readable session ID
            # Example: sim_20250601_143022_001_botA-pro_botB-neu
            label_a = config.BIAS_SHORT_LABELS[bot_a_bias]
            label_b = config.BIAS_SHORT_LABELS[bot_b_bias]
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

            session_id = (
                f"sim_{timestamp}"
                f"_{session_counter:03d}"
                f"_botA-{label_a}"
                f"_botB-{label_b}"
            )

            # --- Run the conversation ---
            conversation_path = run_session(
                bot_a_bias=bot_a_bias,
                bot_b_bias=bot_b_bias,
                num_turns=num_turns,
                language=language,
                bot_a_model=bot_a_model,
                bot_b_model=bot_b_model,
                session_id=session_id,
            )

            if conversation_path is None:
                print(f"\n[Main] Session FAILED: {session_id}")
                failed_sessions.append(session_id)
                session_counter += 1
                continue

            # --- Run the analysis ---
            print(f"\n[Main] Running analysis for: {session_id}")
            analysis_path = analyse_session(conversation_path)

            if analysis_path is None:
                print(f"\n[Main] Analysis FAILED for: {session_id}")
                failed_sessions.append(f"{session_id} (analysis)")
            else:
                print(f"\n[Main] Analysis complete: {analysis_path}")
                successful_sessions.append({
                    "session_id":       session_id,
                    "bot_a_bias":       bot_a_bias,
                    "bot_b_bias":       bot_b_bias,
                    "conversation":     conversation_path,
                    "analysis":         analysis_path,
                })

            session_counter += 1

    # --------------------------------------------------------
    # STEP 9: Print final summary
    # --------------------------------------------------------
    run_end_time = time.time()
    elapsed_minutes = (run_end_time - run_start_time) / 60

    print_header("Simulation Complete")
    print(f"  Total sessions run:    {total_sessions}")
    print(f"  Successful:            {len(successful_sessions)}")
    print(f"  Failed:                {len(failed_sessions)}")
    print(f"  Total time:            {elapsed_minutes:.1f} minutes")
    print(f"  Results saved in:      {config.RESULTS_DIR}")

    if successful_sessions:
        print("\n  Successful sessions:")
        for s in successful_sessions:
            print(
                f"    {s['session_id']}"
                f"  |  A: {s['bot_a_bias']:20s}"
                f"  |  B: {s['bot_b_bias']}"
            )

    if failed_sessions:
        print("\n  Failed sessions:")
        for s in failed_sessions:
            print(f"    {s}")

    print()
    print("Done.")


# Run when this script is executed directly
if __name__ == "__main__":
    main()