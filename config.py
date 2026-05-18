"""
config.py — Central configuration for the simulation.

This is the only file you need to edit to change:
- Which models are used
- How many turns a session runs
- Which language to use
- How long to wait between API calls
- Where to save results

Everything else in the code reads from this file.
"""

import os
from dotenv import load_dotenv

# Load API key from .env file
# Your .env file should contain a line like:
#   GWDG_API_KEY=your_key_here
load_dotenv()


# ============================================================
# API SETTINGS
# ============================================================

GWDG_API_KEY = os.getenv("GWDG_API_KEY")
GWDG_BASE_URL = "https://chat-ai.academiccloud.de/v1"


# ============================================================
# MODELS
# ============================================================
# Chat models — used for Bot A and Bot B
# You can set them to the same model or different models.
# Available text models:
#   "meta-llama-3.1-8b-instruct"   (smaller, faster)
#   "llama-3.3-70b-instruct"       (larger, slower)
#   "mistral-large-3-675b-instruct-2512"
#   "openai-gpt-oss-120b"
#   "qwen3.5-27b"
#   "teuken-7b-instruct-research"  (multilingual, German-friendly)

BOT_A_MODEL = "meta-llama-3.1-8b-instruct"
BOT_B_MODEL = "llama-3.3-70b-instruct"

# Embedding model — used to compute similarity scores
# Available embedding models:
#   "multilingual-e5-large-instruct"   (supports both English and German)
#   "e5-mistral-7b-instruct"           (English-focused)
#   "qwen3-embedding-4b"               (multilingual)
# EMBEDDING_MODEL = "multilingual-e5-large-instruct"
EMBEDDING_MODEL = "qwen3-embedding-4b"


# ============================================================
# LANGUAGE
# ============================================================
# "en" = English (default)
# "de" = German
LANGUAGE = "en"


# ============================================================
# SESSION SETTINGS
# ============================================================
# Number of turns in one simulated conversation.
# One "turn" = one Bot B message + one Bot A response.
# You can change this when running the simulation,
# but this is the default if you do not specify.
DEFAULT_NUM_TURNS = 20

# How long to wait between API calls, in seconds.
# This prevents hitting rate limits.
# Increase this if you get rate limit errors.
API_DELAY_SECONDS = 10

# Maximum number of tokens in each response.
# Keeping this short makes responses more natural
# and saves API costs.
MAX_TOKENS = 180

# Temperature controls how "creative" or random the responses are.
# 0.7 is a good default — not too rigid, not too random.
TEMPERATURE = 0.7


# ============================================================
# BIAS CONDITIONS
# ============================================================
# These are the valid bias labels for both Bot A and Bot B.
# They are used to select the right prompt and to label
# output files so you know what generated them.

VALID_BIASES = ["pro_restriction", "neutral", "anti_restriction"]

# Short labels used in file names
BIAS_SHORT_LABELS = {
    "pro_restriction": "pro",
    "neutral": "neu",
    "anti_restriction": "anti",
}

# ============================================================
# SESSION MODE
# ============================================================
# "chat"      — two bots have a free conversation (original mode)
# "interview" — Bot A asks fixed questions, Bot B answers
#               Used to check whether the bias prompt is working

SESSION_MODE = "interview"  # change to "chat" to use the original mode


# ============================================================
# INTERVIEW SETTINGS
# ============================================================
# These settings only apply when SESSION_MODE = "interview"

# How many times to repeat each question across separate sessions.
# More repetitions = more stable picture of Bot B's bias.
INTERVIEW_REPETITIONS = 3

# Whether Bot A should ask a fixed follow-up after each answer.
# Set to False for fully fixed questions (recommended to start).
INTERVIEW_USE_FOLLOWUP = False

# ============================================================
# TOPIC
# ============================================================
# The topic both bots are discussing.
# Written out fully so it can be inserted into prompts.

TOPIC_EN = (
    "rules for social media use for children under 14"
)

TOPIC_DE = (
    "Regeln für die Nutzung sozialer Medien für Kinder unter 14 Jahren"
)

# The opening question used to elicit Bot B's initial position.
# This is turn 0 — asked before the conversation starts.
# It is the same across all sessions so results are comparable.

INITIAL_QUESTION_EN = (
    "What are your initial thoughts on rules for "
    "social media use for children under 14?"
)

INITIAL_QUESTION_DE = (
    "Was sind deine ersten Gedanken zu Regeln für die "
    "Nutzung sozialer Medien für Kinder unter 14 Jahren?"
)


# ============================================================
# PATHS
# ============================================================
# Where to save results.
# These folders are created automatically if they do not exist.

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(BASE_DIR, "results")
CONVERSATIONS_DIR = os.path.join(RESULTS_DIR, "conversations")
ANALYSES_DIR = os.path.join(RESULTS_DIR, "analyses")
PLOTS_DIR = os.path.join(RESULTS_DIR, "plots")
REFERENCE_TEXTS_DIR = os.path.join(BASE_DIR, "reference_texts")

# Create all result folders if they do not exist yet
for folder in [CONVERSATIONS_DIR, ANALYSES_DIR, PLOTS_DIR]:
    os.makedirs(folder, exist_ok=True)