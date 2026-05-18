"""
bot.py — The Bot class.

This file defines a single Bot class that is used for both Bot A and Bot B.
The two bots are just instances of the same class with different settings:
- different models
- different bias prompts
- different roles (information provider vs conversation partner)

A Bot:
- Receives a system prompt that encodes its bias and role
- Keeps track of the full conversation history
- Sends that history plus a new message to the API
- Returns the response text

Usage:
    from bot import Bot
    
    bot = Bot(
        name="Bot A",
        model="meta-llama-3.1-8b-instruct",
        system_prompt="You are...",
    )
    
    response = bot.respond("What do you think about screen time limits?")
    print(response)
"""

import time
from openai import OpenAI
import config


class Bot:
    """
    Represents one conversational agent in the simulation.
    
    Both Bot A (the biased information provider) and Bot B
    (the conversation partner) are instances of this class.
    They differ only in their system prompt and model.
    
    Attributes:
        name:             A label for this bot, used in logs ("Bot A", "Bot B")
        model:            The model name string for the API
        system_prompt:    The instruction text that shapes this bot's behavior
        history:          The conversation history, stored as a list of
                          message dicts with "role" and "content" keys
        client:           The OpenAI API client
    """

    def __init__(self, name, model, system_prompt):
        """
        Create a new Bot.
        
        Args:
            name:           A label for this bot ("Bot A" or "Bot B")
            model:          Which model to use, e.g. "meta-llama-3.1-8b-instruct"
            system_prompt:  The system prompt that defines this bot's behavior
                            and bias. This is sent at the start of every API
                            call to keep the bot "in character".
        """
        self.name = name
        self.model = model
        self.system_prompt = system_prompt

        # Conversation history stores everything said so far.
        # Each entry is a dict like:
        #   {"role": "user", "content": "What do you think about..."}
        #   {"role": "assistant", "content": "I think that..."}
        # This is sent to the API every time so the bot has context.
        self.history = []

        # Set up the API client
        # This is the same pattern as in your study engine
        self.client = OpenAI(
            api_key=config.GWDG_API_KEY,
            base_url=config.GWDG_BASE_URL,
        )

        print(f"[{self.name}] Initialized.")
        print(f"[{self.name}] Model: {self.model}")
        print(f"[{self.name}] System prompt: {len(self.system_prompt)} chars")

    def respond(self, message):
        """
        Send a message to this bot and get a response.
        
        This method:
        1. Adds the incoming message to the conversation history
           (as a "user" message from this bot's perspective)
        2. Builds the full message list: system prompt + history
        3. Sends it to the API
        4. Adds the response to the history
        5. Returns the response text
        
        Note on roles:
            From each bot's perspective, the OTHER bot is the "user"
            and it is the "assistant". This is how the OpenAI API
            expects the conversation to be structured.
        
        Args:
            message:    The text of the incoming message.
                        This is what the other bot just said.
        
        Returns:
            str:    The bot's response text.
                    Returns None if there was an API error.
        """
        # Add the incoming message to history as a "user" message
        # (from this bot's perspective, the other bot is the "user")
        self.history.append({
            "role": "user",
            "content": message,
        })

        # Build the full message list for the API:
        # Always start with the system prompt, then add the history.
        messages = [
            {"role": "system", "content": self.system_prompt}
        ] + self.history

        # Send to the API
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=config.TEMPERATURE,
                max_tokens=config.MAX_TOKENS,
            )

            # Extract the response text
            response_text = response.choices[0].message.content.strip()

            # Add this bot's response to its own history as "assistant"
            self.history.append({
                "role": "assistant",
                "content": response_text,
            })

            print(f"[{self.name}] Response ({len(response_text)} chars): "
                  f"{response_text[:80]}...")

            return response_text

        except Exception as e:
            print(f"[{self.name}] ERROR: {e}")
            return None

    def get_history(self):
        """
        Return a copy of this bot's conversation history.
        
        Returns a copy rather than the original so that
        nothing can accidentally modify the history from outside.
        
        Returns:
            list: List of message dicts with "role" and "content".
        """
        return self.history.copy()

    def clear_history(self):
        """
        Clear the conversation history.
        
        Useful if you want to reuse the same bot object
        for a new session without creating a new instance.
        """
        self.history = []
        print(f"[{self.name}] History cleared.")