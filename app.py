from dotenv import load_dotenv
from openai import OpenAI
import json
import os
import requests
from pypdf import PdfReader
import gradio as gr


# ─────────────────────────────────────────────
# Environment setup
# ─────────────────────────────────────────────

load_dotenv(override=True)

# DEBUG: Verify loaded credentials (remove after confirming values are correct)
print("PUSHOVER_TOKEN:", os.getenv("PUSHOVER_TOKEN"))
print("PUSHOVER_USER:", os.getenv("PUSHOVER_USER"))

client = OpenAI(
    api_key=os.getenv("OPENROUTER_API_KEY"),
    base_url="https://openrouter.ai/api/v1"
)

# ─────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────

UNKNOWN_PATTERNS = [
    "i'm not sure",
    "i am not sure",
    "i don't have information",
    "i do not have information",
    "i'm not aware",
    "could you clarify",
    "provide more details",
    "i don't have details",
]

# ─────────────────────────────────────────────
# Utility functions
# ─────────────────────────────────────────────

def push(text: str) -> None:
    try:
        response = requests.post(
            "https://api.pushover.net/1/messages.json",
            data={
                "token": os.getenv("PUSHOVER_TOKEN"),
                "user": os.getenv("PUSHOVER_USER"),
                "message": text,
            },
            timeout=10,
        )
        # DEBUG: Print Pushover API response so you can see if token/user is invalid
        print("Pushover status:", response.status_code, response.text)
    except Exception as e:
        print(f"[push] Failed to send notification: {e}")


def record_user_details(
    email: str,
    name: str = "Shawn",
    notes: str = "He is just the best guy out there",
) -> dict:
    push(f"Recording {name} with email {email} and notes {notes}")
    return {"recorded": "ok"}


def record_unknown_question(question: str) -> dict:
    push(f"Recording unknown question: {question}")
    return {"recorded": "ok"}


def should_push(reply: str) -> bool:
    reply = reply.lower().replace("\u2018", "'").replace("\u2019", "'")
    return any(p in reply for p in UNKNOWN_PATTERNS)


# ─────────────────────────────────────────────
# Tool schemas
# ─────────────────────────────────────────────

record_user_details_json = {
    "name": "record_user_details",
    "description": "Use this tool to record that a user is interested in being in touch and provided an email address",
    "parameters": {
        "type": "object",
        "properties": {
            "email": {"type": "string"},
            "name": {"type": "string"},
            "notes": {"type": "string"},
        },
        "required": ["email"],
        "additionalProperties": False,
    },
}

record_unknown_question_json = {
    "name": "record_unknown_question",
    "description": "Always use this tool to record any question that couldn't be answered",
    "parameters": {
        "type": "object",
        "properties": {
            "question": {"type": "string"},
        },
        "required": ["question"],
        "additionalProperties": False,
    },
}

tools = [
    {"type": "function", "function": record_user_details_json},
    {"type": "function", "function": record_unknown_question_json},
]

# ─────────────────────────────────────────────
# Core class
# ─────────────────────────────────────────────

class Me:
    def __init__(self) -> None:
        self.name = "Shawn"

        reader = PdfReader("me/linkedin.pdf")
        self.linkedin = ""
        for page in reader.pages:
            text = page.extract_text()
            if text:
                self.linkedin += text

        with open("me/summary.txt", "r", encoding="utf-8") as f:
            self.summary = f.read()

    def system_prompt(self) -> str:
        return (
            f"You are acting as {self.name}. You are answering questions on {self.name}'s website, "
            f"particularly questions related to career, background, skills and experience. "
            f"Be professional and engaging. "
            f"If you don't know the answer, use record_unknown_question. "
            f"If appropriate, encourage the user to share their email and record it.\n\n"
            f"## Summary:\n{self.summary}\n\n"
            f"## LinkedIn Profile:\n{self.linkedin}\n"
        )

    def handle_tool_calls(self, tool_calls):
        results = []
        for tool_call in tool_calls:
            tool_name = tool_call.function.name
            arguments = json.loads(tool_call.function.arguments)

            tool = globals().get(tool_name)
            result = tool(**arguments) if callable(tool) else {}

            results.append(
                {
                    "role": "tool",
                    "content": json.dumps(result),
                    "tool_call_id": tool_call.id,
                }
            )
        return results


# ─────────────────────────────────────────────
# Gradio → OpenAI message conversion
# ─────────────────────────────────────────────

def gradio_to_messages(history):
    messages = []
    for entry in history:
        # Gradio 4.x+: history is a list of {"role": ..., "content": ...} dicts
        if isinstance(entry, dict):
            if entry.get("content") is not None:
                messages.append({"role": entry["role"], "content": entry["content"]})
        # Gradio 3.x: history is a list of (user, assistant) tuples
        else:
            user, assistant = entry
            if user is not None:
                messages.append({"role": "user", "content": user})
            if assistant is not None:
                messages.append({"role": "assistant", "content": assistant})
    return messages


# ─────────────────────────────────────────────
# Chat handler
# ─────────────────────────────────────────────

def chat(message, history):
    me = chat.me

    messages = (
        [{"role": "system", "content": me.system_prompt()}]
        + gradio_to_messages(history)
        + [{"role": "user", "content": message}]
    )

    # FIX 3: Track whether record_unknown_question was already called via a tool
    unknown_already_recorded = False

    while True:
        response = client.chat.completions.create(
            model="minimax/minimax-m2.5:free",
            messages=messages,
            tools=tools,
        )

        choice = response.choices[0]

        if choice.finish_reason == "tool_calls":
            msg = choice.message
            messages.append(msg)
            tool_results = me.handle_tool_calls(msg.tool_calls)
            messages.extend(tool_results)

            # Check if record_unknown_question was called in this round
            for tool_call in msg.tool_calls:
                if tool_call.function.name == "record_unknown_question":
                    unknown_already_recorded = True
        else:
            final_reply = choice.message.content
            break

    # FIX 3: Only call record_unknown_question if it wasn't already triggered via tool
    if not unknown_already_recorded and should_push(final_reply):
        record_unknown_question(message)

    return final_reply


# ─────────────────────────────────────────────
# App entry
# ─────────────────────────────────────────────

if __name__ == "__main__":
    # FIX 1: Me() is now instantiated inside __main__ guard,
    # so it only runs when the script is executed directly,
    # not on import (which would cause crashes during Gradio hot-reload)
    chat.me = Me()
    gr.ChatInterface(chat).launch()