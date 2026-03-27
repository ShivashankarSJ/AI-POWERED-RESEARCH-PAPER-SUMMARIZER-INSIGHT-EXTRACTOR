from google import genai
from google.genai import types
from groq import Groq
import os
from dotenv import load_dotenv

load_dotenv()

# ── Gemini client ──────────────────────────────────────────────
gemini_client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

# ── Groq client (fallback) ─────────────────────────────────────
groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))


def build_prompt(content: str, query: str) -> str:
    """Shared prompt used by both Gemini and Groq."""
    return f"""You are a research assistant.

Use ONLY the provided research paper content below to answer the question.

STRICT RULES:
1. Answer the question using ONLY information from the provided content.
2. For "Research Paper:" — copy the EXACT title word-for-word from the "Paper Title:" lines in the content. Do NOT invent or rephrase titles.
3. Do NOT use any markdown like ** or *.
4. Always keep Answer and Research Paper on SEPARATE lines exactly as shown.
5. If the answer is not in the papers respond exactly:
Answer: Not found in the retrieved papers.
Research Paper: None

RESPONSE FORMAT (follow exactly, no deviations):
Answer:
<your answer here>

Research Paper:
<exact paper title from content>

---
Content:
{content}

Question:
{query}"""


def ask_gemini(content: str, query: str) -> str:
    """
    Try Gemini first.
    If Gemini fails (any error: quota, token limit, network, etc.)
    automatically fall back to Groq llama-3.3-70b-versatile.
    """
    prompt = build_prompt(content, query)

    # ── PRIMARY: Gemini ────────────────────────────────────────
    try:
        print("[INFO] Trying Gemini...")
        response = gemini_client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
            config=types.GenerateContentConfig(
                thinking_config=types.ThinkingConfig(thinking_budget=0),
                temperature=0.9,
            ),
        )
        print("[INFO] Gemini responded successfully.")
        print(response.text)
        return response.text

    except Exception as gemini_error:
        print(f"[WARNING] Gemini failed: {gemini_error}")
        print("[INFO] Falling back to Groq...")

        # ── FALLBACK: Groq ─────────────────────────────────────
        try:
            groq_response = groq_client.chat.completions.create(
                model="llama-3.3-70b-versatile",   # fast & high-quality Groq model
                messages=[
                    {
                        "role": "system",
                        "content": "You are a helpful research assistant.",
                    },
                    {
                        "role": "user",
                        "content": prompt,
                    },
                ],
                temperature=0.9,
            )
            result = groq_response.choices[0].message.content
            print("[INFO] Groq responded successfully.")
            print(result)
            return result

        except Exception as groq_error:
            # Both APIs failed — return a clear error message
            error_msg = (
                f"Both Gemini and Groq failed.\n"
                f"Gemini error: {gemini_error}\n"
                f"Groq error:   {groq_error}"
            )
            print(f"[ERROR] {error_msg}")
            return f"Answer: Service temporarily unavailable. Please try again later.\nResearch Paper: None"
