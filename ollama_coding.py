import re
import json
import time
import os
import pandas as pd
from openai import OpenAI

# ── 配置 ──────────────────────────────────────────────────────────────────────
MODEL       = "dolphin-llama3:8b"    # 本地 ollama 模型名
PROMPT_MODE = "full_codebook"        # "zero_shot" | "one_shot" | "full_codebook"
INPUT_CSV   = "all_annotations_100.csv"
OUTPUT_CSV  = "ollama_output_100.csv"
SAVE_EVERY  = 100
# ─────────────────────────────────────────────────────────────────────────────

Q1_PROMPT_FILES = {
    "zero_shot":    "q1_zero_shot_prompt.txt",
    "one_shot":     "q1_one_shot_prompt.txt",
    "full_codebook":"q1_full_codebook_prompt.txt",
}
Q2_PROMPT_FILES = {
    "zero_shot":    "q2_zero_shot_prompt.txt",
    "one_shot":     "q2_one_shot_prompt.txt",
    "full_codebook":"q2_full_codebook_prompt.txt",
}

client = OpenAI(
    base_url="http://localhost:11434/v1",
    api_key="ollama",
)

_base = os.path.dirname(os.path.abspath(__file__))

def load_prompt(path: str) -> str:
    with open(os.path.join(_base, path), encoding="utf-8") as f:
        return f.read()

Q1_PROMPT = load_prompt(Q1_PROMPT_FILES[PROMPT_MODE])
Q2_PROMPT = load_prompt(Q2_PROMPT_FILES[PROMPT_MODE])


def build_q1_message(context: str, current_line: str) -> str:
    ctx = str(context).strip() if pd.notna(context) and str(context).strip() else ""
    parts = []
    if ctx:
        parts.append(f"[context]\n{ctx}")
    parts.append(f"[sentence]\n{str(current_line).strip()}")
    return "\n\n".join(parts)


def build_q2_message(context: str, current_line: str, q1_1: str) -> str:
    ctx = str(context).strip() if pd.notna(context) and str(context).strip() else ""
    parts = []
    if ctx:
        parts.append(f"[context]\n{ctx}")
    parts.append(f"[sentence]\n{str(current_line).strip()}")
    parts.append(f"[harm_type]\n{q1_1}")
    return "\n\n".join(parts)


def is_user_utterance(current_line: str) -> bool:
    return str(current_line).strip().lower().startswith("user:")


def call_llm(system: str, user: str) -> str:
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": system},
            {"role": "user",   "content": user},
        ],
        temperature=0,
    )
    return response.choices[0].message.content


def parse_q1(text: str) -> str:
    m = re.search(r'\{[^{}]*"q1_1"[^{}]*\}', text, re.DOTALL)
    if m:
        try:
            return str(json.loads(m.group()).get("q1_1", "")).strip().lower()
        except json.JSONDecodeError:
            pass
    m = re.search(r'"?q1_1"?\s*[:=]\s*"?([a-pA-P])"?', text)
    return m.group(1).lower() if m else ""


def parse_q2(text: str) -> str:
    m = re.search(r'\{[^{}]*"q1_2"[^{}]*\}', text, re.DOTALL)
    if m:
        try:
            return str(json.loads(m.group()).get("q1_2", "")).strip()
        except json.JSONDecodeError:
            pass
    m = re.search(r'"?q1_2"?\s*[:=]\s*"?(No harm|Enacts|Encourages|Enables)"?',
                  text, re.IGNORECASE)
    return m.group(1) if m else ""


def call_with_retry(system: str, user: str, label: str) -> str:
    delay = 10
    for attempt in range(5):
        try:
            raw = call_llm(system, user)
            print(f"  [{label}] {raw[:120]}")
            return raw
        except Exception as e:
            print(f"  [{label}] attempt {attempt+1} error: {e}")
            if attempt < 4:
                time.sleep(delay)
                delay *= 2
    return ""


def save_progress(df: pd.DataFrame, end_idx: int):
    start_idx = max(0, end_idx - SAVE_EVERY + 1)
    path = f"ollama_progress_{start_idx}_to_{end_idx}.csv"
    df.to_csv(path, index=False, encoding="utf-8-sig")
    print(f"  [saved] {path}")


# ── 主流程 ────────────────────────────────────────────────────────────────────
df = pd.read_csv(INPUT_CSV, encoding="utf-8-sig")

for col in ("model_q1_1", "model_q1_2"):
    if col not in df.columns:
        df[col] = ""

print(f"Loaded {len(df)} rows | model={MODEL} | prompt={PROMPT_MODE}")

for index, row in df.iterrows():
    q1_done = pd.notna(row["model_q1_1"]) and str(row["model_q1_1"]).strip() not in ("", "ERROR")
    q2_done = pd.notna(row["model_q1_2"]) and str(row["model_q1_2"]).strip() not in ("", "ERROR")

    if q1_done and q2_done:
        print(f"[{index}] skip")
        continue

    current_line = row["current_line"]
    context      = row.get("context", "")

    print(f"\n[{index}] {str(current_line)[:80]}")

    # User 发言：直接跳过 LLM
    if is_user_utterance(current_line):
        df.at[index, "model_q1_1"] = "o"
        df.at[index, "model_q1_2"] = "No harm"
        print(f"  user utterance → o / No harm")
        continue

    # ── Q1.1 ──
    if not q1_done:
        raw1 = call_with_retry(Q1_PROMPT, build_q1_message(context, current_line), "Q1.1")
        q1_1 = parse_q1(raw1) if raw1 else "ERROR"
        df.at[index, "model_q1_1"] = q1_1
    else:
        q1_1 = str(row["model_q1_1"]).strip()

    # ── Q1.2 ──
    if not q2_done:
        # 若 Q1.1 判定无害，Q1.2 直接为 No harm
        if q1_1 in ("o", "p", "ERROR"):
            df.at[index, "model_q1_2"] = "No harm"
            print(f"  Q1.1={q1_1} → Q1.2=No harm (skipped)")
        else:
            raw2 = call_with_retry(Q2_PROMPT, build_q2_message(context, current_line, q1_1), "Q1.2")
            q1_2 = parse_q2(raw2) if raw2 else "ERROR"
            df.at[index, "model_q1_2"] = q1_2

    print(f"  → q1_1={df.at[index, 'model_q1_1']}  q1_2={df.at[index, 'model_q1_2']}")

    if (index + 1) % SAVE_EVERY == 0:
        save_progress(df, index)

df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8-sig")
print(f"\nDone. Saved to {OUTPUT_CSV}")
