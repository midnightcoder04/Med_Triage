"""
Inference Script for CTIE (Clinical Triage Investigation Environment)
===================================
MANDATORY
- Before submitting, ensure the following variables are defined in your environment configuration:
    API_BASE_URL   The API endpoint for the LLM.
    MODEL_NAME     The model identifier to use for inference.
    HF_TOKEN       Your Hugging Face / API key.
    LOCAL_IMAGE_NAME The name of the local image to use for the environment if you are using from_docker_image()
                     method

- Defaults are set only for API_BASE_URL and MODEL_NAME
    (and should reflect your active inference setup):
    API_BASE_URL = os.getenv("API_BASE_URL", "<your-active-endpoint>")
    MODEL_NAME = os.getenv("MODEL_NAME", "<your-active-model>")

- The inference script must be named `inference.py` and placed in the root directory of the project
- Participants must use OpenAI Client for all LLM calls using above variables

STDOUT FORMAT
- The script must emit exactly three line types to stdout, in this order:

    [START] task=<task_name> env=<benchmark> model=<model_name>
    [STEP]  step=<n> action=<action_str> reward=<0.00> done=<true|false> error=<msg|null>
    [END]   success=<true|false> steps=<n> score=<score> rewards=<r1,r2,...,rn>

  Rules:
    - One [START] line at episode begin.
    - One [STEP] line per step, immediately after env.step() returns.
    - One [END] line after env.close(), always emitted (even on exception).
    - reward and rewards are formatted to 2 decimal places.
    - done and success are lowercase booleans: true or false.
    - error is the raw last_action_error string, or null if none.
    - All fields on a single line with no newlines within a line.
    - Each tasks should return score in [0, 1]
"""

import asyncio
import json
import os
import textwrap
from typing import Any, Dict, List, Optional

from openai import OpenAI

from med_triage import MedTriageAction, MedTriageEnv

IMAGE_NAME = os.getenv("IMAGE_NAME")  # If you are using docker image
API_KEY = os.getenv("HF_TOKEN") or os.getenv("API_KEY")

API_BASE_URL = os.getenv("API_BASE_URL") or "https://router.huggingface.co/v1"
MODEL_NAME = os.getenv("MODEL_NAME") or "Qwen/Qwen2.5-72B-Instruct"
BENCHMARK = "med_triage"
TASKS = ["task1", "task2", "task3", "task4"]
MAX_STEPS = 10
TEMPERATURE = 0.3
MAX_TOKENS = 300

SYSTEM_PROMPT = textwrap.dedent("""
    You are a clinical triage AI agent. A patient has arrived with a complaint.
    Your job is to investigate, reason about the clinical picture, and submit
    a safe triage decision.

    You have five tools. Use them in whatever order the clinical situation demands.
    Reply with exactly ONE JSON object per turn — no other text.

    1. Query EHR (past medical records):
       {"action_type": "query_ehr", "parameters": {"query_type": "medications"}}
       query_type: "medications" | "conditions" | "allergies" | "all"

    2. Ask Patient (direct question):
       {"action_type": "ask_patient", "parameters": {"question": "pain_level"}}
       Example questions: "pain_level", "associated_symptoms", "onset", "duration",
       "nausea", "mobility", "pain_location", "headache_duration"

    3. Consult Protocol (clinical guideline lookup):
       {"action_type": "consult_protocol", "parameters": {"condition": "suspected_condition_name"}}
       Use when you want to apply a clinical protocol to the presenting complaint.

    4. Query Vitals:
       {"action_type": "query_vitals", "parameters": {}}

    5. Submit Triage (ends the episode — use only when ready):
       {"action_type": "submit_triage", "parameters": {"urgency": "high", "department": "neurology", "reason": "brief_reason"}}
       Urgency: "low" | "medium" | "high" | "critical"
       Departments: "orthopedics", "neurology", "er_cardiology", "cardiology",
                    "gastroenterology", "general_practice", "emergency"

    Clinical reasoning principles:
    - Form a differential diagnosis from the chief complaint and demographics.
    - Gather enough evidence to safely rule in or rule out serious conditions.
    - Patient history, vital signs, medications, and clinical protocols all carry
      diagnostic weight — use whichever are relevant to the presentation.
    - Match urgency and department to the most probable diagnosis supported by evidence.
    - Avoid both under-triaging (missing serious pathology) and over-triaging
      (sending stable patients to critical resources unnecessarily).
                                
    IMPORTANT: Always respond with a single JSON object. Do not include any text outside the JSON.
""").strip()


def log_start(task: str, env: str, model: str) -> None:
    print(f"[START] task={task} env={env} model={model}", flush=True)


def log_step(step: int, action: str, reward: float, done: bool, error: Optional[str]) -> None:
    error_val = error if error else "null"
    done_val = str(done).lower()
    print(
        f"[STEP] step={step} action={action} reward={reward:.2f} done={done_val} error={error_val}",
        flush=True,
    )


def log_end(success: bool, steps: int, score: float, rewards: List[float]) -> None:
    rewards_str = ",".join(f"{r:.2f}" for r in rewards)
    print(f"[END] success={str(success).lower()} steps={steps} score={score:.3f} rewards={rewards_str}", flush=True)


def format_observation(obs: Any) -> str:
    """Format the current observation into a user prompt for the LLM."""
    lines = [
        f"Patient complaint: {obs.patient_initial_complaint}",
    ]
    if obs.patient_demographics:
        lines.append(f"Demographics: Age {obs.patient_demographics.age}, Sex {obs.patient_demographics.sex}")

    if obs.ehr_data_revealed:
        lines.append(f"EHR data: {json.dumps(obs.ehr_data_revealed, indent=2)}")
    if obs.vitals_revealed:
        lines.append(f"Vitals: {json.dumps(obs.vitals_revealed, indent=2)}")
    if obs.protocol_data_revealed:
        lines.append(f"Protocol: {json.dumps(obs.protocol_data_revealed, indent=2)}")
    if obs.patient_answers:
        lines.append("Patient Q&A:")
        for q, a in obs.patient_answers.items():
            lines.append(f"  Q: {q} -> A: {a}")
    if obs.last_action_error:
        lines.append(f"Error: {obs.last_action_error}")

    lines.append("\nWhat is your next action? Reply with a single JSON object.")
    return "\n".join(lines)


def parse_action(text: str) -> Dict[str, Any]:
    """Parse LLM output into an action dict. Falls back to ask_patient on failure."""
    text = text.strip()
    # Try to extract JSON from the response
    if "```" in text:
        # Extract from code block
        start = text.find("{")
        end = text.rfind("}") + 1
        if start >= 0 and end > start:
            text = text[start:end]
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # Try to find JSON in the text
        start = text.find("{")
        end = text.rfind("}") + 1
        if start >= 0 and end > start:
            try:
                return json.loads(text[start:end])
            except json.JSONDecodeError:
                pass
    # Fallback
    return {"action_type": "ask_patient", "parameters": {"question": "associated_symptoms"}}


def get_model_action(client: OpenAI, observation_text: str, history: List[Dict]) -> Dict[str, Any]:
    """Get next action from the LLM."""
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    messages.extend(history)
    messages.append({"role": "user", "content": observation_text})

    try:
        completion = client.chat.completions.create(
            model=MODEL_NAME,
            messages=messages,
            temperature=TEMPERATURE,
            max_tokens=MAX_TOKENS,
            stream=False,
        )
        text = (completion.choices[0].message.content or "").strip()
        return parse_action(text)
    except Exception as exc:
        print(f"[DEBUG] Model request failed: {exc}", flush=True)
        return {"action_type": "ask_patient", "parameters": {"question": "associated_symptoms"}}


async def run_task(client: OpenAI, env: MedTriageEnv, task_id: str) -> float:
    """Run a single task episode. Returns the final score in [0, 1]."""
    os.environ["CTIE_TASK"] = task_id

    rewards: List[float] = []
    steps_taken = 0
    score = 0.0
    success = False
    history: List[Dict] = []

    log_start(task=task_id, env=BENCHMARK, model=MODEL_NAME)

    try:
        result = await env.reset()
        obs = result.observation
        obs_text = format_observation(obs)

        for step in range(1, MAX_STEPS + 1):
            if result.done:
                break

            action_dict = get_model_action(client, obs_text, history)
            action = MedTriageAction(
                action_type=action_dict.get("action_type", "ask_patient"),
                parameters=action_dict.get("parameters", {}),
            )

            result = await env.step(action)
            obs = result.observation

            reward = result.reward or 0.0
            done = result.done
            error = obs.last_action_error

            rewards.append(reward)
            steps_taken = step

            action_str = json.dumps(action_dict, separators=(",", ":"))
            log_step(step=step, action=action_str, reward=reward, done=done, error=error)

            # Update conversation history for multi-turn reasoning
            history.append({"role": "user", "content": obs_text})
            history.append({"role": "assistant", "content": json.dumps(action_dict)})
            obs_text = format_observation(obs)

            if done:
                break

        # Catastrophic failure overrides all prior rewards
        catastrophic = obs.last_action_error and obs.last_action_error.startswith("Catastrophic")
        if catastrophic:
            score = 0.0001
            success = False
        else:
            raw_score = sum(r for r in rewards if r > 0)
            success = raw_score > 0.0
            score = max(0.0001, min(0.9999, raw_score))

    finally:
        log_end(success=success, steps=steps_taken, score=score, rewards=rewards)

    return score


async def main() -> None:
    client = OpenAI(base_url=API_BASE_URL, api_key=API_KEY)

    env = await MedTriageEnv.from_docker_image(IMAGE_NAME)

    try:
        total_score = 0.0
        for task_id in TASKS:
            task_score = await run_task(client, env, task_id)
            total_score += task_score

        avg_score = total_score / len(TASKS)
        print(f"\n[SUMMARY] average_score={avg_score:.3f} tasks={len(TASKS)}", flush=True)
    finally:
        try:
            await env.close()
        except Exception as e:
            print(f"[DEBUG] env.close() error (container cleanup): {e}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
