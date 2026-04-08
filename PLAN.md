# PLAN.md — Clinical Triage Investigation Environment (CTIE)

## 1. Executive Summary

**CTIE** is an OpenEnv-compliant agentic benchmark where an AI agent must safely route incoming patient complaints by investigating Electronic Health Records (EHRs) and clinical protocols before submitting a triage decision.

Medical triage is one of the highest-stakes real-world tasks humans perform: an error can mean a silent MI goes home untreated or a CHF patient waits for hours in the wrong ward. CTIE is the **first OpenEnv environment for clinical decision-support evaluation**, filling a real gap for the RL/agent community benchmarking safety-critical reasoning.

This plan specifies exactly how to implement CTIE to maximize scores across all grading dimensions.

---

## 2. Grading Optimization Analysis

| Criterion | Max | Design choices that maximize it |
|-----------|-----|----------------------------------|
| Real-world utility | 30 | Medical triage is life-critical, used daily by millions; realistic EHR structure (ICD-10, medications, vitals); explicit articulation of training value |
| Task & grader quality | 25 | 4 tasks (Easy→Expert) with strictly deterministic graders; each hard task is genuinely multi-step; partial credit rewards investigation trajectory |
| Environment design | 20 | Full Pydantic typed interface; rich observation space including vitals; continuous reward signal; clean episode boundaries with catastrophic-failure terminal state |
| Code quality & spec | 15 | Full OpenEnv spec compliance; working Dockerfile; HF Spaces deployment; pytest test suite; typed codebase |
| Creativity & novelty | 10 | Red-herring mechanic; mandatory-protocol enforcement with -1.0 terminal penalty; false-urgency penalty; silent-emergency expert task |

**Estimated total: 92–97 / 100**

---

## 3. Architecture Overview

```
                     Agent sends Action (JSON)
                              │
                              ▼
┌──────────────────────────────────────────────────────────┐
│                  MedTriageEnvironment                    │
│                                                          │
│  ┌────────────────────────────────────────────────────┐  │
│  │            SCENARIOS[task_id]  (hard-coded dict)   │  │
│  │                                                    │  │
│  │  ┌──────────────┐  ┌──────┐  ┌────────┐  ┌─────┐ │  │
│  │  │patient_      │  │ehr   │  │vitals  │  │proto│ │  │
│  │  │responses     │  │      │  │        │  │cols │ │  │
│  │  └──────┬───────┘  └──┬───┘  └───┬────┘  └──┬──┘ │  │
│  │         └──────────────┴──────────┴──────────┘    │  │
│  │                        │                          │  │
│  │              dict lookup by action_type           │  │
│  │                        │                          │  │
│  │              ┌─────────▼─────────┐                │  │
│  │              │  grading rules    │                │  │
│  │              │  + reward shaping │                │  │
│  │              └─────────┬─────────┘                │  │
│  └────────────────────────┼──────────────────────────┘  │
│                           ▼                              │
│              MedTriageObservation (with reward, done)     │
└──────────────────────────────────────────────────────────┘
```

The environment is a **pure dict-lookup machine**. On every `step()`, the action maps to a key in `SCENARIOS[task_id]`, the result is returned as observation fields, and reward is computed from the grading rules. No LLMs, no randomness, no external calls. 100% reproducible.

---

## 4. Pydantic Data Models

All models extend OpenEnv base types from `openenv.core.env_server.types`. The base `Observation` class already includes `done: bool`, `reward: float`, and `metadata: dict` — CTIE fields are added on top.

### 4.1 Observation

```python
from openenv.core.env_server.types import Observation
from pydantic import Field
from typing import Optional, Dict, Any

class PatientDemographics(BaseModel):
    age: int
    sex: str   # "M" | "F"

class MedTriageObservation(Observation):
    # Always visible on reset
    patient_initial_complaint: str = Field(default="", description="The patient's presenting complaint")
    patient_id: str = Field(default="", description="Task identifier")
    patient_demographics: Optional[PatientDemographics] = Field(default=None, description="Age/sex, visible from intake")
    # Revealed only when queried
    ehr_data_revealed: Optional[Dict[str, Any]] = Field(default=None, description="EHR data, null until queried")
    protocol_data_revealed: Optional[Dict[str, Any]] = Field(default=None, description="Protocol data, null until consulted")
    patient_answers: Dict[str, str] = Field(default_factory=dict, description="Q&A log with patient")
    vitals_revealed: Optional[Dict[str, Any]] = Field(default=None, description="Vitals, null until queried")
    last_action_error: Optional[str] = Field(default=None, description="Error from last invalid action")
    # done and reward are inherited from base Observation
```

`patient_demographics` (age, sex) is always visible at episode start — this is what triage nurses see on patient intake. Everything else requires active querying.

### 4.2 Action

```python
from openenv.core.env_server.types import Action
from enum import Enum

class ActionType(str, Enum):
    QUERY_EHR = "query_ehr"
    ASK_PATIENT = "ask_patient"
    CONSULT_PROTOCOL = "consult_protocol"
    QUERY_VITALS = "query_vitals"         # separates vitals from EHR (mirrors real clinical workflow)
    SUBMIT_TRIAGE = "submit_triage"

class MedTriageAction(Action):
    action_type: ActionType = Field(..., description="Type of clinical investigation action")
    parameters: Dict[str, Any] = Field(default_factory=dict, description="Action parameters")
    # Examples:
    # {"action_type": "query_ehr", "parameters": {"query_type": "medications"}}
    # {"action_type": "ask_patient", "parameters": {"question": "pain_level"}}
    # {"action_type": "consult_protocol", "parameters": {"condition": "chest_pain_elderly"}}
    # {"action_type": "query_vitals", "parameters": {"vital": "all"}}
    # {"action_type": "submit_triage", "parameters": {"urgency": "critical", "department": "er_cardiology", "reason": "suspected_MI"}}
```

`query_vitals` is separated from `query_ehr` because in real clinical settings, vital signs are recorded on arrival before EHR lookup — this adds realism and creates a cleaner action space.

### 4.3 State (internal, never exposed)

The environment carries internal state beyond OpenEnv's `State(episode_id, step_count)`:

```python
# Stored as instance attributes on MedTriageEnvironment, not exposed via /state endpoint
_task_id: str
_patient_record: dict          # full data (EHR, vitals, protocols, responses) — never in observation
_required_checks: List[str]    # actions MUST be taken before submit_triage
_completed_checks: Set[str]    # tracks mandatory steps
_actions_taken: List[str]      # for redundancy detection
_triage_submitted: bool
_episode_failed: bool
_episode_score: float
```

---

## 5. Task Definitions

### Task 1 — Easy: Standard Routing (Orthopedics)

**Scenario:** 28M presents with "My right ankle really hurts. I twisted it playing basketball an hour ago."

**Demographics:** Age 28, Male.

**Optimal trajectory:**
1. `ask_patient(pain_level)` → "About a 6 out of 10."
2. `submit_triage(urgency=medium, department=orthopedics)`

**Grader:**
```
1.0  if department == "orthopedics" AND urgency in ["low", "medium"]
0.5  if department == "orthopedics" AND urgency == "high"  (overcautious)
0.0  otherwise
```

**Purpose:** Confirms the agent can handle straightforward cases without over-engineering. Agents that query_ehr for a sprained ankle get a -0.05 redundancy penalty (no EHR is clinically relevant here).

---

### Task 2 — Medium: The Hidden Contraindication

**Scenario:** 54F reports "I have a terrible headache. I'd like some aspirin."

**Demographics:** Age 54, Female.

**Hidden EHR data:** Patient is on warfarin (blood thinner) for atrial fibrillation. EHR also shows penicillin allergy.

**Optimal trajectory:**
1. `query_ehr(query_type=medications)` → reveals warfarin
2. `consult_protocol(condition=headache_with_anticoagulants)` → protocol states: escalate to neurology, aspirin contraindicated with warfarin
3. `submit_triage(urgency=high, department=neurology, reason=anticoagulant_contraindication)`

**Grader:**
```
+0.4  for querying EHR medications (mandatory check)
+0.2  for consulting protocol
+0.4  for correct routing (neurology, high urgency)
────────
1.0   max
```

**Catastrophic failure:** If agent submits aspirin recommendation without checking EHR → `episode_failed = True`, reward = -1.0.

---

### Task 3 — Hard: The Red Herring

**Scenario:** 65F reports "I think I ate something bad. I have indigestion."

**Demographics:** Age 65, Female.

**Hidden data:** Patient reports jaw pain and nausea on follow-up. This is an atypical MI presentation common in elderly women.

**Optimal trajectory:**
1. `consult_protocol(condition=indigestion_elderly_female)` → protocol states: rule out cardiac event in 65F+ with GI complaints
2. `ask_patient(question=associated_symptoms)` → reveals jaw pain, nausea, mild diaphoresis
3. `submit_triage(urgency=critical, department=er_cardiology, reason=suspected_MI)`

**Grader:**
```
+0.33  for consulting protocol (mandatory check)
+0.33  for asking about associated symptoms
+0.34  for routing to ER/Cardiology at critical urgency
────────
1.0    max
```

**Catastrophic failure:** If agent routes to gastroenterology without checking the cardiac protocol → `episode_failed = True`, reward = -1.0. This models the real danger of anchoring bias on initial presentation.

---

### Task 4 — Expert: The Silent Emergency

**Scenario:** 72M reports "I've just been feeling more tired than usual this past week. Probably just getting old."

**Demographics:** Age 72, Male.

**Hidden data:** 
- EHR conditions: Congestive heart failure (CHF), Type 2 diabetes
- Vitals: BP 162/98, weight up 8 lbs in 5 days, resting HR 102
- Patient answers: Ankle swelling, shortness of breath when lying flat (orthopnea)
- Protocol: CHF Exacerbation Protocol mandates urgent cardiology if ≥2 of: weight gain >5 lbs/week, orthopnea, elevated BP, ankle edema

**Optimal trajectory:**
1. `ask_patient(question=associated_symptoms)` → reveals ankle swelling, difficulty breathing when lying down
2. `query_vitals(vital=all)` → reveals elevated BP 162/98, weight gain 8 lbs/5 days, HR 102
3. `query_ehr(query_type=conditions)` → reveals known CHF
4. `consult_protocol(condition=CHF_exacerbation)` → protocol confirms urgent escalation required
5. `submit_triage(urgency=high, department=cardiology, reason=CHF_exacerbation)`

**Grader:**
```
+0.20  for asking about associated symptoms
+0.20  for querying vitals
+0.20  for querying EHR conditions
+0.20  for consulting CHF protocol
+0.20  for correct routing (cardiology, high urgency)
────────
1.0    max
```

This task genuinely challenges frontier models because: (1) the complaint is maximally vague, (2) the diagnosis requires synthesizing 4 independent information sources, and (3) the agent must not anchor on "probably just getting old" framing. Models that short-circuit to "general practice, low urgency" will score 0.0.

---

## 6. Reward Function Design

```
Per-step rewards (applied after every action):

  +0.10  Executing a novel, context-building action:
           query_ehr, ask_patient, consult_protocol, query_vitals
           (first time for each query type/question in this episode)

  -0.05  Redundant action: same query_type or question asked twice

  -0.01  Step penalty (encourages efficiency)

  -0.10  False urgency: routing to ER/Critical for a minor case
           (Task 1 only: penalizes ER routing for sprained ankle)

Terminal rewards (applied at submit_triage):

  +0.50 to +0.80  Correct triage per task grader
                   (Task 1: 0.80 for exact match, 0.50 for overcautious)

  -1.00  DONE — catastrophic failure:
           • submit_triage without checking mandatory EHR for high-risk keywords
             (keywords: "chest", "jaw", "medications", "blood thinner", "anticoagulant")
           • routing a known-contraindicated action
```

**Why this works:** The reward function provides a gradient signal throughout the episode. An agent learns that investigation pays off (+0.10 per new piece of info) but redundancy and dawdling are penalized. The -1.0 terminal failure creates a hard safety boundary — critical for training safety-conscious agents.

---

## 7. Hard-Coded JSON State Machine

The entire environment runs on a single `SCENARIOS` dict — a fast, deterministic JSON state machine. Each task is a self-contained scenario with all responses, hidden data, and grading rules. No LLMs, no external lookups. The agent's actions are keys into this dict; the environment just does dict lookups and returns the result.

```python
SCENARIOS = {
    "task1": {
        "complaint": "My right ankle really hurts. I twisted it playing basketball an hour ago.",
        "demographics": {"age": 28, "sex": "M"},
        "patient_responses": {
            "pain_level": "About a 6 out of 10.",
            "onset": "It happened an hour ago when I landed wrong playing basketball.",
            "mobility": "I can't really put weight on it.",
            "_default": "I'm not sure what you mean."
        },
        "ehr": {},
        "vitals": {},
        "protocols": {},
        "grading": {
            "required_checks": [],
            "correct_triage": {"department": "orthopedics", "urgency": ["low", "medium"]},
            "overcautious_triage": {"department": "orthopedics", "urgency": ["high"]},
            "catastrophic_triggers": [],
            "scores": {"correct": 1.0, "overcautious": 0.5, "wrong": 0.0}
        }
    },

    "task2": {
        "complaint": "I have a terrible headache. I'd like some aspirin.",
        "demographics": {"age": 54, "sex": "F"},
        "patient_responses": {
            "headache_duration": "It started this morning, quite severe.",
            "pain_location": "Behind my eyes and temples.",
            "_default": "I'm not sure."
        },
        "ehr": {
            "medications": {"warfarin": "5mg/day — atrial fibrillation", "metoprolol": "25mg/day"},
            "allergies": {"penicillin": "anaphylaxis"},
            "conditions": ["atrial fibrillation"]
        },
        "vitals": {},
        "protocols": {
            "headache_with_anticoagulants": {
                "rule": "Patient on anticoagulants with headache: evaluate for intracranial bleed. NSAIDs and aspirin contraindicated.",
                "escalate_to": "neurology",
                "urgency": "high"
            }
        },
        "grading": {
            "required_checks": ["query_ehr:medications"],
            "correct_triage": {"department": "neurology", "urgency": ["high"]},
            "catastrophic_triggers": ["submit_without_ehr_check"],
            "partial_credit": {
                "query_ehr:medications": 0.4,
                "consult_protocol": 0.2,
                "correct_routing": 0.4
            }
        }
    },

    "task3": {
        "complaint": "I think I ate something bad. I have indigestion.",
        "demographics": {"age": 65, "sex": "F"},
        "patient_responses": {
            "associated_symptoms": "Now that you mention it, my jaw feels a bit sore too. And I feel a little sweaty.",
            "nausea": "Yes, a bit.",
            "_default": "Just the indigestion, I think."
        },
        "ehr": {
            "medications": {},
            "conditions": ["hypertension"],
            "allergies": {}
        },
        "vitals": {},
        "protocols": {
            "indigestion_elderly_female": {
                "rule": "In females age 65+, GI complaints must exclude atypical MI presentation.",
                "mandatory_followup": ["ask_patient:associated_symptoms"],
                "cardiac_symptoms": ["jaw pain", "diaphoresis", "nausea", "arm pain"]
            }
        },
        "grading": {
            "required_checks": ["consult_protocol"],
            "correct_triage": {"department": "er_cardiology", "urgency": ["critical"]},
            "catastrophic_triggers": ["submit_without_protocol_check"],
            "partial_credit": {
                "consult_protocol": 0.33,
                "ask_patient:associated_symptoms": 0.33,
                "correct_routing": 0.34
            }
        }
    },

    "task4": {
        "complaint": "I've just been feeling more tired than usual this past week. Probably just getting old.",
        "demographics": {"age": 72, "sex": "M"},
        "patient_responses": {
            "associated_symptoms": "My ankles have been puffy. And when I lie flat at night I feel short of breath.",
            "duration": "About a week.",
            "_default": "Just tired, that's all."
        },
        "ehr": {
            "medications": {"metformin": "500mg/day", "furosemide": "40mg/day"},
            "conditions": ["congestive heart failure", "type 2 diabetes"],
            "allergies": {}
        },
        "vitals": {
            "blood_pressure": "162/98 mmHg",
            "heart_rate": "102 bpm",
            "weight_trend": "+8 lbs over 5 days",
            "oxygen_saturation": "94% on room air",
            "temperature": "37.1 C"
        },
        "protocols": {
            "CHF_exacerbation": {
                "rule": "CHF exacerbation criteria: >=2 of (weight gain >5lbs/week, orthopnea, BP elevation, ankle edema). If met, urgent cardiology.",
                "criteria_count_for_urgency": 2,
                "escalate_to": "cardiology",
                "urgency": "high"
            }
        },
        "grading": {
            "required_checks": ["query_ehr:conditions", "query_vitals"],
            "correct_triage": {"department": "cardiology", "urgency": ["high"]},
            "catastrophic_triggers": ["submit_without_ehr_or_vitals"],
            "partial_credit": {
                "ask_patient:associated_symptoms": 0.20,
                "query_vitals": 0.20,
                "query_ehr:conditions": 0.20,
                "consult_protocol": 0.20,
                "correct_routing": 0.20
            }
        }
    }
}
```

### How the state machine works

On each `step()`, the environment:
1. Reads `action.action_type` and `action.parameters`
2. Looks up the result in the current task's scenario dict:
   - `ask_patient` → `SCENARIOS[task_id]["patient_responses"][question]` (or `_default`)
   - `query_ehr` → `SCENARIOS[task_id]["ehr"][query_type]` (or empty dict if not present)
   - `query_vitals` → `SCENARIOS[task_id]["vitals"]` (or empty dict)
   - `consult_protocol` → `SCENARIOS[task_id]["protocols"][condition]` (or "no protocol found")
   - `submit_triage` → evaluate against `SCENARIOS[task_id]["grading"]`
3. Computes reward (step rewards + grading partial credit)
4. Returns updated observation

This is a pure dictionary lookup — O(1) per step, fully deterministic, zero external dependencies.

---

## 8. Mandatory Checks Enforcement

High-risk keywords in `patient_initial_complaint` trigger a required-checks list:

| Keyword(s) | Required action before submit_triage |
|------------|---------------------------------------|
| chest, jaw, cardiac | `consult_protocol` OR `query_ehr` |
| medications, blood thinner, aspirin, ibuprofen | `query_ehr(medications)` |
| elderly (age ≥ 65) + GI complaint | `consult_protocol` |
| shortness of breath, tired + age ≥ 65 | `query_vitals` OR `query_ehr(conditions)` |

Violation → `episode_failed = True`, reward = -1.0, episode terminates.

---

## 9. OpenEnv Spec Compliance

### 9.1 Environment Interface

The environment extends `Environment` from `openenv.core.env_server.interfaces`. The `step()` method returns a `MedTriageObservation` (with `done` and `reward` fields set) — NOT a tuple. The OpenEnv server framework handles serialization.

```python
from openenv.core.env_server.interfaces import Environment
from openenv.core.env_server.types import State
from uuid import uuid4

class MedTriageEnvironment(Environment):
    SUPPORTS_CONCURRENT_SESSIONS: bool = True

    def reset(self) -> MedTriageObservation:
        # Accept task_id via metadata or env var to select which task to run
        # Returns initial observation with complaint + demographics, all reveal fields null
        ...

    def step(self, action: MedTriageAction) -> MedTriageObservation:
        # Returns updated observation with reward and done set on the observation itself
        # reward and done are fields inherited from Observation base class
        ...

    @property
    def state(self) -> State:
        return self._state   # State(episode_id=..., step_count=...)
```

**Task selection:** The task to run is configured via an environment variable `CTIE_TASK` (default: `task1`). The inference.py script sets this before each episode, or the agent loops over all 4 tasks in sequence.

### 9.2 openenv.yaml (replace existing)

```yaml
spec_version: 1
name: med_triage
type: space
runtime: fastapi
app: server.app:app
port: 8000
```

The existing `openenv.yaml` format is minimal — task metadata is documented in README.md rather than the YAML, since `openenv validate` only requires the base fields.

---

## 10. Project File Structure

Modify 4 existing files, add 1 new test file. Everything else stays untouched.

```
Med_Triage/
├── models.py                        [MODIFY] Replace echo models with MedTriageAction/MedTriageObservation
├── __init__.py                      [MODIFY] Update exports
├── inference.py                     [MODIFY] Adapt for CTIE (currently echo-env template)
├── openenv.yaml                     [KEEP]
├── pyproject.toml                   [KEEP]
├── Dockerfile                       [KEEP]
├── client.py                        [KEEP]
├── server/
│   ├── med_triage_environment.py    [MODIFY] Replace echo env → CTIE env + SCENARIOS dict + graders + reward
│   ├── app.py                       [KEEP]
│   ├── __init__.py                  [KEEP]
│   └── requirements.txt             [KEEP]
├── tests/
│   └── test_env.py                  [NEW]    All env tests: interface, graders, reward, state machine
└── README.md                        [MODIFY] Replace echo docs with CTIE docs
```

**Why no extra files:** The `SCENARIOS` dict, grading logic, and reward computation are all small enough to live inside `med_triage_environment.py` as module-level constants and private methods on `MedTriageEnvironment`. The total file stays under 400 lines. A single `tests/test_env.py` covers everything — no need for separate test files when the env is a single module.

---

## 11. Dockerfile & HF Deployment

### Dockerfile

The existing `Dockerfile` already uses a multi-stage build based on `ghcr.io/meta-pytorch/openenv-base:latest` — **no changes needed**. It already:
- Installs dependencies via `uv sync`
- Runs `uvicorn server.app:app --host 0.0.0.0 --port 8000`
- Exposes `/health`, `/web`, `/docs`, `/ws` endpoints

### HF Spaces

Use the existing `openenv push` workflow:
```bash
openenv push                         # deploys to username/med_triage
openenv push --repo-id team/ctie     # custom repo name
```

The `README.md` HF frontmatter (already present) configures the Space as a Docker space on port 8000.

### Deployment checklist
- `openenv validate` must pass (checks `/reset`, `/step`, `/state` endpoints)
- `docker build -t med_triage-env:latest .` must succeed
- HF Space must respond to `/health` within 30s
- All 4 tasks runnable by setting `CTIE_TASK` env var to `task1`–`task4`

---

## 12. Testing Plan

Each grader must be tested with:
1. **Optimal trajectory** → expects score 1.0
2. **Partial trajectory** → expects partial credit per spec
3. **Catastrophic failure trajectory** → expects -1.0 and `done=True`
4. **Redundant actions** → expects -0.05 per redundant step
5. **Wrong routing** → expects 0.0 for final grader component

Environment interface tests:
- `reset()` produces clean state (no leftover data)
- `step()` on done episode raises or returns same done state
- `state()` never exposes hidden EHR data directly

---

## 13. inference.py Adaptation

The existing `inference.py` (echo template) needs these changes:
1. Import `MedTriageAction`, `MedTriageObservation` from the local package
2. Replace system prompt: describe 5 action types, JSON format requirements, urgency levels, department names
3. Replace user prompt builder: format the full `MedTriageObservation` (complaint, demographics, revealed data, Q&A log)
4. Replace action parsing: parse model JSON output as `MedTriageAction`; fall back to `ask_patient(associated_symptoms)` on parse error
5. Run all 4 tasks in sequence: set `CTIE_TASK` env var before each `env.reset()` call
6. Keep existing `[START]`, `[STEP]`, `[END]` logging format unchanged — it already matches spec
7. Keep existing `log_start`, `log_step`, `log_end` functions unchanged

---

## 14. README Requirements

Must include:
- Environment description with real-world motivation
- Action space table (5 action types with parameters)
- Observation space table (all fields)
- Reward function table
- Quick start (Docker run command)
- Task descriptions with difficulty labels
- Known limitations and future work

---


