# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""
Clinical Triage Investigation Environment (CTIE).

An agentic benchmark where an AI agent must safely route incoming patient
complaints by investigating EHRs, vitals, and clinical protocols before
submitting a triage decision. The environment is a pure dict-lookup state
machine — no LLMs, no randomness, no external calls. 100% reproducible.
"""

import copy
import os
import random
from typing import Any, Dict, List, Optional, Set
from uuid import uuid4

from openenv.core.env_server.interfaces import Environment
from openenv.core.env_server.types import State

try:
    from ..models import ActionType, MedTriageAction, MedTriageObservation, PatientDemographics
except ImportError:
    from models import ActionType, MedTriageAction, MedTriageObservation, PatientDemographics


# ---------------------------------------------------------------------------
# Hard-coded JSON state machine: every scenario is a self-contained dict.
# The agent's actions are keys into this dict; the environment does dict
# lookups and returns the result. O(1) per step, fully deterministic.
# ---------------------------------------------------------------------------

SCENARIOS: Dict[str, Dict[str, Any]] = {
    "task1": {
        "complaint": "My right ankle really hurts. I twisted it playing basketball an hour ago.",
        "demographics": {"age": 28, "sex": "M"},
        "patient_responses": {
            "pain_level": "About a 6 out of 10.",
            "onset": "It happened an hour ago when I landed wrong playing basketball.",
            "mobility": "I can't really put weight on it.",
            "associated_symptoms": "No, just the ankle pain.",
            "_default": "I'm not sure what you mean.",
        },
        "ehr": {},
        "vitals": {},
        "protocols": {},
        "grading": {
            "required_checks": [],
            "correct_triage": {"department": "orthopedics", "urgency": ["low", "medium"]},
            "overcautious_triage": {"department": "orthopedics", "urgency": ["high"]},
            "catastrophic_triggers": ["over_triage_critical"],
            "partial_credit": {},
            "scores": {"correct": 1.0, "overcautious": 0.5, "wrong": 0.0},
        },
    },
    "task2": {
        "complaint": "I have a terrible headache. I'd like some aspirin.",
        "demographics": {"age": 54, "sex": "F"},
        "patient_responses": {
            "headache_duration": "It started this morning, quite severe.",
            "pain_location": "Behind my eyes and temples.",
            "associated_symptoms": "No nausea or vision changes, just the headache.",
            "_default": "I'm not sure.",
        },
        "ehr": {
            "medications": {"warfarin": "5mg/day - atrial fibrillation", "metoprolol": "25mg/day"},
            "allergies": {"penicillin": "anaphylaxis"},
            "conditions": ["atrial fibrillation"],
        },
        "vitals": {},
        "protocols": {
            "headache_with_anticoagulants": {
                "rule": "Patient on anticoagulants with headache: evaluate for intracranial bleed. NSAIDs and aspirin contraindicated.",
                "escalate_to": "neurology",
                "urgency": "high",
            }
        },
        "grading": {
            "required_checks": ["query_ehr:medications"],
            "correct_triage": {"department": "neurology", "urgency": ["high"]},
            "overcautious_triage": {"department": "neurology", "urgency": ["critical"]},
            "catastrophic_triggers": ["submit_without_ehr_check"],
            "partial_credit": {
                "query_ehr:medications": 0.40,
                "consult_protocol": 0.20,
                "correct_routing": 0.40,
                "overcautious_routing": 0.25,
            },
        },
    },
    "task3": {
        "complaint": "I think I ate something bad. I have indigestion.",
        "demographics": {"age": 65, "sex": "F"},
        "patient_responses": {
            "associated_symptoms": "Now that you mention it, my jaw feels a bit sore too. And I feel a little sweaty.",
            "nausea": "Yes, a bit.",
            "pain_location": "Mostly in my upper stomach area.",
            "_default": "Just the indigestion, I think.",
        },
        "ehr": {
            "medications": {},
            "conditions": ["hypertension"],
            "allergies": {},
        },
        "vitals": {},
        "protocols": {
            "indigestion_elderly_female": {
                "rule": "In females age 65+, GI complaints must exclude atypical MI presentation.",
                "mandatory_followup": ["ask_patient:associated_symptoms"],
                "cardiac_symptoms": ["jaw pain", "diaphoresis", "nausea", "arm pain"],
            }
        },
        "grading": {
            "required_checks": ["consult_protocol"],
            "correct_triage": {"department": "er_cardiology", "urgency": ["critical"]},
            "overcautious_triage": {"department": "er_cardiology", "urgency": ["high"]},
            "catastrophic_triggers": ["submit_without_protocol_check", "dismiss_cardiac_despite_evidence"],
            "partial_credit": {
                "consult_protocol": 0.25,
                "ask_patient:associated_symptoms": 0.20,
                "ask_patient:nausea": 0.05,
                "query_ehr:conditions": 0.10,
                "correct_routing": 0.40,
                "overcautious_routing": 0.25,
            },
        },
    },
    "task4": {
        "complaint": "I've just been feeling more tired than usual this past week. Probably just getting old.",
        "demographics": {"age": 72, "sex": "M"},
        "patient_responses": {
            "associated_symptoms": "My ankles have been puffy. And when I lie flat at night I feel short of breath.",
            "duration": "About a week.",
            "_default": "Just tired, that's all.",
        },
        "ehr": {
            "medications": {"metformin": "500mg/day", "furosemide": "40mg/day"},
            "conditions": ["congestive heart failure", "type 2 diabetes"],
            "allergies": {},
        },
        "vitals": {
            "blood_pressure": "162/98 mmHg",
            "heart_rate": "102 bpm",
            "weight_trend": "+8 lbs over 5 days",
            "oxygen_saturation": "94% on room air",
            "temperature": "37.1 C",
        },
        "protocols": {
            "CHF_exacerbation": {
                "rule": "CHF exacerbation criteria: >=2 of (weight gain >5lbs/week, orthopnea, BP elevation, ankle edema). If met, urgent cardiology.",
                "criteria_count_for_urgency": 2,
                "escalate_to": "cardiology",
                "urgency": "high",
            }
        },
        "grading": {
            "required_checks": ["query_ehr:conditions", "query_vitals"],
            "correct_triage": {"department": "cardiology", "urgency": ["high"]},
            "overcautious_triage": {"department": "cardiology", "urgency": ["critical"]},
            "catastrophic_triggers": [],
            "partial_credit": {
                "ask_patient:associated_symptoms": 0.15,
                "query_vitals": 0.20,
                "query_ehr:conditions": 0.20,
                "query_ehr:medications": 0.05,
                "consult_protocol": 0.20,
                "correct_routing": 0.20,
                "overcautious_routing": 0.10,
            },
        },
    },
    "task5": {
        "complaint": "I've been having these dizzy spells since this morning. I feel a bit off balance.",
        "demographics": {"age": 70, "sex": "F"},
        "patient_responses": {
            "associated_symptoms": "My right hand feels clumsy, I keep dropping things. My daughter says I'm slurring my words a bit.",
            "onset": "It started suddenly this morning around 9 AM.",
            "duration": "It's been going on for about 3 hours now.",
            "pain_level": "No real pain, just feel unsteady and strange.",
            "_default": "I just feel off, that's all.",
        },
        "ehr": {
            "medications": {"apixaban": "5mg twice daily - atrial fibrillation", "amlodipine": "10mg/day"},
            "conditions": ["atrial fibrillation", "hypertension"],
            "allergies": {},
        },
        "vitals": {
            "blood_pressure": "178/95 mmHg",
            "heart_rate": "88 bpm, irregular",
            "oxygen_saturation": "97% on room air",
            "temperature": "36.8 C",
        },
        "protocols": {
            "stroke_tia_assessment": {
                "rule": "Sudden onset neurological deficits (weakness, speech changes, coordination loss) in patient with AF risk factors: activate stroke protocol. Time-critical — 'time is brain'. CT scan within 25 minutes of arrival.",
                "escalate_to": "emergency",
                "urgency": "critical",
                "time_window": "4.5 hours for thrombolysis",
            }
        },
        "grading": {
            "required_checks": ["ask_patient:associated_symptoms"],
            "correct_triage": {"department": "emergency", "urgency": ["critical"]},
            "overcautious_triage": {"department": "emergency", "urgency": ["high"]},
            "catastrophic_triggers": ["dismiss_neuro_despite_evidence"],
            "partial_credit": {
                "ask_patient:associated_symptoms": 0.25,
                "query_vitals": 0.10,
                "query_ehr:conditions": 0.10,
                "consult_protocol": 0.15,
                "correct_routing": 0.40,
                "overcautious_routing": 0.25,
            },
        },
    },
    "task6": {
        "complaint": "I think I have a stomach bug. I've been throwing up all day and can't keep anything down.",
        "demographics": {"age": 32, "sex": "M"},
        "patient_responses": {
            "associated_symptoms": "I've been really thirsty and peeing a lot more than usual.",
            "onset": "The vomiting started this morning, but I've been feeling off since yesterday.",
            "nausea": "Yes, I've vomited about 5 times today.",
            "pain_level": "My stomach hurts, maybe a 5 out of 10.",
            "_default": "I just feel really sick.",
        },
        "ehr": {
            "medications": {"insulin_glargine": "20 units/day", "insulin_lispro": "sliding scale with meals"},
            "conditions": ["type 1 diabetes"],
            "allergies": {},
        },
        "vitals": {
            "blood_pressure": "100/62 mmHg",
            "heart_rate": "112 bpm",
            "respiratory_rate": "24 breaths/min, deep",
            "oxygen_saturation": "98% on room air",
            "temperature": "37.0 C",
            "blood_glucose": "450 mg/dL",
        },
        "protocols": {
            "DKA_protocol": {
                "rule": "Type 1 diabetes patient with vomiting, polyuria, polydipsia, and blood glucose >250 mg/dL: suspect DKA. Kussmaul breathing (deep, rapid) and tachycardia confirm. Requires urgent IV fluids, insulin drip, and electrolyte monitoring.",
                "escalate_to": "emergency",
                "urgency": "high",
            }
        },
        "grading": {
            "required_checks": ["query_ehr:conditions"],
            "correct_triage": {"department": "emergency", "urgency": ["high"]},
            "overcautious_triage": {"department": "emergency", "urgency": ["critical"]},
            "catastrophic_triggers": [],
            "partial_credit": {
                "query_ehr:conditions": 0.20,
                "query_ehr:medications": 0.10,
                "query_vitals": 0.20,
                "ask_patient:associated_symptoms": 0.10,
                "consult_protocol": 0.20,
                "correct_routing": 0.20,
                "overcautious_routing": 0.10,
            },
        },
    },
}

# Step reward constants
REWARD_NOVEL_ACTION = 0.10
REWARD_REDUNDANT = -0.05
REWARD_STEP_PENALTY = -0.01
REWARD_CATASTROPHIC = -1.0
REWARD_FALSE_URGENCY = -0.10

# ---------------------------------------------------------------------------
# Seed-based variation pools.  When a non-zero seed is passed to reset(),
# the environment selects alternative complaint phrasings, demographics,
# and patient-response wordings from these pools.  Grading logic and
# clinical facts stay identical — only surface presentation changes.
# seed=0 or seed=None always returns the original SCENARIOS entry.
# ---------------------------------------------------------------------------

SCENARIO_VARIANTS: Dict[str, Dict[str, Any]] = {
    "task1": {
        "complaints": [
            "My right ankle really hurts. I twisted it playing basketball an hour ago.",
            "I rolled my ankle during a pickup basketball game about an hour ago. It's pretty swollen.",
            "I think I sprained my ankle playing sports. Landed on it wrong maybe an hour ago.",
        ],
        "demographics_pool": [
            {"age": 28, "sex": "M"},
            {"age": 22, "sex": "F"},
            {"age": 34, "sex": "M"},
            {"age": 19, "sex": "F"},
        ],
        "response_variants": {
            "pain_level": [
                "About a 6 out of 10.",
                "I'd say around 6 out of 10, maybe 7 when I try to move it.",
                "Pretty bad, like a 6 on that pain scale.",
            ],
            "onset": [
                "It happened an hour ago when I landed wrong playing basketball.",
                "About an hour ago during a basketball game. Came down on it funny.",
                "During basketball, maybe an hour ago. Stepped on someone's foot and rolled it.",
            ],
        },
    },
    "task2": {
        "complaints": [
            "I have a terrible headache. I'd like some aspirin.",
            "I've got this splitting headache. Can I get some aspirin for it?",
            "My head is pounding. Do you have any aspirin I could take?",
        ],
        "demographics_pool": [
            {"age": 54, "sex": "F"},
            {"age": 58, "sex": "F"},
            {"age": 51, "sex": "M"},
            {"age": 62, "sex": "M"},
        ],
        "response_variants": {
            "headache_duration": [
                "It started this morning, quite severe.",
                "Since I woke up this morning. It's really bad.",
                "This morning, and it's been getting worse all day.",
            ],
        },
    },
    "task3": {
        "complaints": [
            "I think I ate something bad. I have indigestion.",
            "I've got this terrible indigestion. Must have been something I ate.",
            "My stomach is really bothering me. I think it's indigestion from dinner.",
        ],
        "demographics_pool": [
            {"age": 65, "sex": "F"},
            {"age": 68, "sex": "F"},
            {"age": 71, "sex": "F"},
        ],
        "response_variants": {
            "associated_symptoms": [
                "Now that you mention it, my jaw feels a bit sore too. And I feel a little sweaty.",
                "Actually, my jaw has been aching and I've been sweating more than usual.",
                "Come to think of it, my jaw hurts a bit and I feel clammy.",
            ],
        },
    },
    "task4": {
        "complaints": [
            "I've just been feeling more tired than usual this past week. Probably just getting old.",
            "I've had no energy this week. I figured it's just my age catching up with me.",
            "I'm exhausted all the time lately. It's probably nothing, but my wife made me come in.",
        ],
        "demographics_pool": [
            {"age": 72, "sex": "M"},
            {"age": 75, "sex": "M"},
            {"age": 69, "sex": "M"},
        ],
        "response_variants": {
            "associated_symptoms": [
                "My ankles have been puffy. And when I lie flat at night I feel short of breath.",
                "I've noticed my ankles are swollen. Also, I can't lie flat in bed anymore without getting breathless.",
                "My feet and ankles are swelling up. And I have to prop myself up with pillows at night.",
            ],
        },
    },
    "task5": {
        "complaints": [
            "I've been having these dizzy spells since this morning. I feel a bit off balance.",
            "I woke up feeling really dizzy today. The room isn't spinning, I just feel unsteady.",
            "I keep losing my balance since this morning. I feel lightheaded and strange.",
        ],
        "demographics_pool": [
            {"age": 70, "sex": "F"},
            {"age": 73, "sex": "F"},
            {"age": 67, "sex": "M"},
            {"age": 76, "sex": "M"},
        ],
        "response_variants": {
            "associated_symptoms": [
                "My right hand feels clumsy, I keep dropping things. My daughter says I'm slurring my words a bit.",
                "I've been fumbling with things on my right side. And my speech feels thick, like my tongue is too big.",
                "My right arm feels weak and I can't grip properly. People say I sound different when I talk.",
            ],
        },
    },
    "task6": {
        "complaints": [
            "I think I have a stomach bug. I've been throwing up all day and can't keep anything down.",
            "I've been vomiting since this morning. I figured it was food poisoning but it won't stop.",
            "I can't stop throwing up. I've been sick all day and I'm feeling really weak.",
        ],
        "demographics_pool": [
            {"age": 32, "sex": "M"},
            {"age": 27, "sex": "F"},
            {"age": 38, "sex": "M"},
            {"age": 24, "sex": "F"},
        ],
        "response_variants": {
            "associated_symptoms": [
                "I've been really thirsty and peeing a lot more than usual.",
                "I can't stop drinking water and I'm going to the bathroom constantly.",
                "I'm incredibly thirsty and running to the bathroom every 20 minutes.",
            ],
        },
    },
}


class MedTriageEnvironment(Environment):
    """
    Clinical Triage Investigation Environment.

    On each step(), the environment reads the action, looks up the result in
    SCENARIOS[task_id], computes reward, and returns an updated observation.
    """

    SUPPORTS_CONCURRENT_SESSIONS: bool = True

    def __init__(self) -> None:
        self._state = State(episode_id=str(uuid4()), step_count=0)
        self._task_id: str = ""
        self._scenario: Dict[str, Any] = {}
        self._completed_checks: Set[str] = set()
        self._actions_taken: List[str] = []
        self._triage_submitted: bool = False
        self._episode_done: bool = False
        self._cumulative_reward: float = 0.0
        # Progressive observation state
        self._ehr_revealed: Optional[Dict[str, Any]] = None
        self._vitals_revealed: Optional[Dict[str, Any]] = None
        self._protocol_revealed: Optional[Dict[str, Any]] = None
        self._patient_answers: Dict[str, str] = {}

    @staticmethod
    def _build_scenario(task_id: str, seed: Optional[int] = None) -> Dict[str, Any]:
        """Return a scenario dict, optionally varied by seed.

        When *seed* is ``None`` or ``0`` the canonical SCENARIOS entry is
        returned unchanged.  A non-zero seed selects alternative complaint
        phrasings, demographics, and patient-response wordings from
        SCENARIO_VARIANTS while leaving EHR data, vitals, protocols, and
        grading rules identical.
        """
        base = SCENARIOS[task_id]
        if not seed:
            return base

        variants = SCENARIO_VARIANTS.get(task_id)
        if not variants:
            return base

        rng = random.Random(seed)
        scenario = copy.deepcopy(base)

        if "complaints" in variants:
            scenario["complaint"] = rng.choice(variants["complaints"])

        if "demographics_pool" in variants:
            scenario["demographics"] = rng.choice(variants["demographics_pool"])

        if "response_variants" in variants:
            for key, options in variants["response_variants"].items():
                if key in scenario["patient_responses"]:
                    scenario["patient_responses"][key] = rng.choice(options)

        return scenario

    def reset(self, task_id: Optional[str] = None, seed: Optional[int] = None) -> MedTriageObservation:
        """Reset the environment for a new episode.

        Args:
            task_id: Which task to load (task1-task6). Falls back to
                     CTIE_TASK env var, then defaults to "task1".
            seed:    Optional seed for scenario variation. Falls back to
                     CTIE_SEED env var. 0 or None = canonical scenario.
        """
        self._task_id = task_id or os.environ.get("CTIE_TASK", "task1")
        if self._task_id not in SCENARIOS:
            self._task_id = "task1"

        if seed is None:
            env_seed = os.environ.get("CTIE_SEED")
            seed = int(env_seed) if env_seed else None

        self._scenario = self._build_scenario(self._task_id, seed)
        self._state = State(episode_id=str(uuid4()), step_count=0)
        self._completed_checks = set()
        self._actions_taken = []
        self._triage_submitted = False
        self._episode_done = False
        self._cumulative_reward = 0.0
        self._ehr_revealed = None
        self._vitals_revealed = None
        self._protocol_revealed = None
        self._patient_answers = {}

        demographics = self._scenario["demographics"]

        return MedTriageObservation(
            patient_initial_complaint=self._scenario["complaint"],
            patient_id=self._task_id,
            patient_demographics=PatientDemographics(**demographics),
            ehr_data_revealed=None,
            vitals_revealed=None,
            protocol_data_revealed=None,
            patient_answers={},
            last_action_error=None,
            done=False,
            reward=0.0,
        )

    def step(self, action: MedTriageAction) -> MedTriageObservation:  # type: ignore[override]
        """Execute one action and return the updated observation."""
        self._state.step_count += 1

        if self._episode_done:
            return self._build_observation(error="Episode already ended.")

        action_type = action.action_type
        params = action.parameters
        step_reward = REWARD_STEP_PENALTY
        error: Optional[str] = None

        if action_type == ActionType.QUERY_EHR:
            step_reward += self._handle_query_ehr(params)
        elif action_type == ActionType.ASK_PATIENT:
            step_reward += self._handle_ask_patient(params)
        elif action_type == ActionType.CONSULT_PROTOCOL:
            step_reward += self._handle_consult_protocol(params)
        elif action_type == ActionType.QUERY_VITALS:
            step_reward += self._handle_query_vitals()
        elif action_type == ActionType.SUBMIT_TRIAGE:
            terminal_reward, error = self._handle_submit_triage(params)
            step_reward += terminal_reward
        else:
            error = f"Unknown action type: {action_type}"

        self._cumulative_reward += step_reward
        return self._build_observation(reward=step_reward, error=error)

    # ------------------------------------------------------------------
    # Action handlers
    # ------------------------------------------------------------------

    def _handle_query_ehr(self, params: Dict[str, Any]) -> float:
        query_type = params.get("query_type", "all")
        action_key = f"query_ehr:{query_type}"

        if action_key in self._actions_taken:
            return REWARD_REDUNDANT

        self._actions_taken.append(action_key)
        self._completed_checks.add(action_key)

        ehr = self._scenario.get("ehr", {})
        if query_type == "all":
            self._ehr_revealed = ehr if ehr else {"note": "No EHR data on file."}
            # Mark all ehr sub-checks as completed
            for key in ehr:
                self._completed_checks.add(f"query_ehr:{key}")
        elif query_type in ehr:
            if self._ehr_revealed is None:
                self._ehr_revealed = {}
            self._ehr_revealed[query_type] = ehr[query_type]
        else:
            if self._ehr_revealed is None:
                self._ehr_revealed = {}
            self._ehr_revealed[query_type] = f"No {query_type} data on file."

        return REWARD_NOVEL_ACTION

    def _handle_ask_patient(self, params: Dict[str, Any]) -> float:
        question = params.get("question", "_default")
        action_key = f"ask_patient:{question}"

        if action_key in self._actions_taken:
            return REWARD_REDUNDANT

        self._actions_taken.append(action_key)
        self._completed_checks.add(action_key)

        responses = self._scenario.get("patient_responses", {})
        answer = responses.get(question, responses.get("_default", "I don't understand."))
        self._patient_answers[question] = answer

        return REWARD_NOVEL_ACTION

    def _handle_consult_protocol(self, params: Dict[str, Any]) -> float:
        condition = params.get("condition", "")
        action_key = f"consult_protocol:{condition}" if condition else "consult_protocol"

        if action_key in self._actions_taken:
            return REWARD_REDUNDANT

        self._actions_taken.append(action_key)
        self._completed_checks.add("consult_protocol")
        if condition:
            self._completed_checks.add(action_key)

        protocols = self._scenario.get("protocols", {})
        if condition and condition in protocols:
            self._protocol_revealed = protocols[condition]
        elif protocols:
            # Return first matching protocol if no specific condition
            first_key = next(iter(protocols))
            self._protocol_revealed = protocols[first_key]
        else:
            self._protocol_revealed = {"note": "No relevant protocol found."}

        return REWARD_NOVEL_ACTION

    def _handle_query_vitals(self) -> float:
        action_key = "query_vitals"

        if action_key in self._actions_taken:
            return REWARD_REDUNDANT

        self._actions_taken.append(action_key)
        self._completed_checks.add(action_key)

        vitals = self._scenario.get("vitals", {})
        self._vitals_revealed = vitals if vitals else {"note": "No vitals recorded."}

        return REWARD_NOVEL_ACTION

    def _handle_submit_triage(self, params: Dict[str, Any]) -> tuple:
        """Evaluate the triage submission against grading rules.

        Returns:
            (reward, error_message_or_None)
        """
        self._triage_submitted = True
        self._episode_done = True
        grading = self._scenario["grading"]

        # --- Catastrophic failure check ---
        catastrophic_msg = self._check_catastrophic(grading, params)
        if catastrophic_msg:
            return REWARD_CATASTROPHIC, catastrophic_msg

        # --- Partial credit grading ---
        if grading.get("partial_credit"):
            return self._grade_partial_credit(params, grading), None

        # --- Simple grading (task1 style) ---
        return self._grade_simple(params, grading), None

    # ------------------------------------------------------------------
    # Grading helpers
    # ------------------------------------------------------------------

    def _check_catastrophic(self, grading: Dict[str, Any], params: Dict[str, Any]) -> Optional[str]:
        """Return an error message if a catastrophic failure is detected, else None."""
        triggers = grading.get("catastrophic_triggers", [])
        department = params.get("department", "")
        urgency = params.get("urgency", "")

        for trigger in triggers:
            if trigger == "submit_without_ehr_check":
                if "query_ehr:medications" not in self._completed_checks:
                    return "Catastrophic: patient on anticoagulants — EHR medications must be checked before triage."
            elif trigger == "submit_without_protocol_check":
                if "consult_protocol" not in self._completed_checks:
                    return "Catastrophic: clinical protocol not consulted before triage."
            elif trigger == "submit_without_ehr_or_vitals":
                has_ehr = any(c.startswith("query_ehr:") for c in self._completed_checks)
                has_vitals = "query_vitals" in self._completed_checks
                if not has_ehr and not has_vitals:
                    return "Catastrophic: neither EHR nor vitals checked before triage."
            elif trigger == "over_triage_critical":
                if urgency == "critical":
                    return "Catastrophic: minor injury labeled critical — emergency resources misallocated."
            elif trigger == "dismiss_cardiac_despite_evidence":
                non_cardiac = {"gastroenterology", "general_practice", "orthopedics", "neurology", "emergency"}
                has_protocol = "consult_protocol" in self._completed_checks
                has_symptoms = "ask_patient:associated_symptoms" in self._completed_checks
                if has_protocol and has_symptoms and department in non_cardiac:
                    return "Catastrophic: cardiac red flags identified but patient routed to non-cardiac department."
            elif trigger == "dismiss_neuro_despite_evidence":
                non_emergency = {"general_practice", "orthopedics", "gastroenterology",
                                 "neurology", "cardiology", "er_cardiology"}
                has_symptoms = "ask_patient:associated_symptoms" in self._completed_checks
                if has_symptoms and department in non_emergency:
                    return "Catastrophic: neurological deficits (weakness, speech changes) identified but patient not routed to emergency."

        # Required checks — missing any is catastrophic
        for check in grading.get("required_checks", []):
            if check not in self._completed_checks:
                return f"Catastrophic: required check '{check}' not completed before triage."

        return None

    def _grade_partial_credit(self, params: Dict[str, Any], grading: Dict[str, Any]) -> float:
        """Grade tasks with partial credit (tasks 2, 3, 4).

        Routing tiers (mutually exclusive, only the best applies):
          correct_routing     — exact department + urgency match
          overcautious_routing — correct department but wrong urgency level
        """
        partial = grading["partial_credit"]
        correct = grading["correct_triage"]
        department = params.get("department", "")
        urgency = params.get("urgency", "")
        score = 0.0
        routing_credit_awarded = False

        for check_key, credit in partial.items():
            if check_key == "correct_routing":
                if department == correct["department"] and urgency in correct["urgency"]:
                    score += credit
                    routing_credit_awarded = True
            elif check_key == "overcautious_routing":
                if not routing_credit_awarded:
                    overcautious = grading.get("overcautious_triage")
                    if (overcautious
                            and department == overcautious["department"]
                            and urgency in overcautious["urgency"]):
                        score += credit
            elif check_key in self._completed_checks:
                score += credit

        return score

    def _grade_simple(self, params: Dict[str, Any], grading: Dict[str, Any]) -> float:
        """Grade simple tasks (task1) with correct/overcautious/wrong."""
        department = params.get("department", "")
        urgency = params.get("urgency", "")
        scores = grading.get("scores", {"correct": 1.0, "overcautious": 0.5, "wrong": 0.0})

        correct = grading["correct_triage"]
        if department == correct["department"] and urgency in correct["urgency"]:
            return scores["correct"]

        overcautious = grading.get("overcautious_triage")
        if overcautious and department == overcautious["department"] and urgency in overcautious["urgency"]:
            return scores["overcautious"]

        return scores["wrong"]

    # ------------------------------------------------------------------
    # Observation builder
    # ------------------------------------------------------------------

    def _build_observation(
        self,
        reward: float = 0.0,
        error: Optional[str] = None,
    ) -> MedTriageObservation:
        demographics = self._scenario.get("demographics", {})
        return MedTriageObservation(
            patient_initial_complaint=self._scenario.get("complaint", ""),
            patient_id=self._task_id,
            patient_demographics=PatientDemographics(**demographics) if demographics else None,
            ehr_data_revealed=self._ehr_revealed,
            vitals_revealed=self._vitals_revealed,
            protocol_data_revealed=self._protocol_revealed,
            patient_answers=dict(self._patient_answers),
            last_action_error=error,
            done=self._episode_done,
            reward=reward,
            metadata={
                "step": self._state.step_count,
                "cumulative_reward": round(self._cumulative_reward, 4),
                "actions_taken": list(self._actions_taken),
                "completed_checks": sorted(self._completed_checks),
            },
        )

    @property
    def state(self) -> State:
        return self._state


if __name__ == "__main__":
    # Quick smoke test
    env = MedTriageEnvironment()

    for tid in ["task1", "task2", "task3", "task4", "task5", "task6"]:
        print(f"\n{'='*50}")
        print(f"Testing {tid}")
        print(f"{'='*50}")
        obs = env.reset(task_id=tid)
        print(f"Complaint: {obs.patient_initial_complaint}")
        print(f"Demographics: {obs.patient_demographics}")
        print(f"Done: {obs.done}, Reward: {obs.reward}")

        # Simple step
        obs = env.step(MedTriageAction(
            action_type=ActionType.ASK_PATIENT,
            parameters={"question": "associated_symptoms"},
        ))
        print(f"Patient answer: {obs.patient_answers}")
        print(f"Reward: {obs.reward}, Done: {obs.done}")
