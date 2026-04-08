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

import os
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
}

# Step reward constants
REWARD_NOVEL_ACTION = 0.10
REWARD_REDUNDANT = -0.05
REWARD_STEP_PENALTY = -0.01
REWARD_CATASTROPHIC = -1.0
REWARD_FALSE_URGENCY = -0.10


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

    def reset(self, task_id: Optional[str] = None) -> MedTriageObservation:
        """Reset the environment for a new episode.

        Args:
            task_id: Which task to load (task1-task4). Falls back to
                     CTIE_TASK env var, then defaults to "task1".
        """
        self._task_id = task_id or os.environ.get("CTIE_TASK", "task1")
        if self._task_id not in SCENARIOS:
            self._task_id = "task1"

        self._scenario = SCENARIOS[self._task_id]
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

    for tid in ["task1", "task2", "task3", "task4"]:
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
