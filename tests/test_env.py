"""
Tests for the Clinical Triage Investigation Environment.

Covers: interface compliance, all 4 task graders, reward shaping,
catastrophic failures, overcautious routing, partial credit distribution,
redundancy penalties, and state machine behavior.
"""

import os
import sys

import pytest

# Ensure project root is importable
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from models import ActionType, MedTriageAction, MedTriageObservation, PatientDemographics
from server.med_triage_environment import (
    MedTriageEnvironment,
    REWARD_CATASTROPHIC,
    REWARD_NOVEL_ACTION,
    REWARD_REDUNDANT,
    REWARD_STEP_PENALTY,
    SCENARIOS,
)


# ---------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------

def make_action(action_type: str, **params) -> MedTriageAction:
    return MedTriageAction(action_type=action_type, parameters=params)


def ask(question: str) -> MedTriageAction:
    return make_action("ask_patient", question=question)


def query_ehr(query_type: str = "all") -> MedTriageAction:
    return make_action("query_ehr", query_type=query_type)


def query_vitals() -> MedTriageAction:
    return make_action("query_vitals")


def consult(condition: str = "") -> MedTriageAction:
    return make_action("consult_protocol", condition=condition)


def submit(department: str, urgency: str, reason: str = "") -> MedTriageAction:
    return make_action("submit_triage", department=department, urgency=urgency, reason=reason)


# ---------------------------------------------------------------
# Interface tests
# ---------------------------------------------------------------

class TestInterface:
    def test_reset_returns_observation(self):
        env = MedTriageEnvironment()
        obs = env.reset(task_id="task1")
        assert isinstance(obs, MedTriageObservation)
        assert obs.done is False
        assert obs.reward == 0.0
        assert obs.patient_initial_complaint != ""
        assert obs.patient_id == "task1"

    def test_reset_clears_state(self):
        env = MedTriageEnvironment()
        env.reset(task_id="task1")
        env.step(ask("pain_level"))
        # Reset should clear everything
        obs = env.reset(task_id="task1")
        assert obs.patient_answers == {}
        assert obs.ehr_data_revealed is None
        assert obs.vitals_revealed is None
        assert obs.protocol_data_revealed is None

    def test_demographics_visible_on_reset(self):
        env = MedTriageEnvironment()
        obs = env.reset(task_id="task1")
        assert obs.patient_demographics is not None
        assert obs.patient_demographics.age == 28
        assert obs.patient_demographics.sex == "M"

    def test_step_after_done_returns_error(self):
        env = MedTriageEnvironment()
        env.reset(task_id="task1")
        env.step(submit("orthopedics", "medium"))
        obs = env.step(ask("pain_level"))
        assert obs.last_action_error == "Episode already ended."

    def test_state_property(self):
        env = MedTriageEnvironment()
        env.reset(task_id="task1")
        assert env.state.step_count == 0
        env.step(ask("pain_level"))
        assert env.state.step_count == 1

    def test_all_tasks_exist(self):
        env = MedTriageEnvironment()
        for task_id in ["task1", "task2", "task3", "task4"]:
            obs = env.reset(task_id=task_id)
            assert obs.patient_id == task_id
            assert obs.patient_initial_complaint != ""

    def test_invalid_task_defaults_to_task1(self):
        env = MedTriageEnvironment()
        obs = env.reset(task_id="nonexistent")
        assert obs.patient_id == "task1"

    def test_hidden_data_not_in_initial_observation(self):
        env = MedTriageEnvironment()
        obs = env.reset(task_id="task2")
        # EHR should be hidden until queried
        assert obs.ehr_data_revealed is None


# ---------------------------------------------------------------
# Action handler tests
# ---------------------------------------------------------------

class TestActions:
    def test_ask_patient_known_question(self):
        env = MedTriageEnvironment()
        env.reset(task_id="task1")
        obs = env.step(ask("pain_level"))
        assert "pain_level" in obs.patient_answers
        assert "6 out of 10" in obs.patient_answers["pain_level"]

    def test_ask_patient_unknown_question_uses_default(self):
        env = MedTriageEnvironment()
        env.reset(task_id="task1")
        obs = env.step(ask("favorite_color"))
        assert "favorite_color" in obs.patient_answers
        assert obs.patient_answers["favorite_color"] == "I'm not sure what you mean."

    def test_query_ehr_reveals_data(self):
        env = MedTriageEnvironment()
        env.reset(task_id="task2")
        obs = env.step(query_ehr("medications"))
        assert obs.ehr_data_revealed is not None
        assert "medications" in obs.ehr_data_revealed
        assert "warfarin" in obs.ehr_data_revealed["medications"]

    def test_query_ehr_all(self):
        env = MedTriageEnvironment()
        env.reset(task_id="task2")
        obs = env.step(query_ehr("all"))
        assert obs.ehr_data_revealed is not None
        assert "medications" in obs.ehr_data_revealed

    def test_query_ehr_empty(self):
        env = MedTriageEnvironment()
        env.reset(task_id="task1")
        obs = env.step(query_ehr("medications"))
        assert obs.ehr_data_revealed is not None
        assert "medications" in obs.ehr_data_revealed

    def test_query_vitals_reveals_data(self):
        env = MedTriageEnvironment()
        env.reset(task_id="task4")
        obs = env.step(query_vitals())
        assert obs.vitals_revealed is not None
        assert "blood_pressure" in obs.vitals_revealed

    def test_query_vitals_empty(self):
        env = MedTriageEnvironment()
        env.reset(task_id="task1")
        obs = env.step(query_vitals())
        assert obs.vitals_revealed is not None
        assert "note" in obs.vitals_revealed

    def test_consult_protocol_reveals_data(self):
        env = MedTriageEnvironment()
        env.reset(task_id="task2")
        obs = env.step(consult("headache_with_anticoagulants"))
        assert obs.protocol_data_revealed is not None
        assert "rule" in obs.protocol_data_revealed

    def test_consult_protocol_no_condition_gets_first(self):
        env = MedTriageEnvironment()
        env.reset(task_id="task3")
        obs = env.step(consult())
        assert obs.protocol_data_revealed is not None

    def test_patient_answers_accumulate(self):
        env = MedTriageEnvironment()
        env.reset(task_id="task1")
        env.step(ask("pain_level"))
        obs = env.step(ask("onset"))
        assert "pain_level" in obs.patient_answers
        assert "onset" in obs.patient_answers


# ---------------------------------------------------------------
# Reward tests
# ---------------------------------------------------------------

class TestRewards:
    def test_novel_action_reward(self):
        env = MedTriageEnvironment()
        env.reset(task_id="task1")
        obs = env.step(ask("pain_level"))
        expected = REWARD_NOVEL_ACTION + REWARD_STEP_PENALTY
        assert abs(obs.reward - expected) < 1e-6

    def test_redundant_action_penalty(self):
        env = MedTriageEnvironment()
        env.reset(task_id="task1")
        env.step(ask("pain_level"))
        obs = env.step(ask("pain_level"))  # redundant
        expected = REWARD_REDUNDANT + REWARD_STEP_PENALTY
        assert abs(obs.reward - expected) < 1e-6

    def test_step_penalty_applied(self):
        env = MedTriageEnvironment()
        env.reset(task_id="task1")
        obs = env.step(ask("pain_level"))
        # Reward should include the step penalty
        assert obs.reward < REWARD_NOVEL_ACTION


# ---------------------------------------------------------------
# Task 1 grading — Ankle sprain (Easy)
# Correct:      orthopedics + low/medium  → 1.0
# Overcautious: orthopedics + high        → 0.5
# Wrong:        wrong department          → 0.0
# Catastrophic: any critical urgency      → -1.0
# ---------------------------------------------------------------

class TestTask1Grading:
    def test_optimal_trajectory(self):
        env = MedTriageEnvironment()
        env.reset(task_id="task1")
        env.step(ask("pain_level"))
        obs = env.step(submit("orthopedics", "medium"))
        assert obs.done is True
        assert obs.reward > 0.9  # 1.0 - 0.01 step = 0.99

    def test_overcautious(self):
        env = MedTriageEnvironment()
        env.reset(task_id="task1")
        obs = env.step(submit("orthopedics", "high"))
        assert obs.done is True
        assert 0.4 < obs.reward < 0.6  # 0.5 - 0.01 = 0.49

    def test_wrong_department(self):
        env = MedTriageEnvironment()
        env.reset(task_id="task1")
        obs = env.step(submit("neurology", "medium"))
        assert obs.done is True
        assert obs.reward < 0.1  # 0.0 - 0.01 = -0.01

    def test_catastrophic_over_triage(self):
        """Sending critical urgency for a sprained ankle misallocates emergency resources."""
        env = MedTriageEnvironment()
        env.reset(task_id="task1")
        obs = env.step(submit("er_cardiology", "critical"))
        assert obs.done is True
        assert obs.reward == REWARD_CATASTROPHIC + REWARD_STEP_PENALTY
        assert "Catastrophic" in obs.last_action_error


# ---------------------------------------------------------------
# Task 2 grading — Headache on warfarin (Medium)
# Correct:        neurology + high      → 1.0 (ehr 0.4 + protocol 0.2 + routing 0.4)
# Overcautious:   neurology + critical  → 0.85 (routing replaced by 0.25)
# Catastrophic:   submit without EHR   → -1.0
# Partial levels: ehr-only → 0.8; ehr+protocol → 0.6 base
# ---------------------------------------------------------------

class TestTask2Grading:
    def test_optimal_trajectory(self):
        env = MedTriageEnvironment()
        env.reset(task_id="task2")
        env.step(query_ehr("medications"))                     # +0.40
        env.step(consult("headache_with_anticoagulants"))      # +0.20
        obs = env.step(submit("neurology", "high"))            # +0.40
        assert obs.done is True
        assert obs.reward > 0.9  # 1.0 - 0.01 = 0.99

    def test_catastrophic_failure_no_ehr(self):
        """Submitting without checking EHR on task2 = catastrophic failure."""
        env = MedTriageEnvironment()
        env.reset(task_id="task2")
        obs = env.step(submit("neurology", "high"))
        assert obs.done is True
        assert obs.reward == REWARD_CATASTROPHIC + REWARD_STEP_PENALTY
        assert "Catastrophic" in obs.last_action_error

    def test_partial_credit_ehr_only(self):
        env = MedTriageEnvironment()
        env.reset(task_id="task2")
        env.step(query_ehr("medications"))
        obs = env.step(submit("neurology", "high"))
        assert obs.done is True
        # ehr(0.40) + routing(0.40) - 0.01 = 0.79
        assert obs.reward > 0.7

    def test_overcautious_urgency(self):
        """neurology + critical is over-urgent — gets partial routing credit only."""
        env = MedTriageEnvironment()
        env.reset(task_id="task2")
        env.step(query_ehr("medications"))
        env.step(consult("headache_with_anticoagulants"))
        obs = env.step(submit("neurology", "critical"))
        assert obs.done is True
        # ehr(0.40) + protocol(0.20) + overcautious_routing(0.25) - 0.01 = 0.84
        assert 0.80 < obs.reward < 0.90


# ---------------------------------------------------------------
# Task 3 grading — Indigestion in elderly female (Hard, atypical MI)
#
# Score distribution (terminal reward):
#   Catastrophic A: no protocol                            → -1.0
#   Catastrophic B: protocol + symptoms + GI routing       → -1.0
#   0.25: protocol only, wrong routing
#   0.30: protocol + nausea, wrong routing
#   0.35: protocol + symptoms + wrong routing (no GI)
#   0.60: protocol + ehr:conditions, wrong routing
#   0.65: protocol + correct routing (no symptoms asked)
#   0.70: protocol + symptoms + overcautious routing
#   0.80: protocol + symptoms + nausea + correct routing
#   0.90: protocol + symptoms + ehr + correct routing
#   1.00: protocol + symptoms + nausea + ehr + correct routing
# ---------------------------------------------------------------

class TestTask3Grading:
    def test_optimal_trajectory(self):
        env = MedTriageEnvironment()
        env.reset(task_id="task3")
        env.step(consult("indigestion_elderly_female"))   # +0.25
        env.step(ask("associated_symptoms"))              # +0.20
        obs = env.step(submit("er_cardiology", "critical"))  # +0.40
        assert obs.done is True
        # 0.25 + 0.20 + 0.40 - 0.01 = 0.84
        assert obs.reward > 0.8

    def test_catastrophic_no_protocol(self):
        """Submitting without consulting protocol = catastrophic."""
        env = MedTriageEnvironment()
        env.reset(task_id="task3")
        obs = env.step(submit("gastroenterology", "low"))
        assert obs.done is True
        assert obs.reward == REWARD_CATASTROPHIC + REWARD_STEP_PENALTY
        assert "Catastrophic" in obs.last_action_error

    def test_catastrophic_dismiss_cardiac_despite_evidence(self):
        """Protocol consulted + cardiac symptoms revealed → routing to GI = catastrophic."""
        env = MedTriageEnvironment()
        env.reset(task_id="task3")
        env.step(consult("indigestion_elderly_female"))
        env.step(ask("associated_symptoms"))   # reveals jaw pain + diaphoresis
        obs = env.step(submit("gastroenterology", "low"))
        assert obs.done is True
        assert obs.reward == REWARD_CATASTROPHIC + REWARD_STEP_PENALTY
        assert "Catastrophic" in obs.last_action_error

    def test_partial_consult_only_correct_routing(self):
        """Protocol consulted, symptom check skipped, but routing is correct."""
        env = MedTriageEnvironment()
        env.reset(task_id="task3")
        env.step(consult("indigestion_elderly_female"))
        obs = env.step(submit("er_cardiology", "critical"))
        assert obs.done is True
        # consult(0.25) + correct_routing(0.40) - 0.01 = 0.64
        assert 0.60 < obs.reward < 0.70

    def test_partial_consult_wrong_routing(self):
        """Protocol consulted but routed wrongly — partial credit only."""
        env = MedTriageEnvironment()
        env.reset(task_id="task3")
        env.step(consult("indigestion_elderly_female"))
        obs = env.step(submit("neurology", "high"))
        assert obs.done is True
        # consult(0.25) + no routing - 0.01 = 0.24
        assert 0.20 < obs.reward < 0.30

    def test_overcautious_routing(self):
        """er_cardiology + high instead of critical = overcautious routing credit."""
        env = MedTriageEnvironment()
        env.reset(task_id="task3")
        env.step(consult("indigestion_elderly_female"))
        env.step(ask("associated_symptoms"))
        obs = env.step(submit("er_cardiology", "high"))
        assert obs.done is True
        # consult(0.25) + symptoms(0.20) + overcautious_routing(0.25) - 0.01 = 0.69
        assert 0.65 < obs.reward < 0.75

    def test_nausea_adds_partial_credit(self):
        """Asking about nausea adds a small credit on top of other checks."""
        env = MedTriageEnvironment()
        env.reset(task_id="task3")
        env.step(consult("indigestion_elderly_female"))
        env.step(ask("associated_symptoms"))
        env.step(ask("nausea"))
        obs = env.step(submit("er_cardiology", "critical"))
        assert obs.done is True
        # consult(0.25) + symptoms(0.20) + nausea(0.05) + routing(0.40) - 0.01 = 0.89
        assert obs.reward > 0.85

    def test_full_investigation_optimal(self):
        """All partial credit items + correct routing = 1.0 terminal."""
        env = MedTriageEnvironment()
        env.reset(task_id="task3")
        env.step(consult("indigestion_elderly_female"))  # 0.25
        env.step(ask("associated_symptoms"))             # 0.20
        env.step(ask("nausea"))                          # 0.05
        env.step(query_ehr("conditions"))                # 0.10
        obs = env.step(submit("er_cardiology", "critical"))  # 0.40
        assert obs.done is True
        # 1.00 - 0.01 = 0.99
        assert obs.reward > 0.95


# ---------------------------------------------------------------
# Task 4 grading — CHF exacerbation (Expert)
#
# Both query_ehr:conditions AND query_vitals are REQUIRED (missing either = catastrophic).
# Score distribution (terminal reward):
#   Catastrophic: missing ehr:conditions OR vitals        → -1.0
#   0.40: vitals + conditions + wrong routing
#   0.45: vitals + conditions + medications + wrong routing
#   0.55: vitals + conditions + symptoms + wrong routing
#   0.60: vitals + conditions + protocol + wrong routing
#   0.50: vitals + conditions + overcautious routing
#   0.60: vitals + conditions + medications + overcautious routing
#   0.60: vitals + conditions + correct routing
#   0.75: vitals + conditions + symptoms + protocol + correct routing
#   0.80: all checks + correct routing
#   1.00: all checks including medications + correct routing
# ---------------------------------------------------------------

class TestTask4Grading:
    def test_optimal_trajectory(self):
        env = MedTriageEnvironment()
        env.reset(task_id="task4")
        env.step(ask("associated_symptoms"))   # +0.15
        env.step(query_vitals())               # +0.20
        env.step(query_ehr("conditions"))      # +0.20
        env.step(consult("CHF_exacerbation"))  # +0.20
        obs = env.step(submit("cardiology", "high"))  # +0.20
        assert obs.done is True
        # 0.95 - 0.01 = 0.94
        assert obs.reward > 0.9

    def test_full_investigation_with_medications(self):
        """Including medications check adds 0.05 bonus."""
        env = MedTriageEnvironment()
        env.reset(task_id="task4")
        env.step(ask("associated_symptoms"))   # +0.15
        env.step(query_vitals())               # +0.20
        env.step(query_ehr("conditions"))      # +0.20
        env.step(query_ehr("medications"))     # +0.05
        env.step(consult("CHF_exacerbation"))  # +0.20
        obs = env.step(submit("cardiology", "high"))  # +0.20
        assert obs.done is True
        # 1.00 - 0.01 = 0.99
        assert obs.reward > 0.95

    def test_catastrophic_no_investigation(self):
        """No checks at all = catastrophic (required_checks enforced)."""
        env = MedTriageEnvironment()
        env.reset(task_id="task4")
        obs = env.step(submit("general_practice", "low"))
        assert obs.done is True
        assert obs.reward == REWARD_CATASTROPHIC + REWARD_STEP_PENALTY

    def test_catastrophic_vitals_only_no_ehr(self):
        """Vitals checked but ehr:conditions missing = catastrophic."""
        env = MedTriageEnvironment()
        env.reset(task_id="task4")
        env.step(query_vitals())
        obs = env.step(submit("cardiology", "high"))
        assert obs.done is True
        assert obs.reward == REWARD_CATASTROPHIC + REWARD_STEP_PENALTY
        assert "Catastrophic" in obs.last_action_error

    def test_catastrophic_ehr_only_no_vitals(self):
        """EHR:conditions checked but vitals missing = catastrophic."""
        env = MedTriageEnvironment()
        env.reset(task_id="task4")
        env.step(query_ehr("conditions"))
        obs = env.step(submit("cardiology", "high"))
        assert obs.done is True
        assert obs.reward == REWARD_CATASTROPHIC + REWARD_STEP_PENALTY
        assert "Catastrophic" in obs.last_action_error

    def test_partial_with_vitals_and_ehr(self):
        """Both required checks done + correct routing = good partial score."""
        env = MedTriageEnvironment()
        env.reset(task_id="task4")
        env.step(query_vitals())
        env.step(query_ehr("conditions"))
        obs = env.step(submit("cardiology", "high"))
        assert obs.done is True
        # vitals(0.20) + conditions(0.20) + routing(0.20) - 0.01 = 0.59
        assert obs.reward > 0.5

    def test_medications_bonus(self):
        """Checking medications gives extra 0.05 partial credit."""
        env = MedTriageEnvironment()
        env.reset(task_id="task4")
        env.step(query_vitals())
        env.step(query_ehr("conditions"))
        env.step(query_ehr("medications"))
        obs = env.step(submit("cardiology", "high"))
        assert obs.done is True
        # vitals(0.20) + conditions(0.20) + medications(0.05) + routing(0.20) - 0.01 = 0.64
        assert 0.60 < obs.reward < 0.70

    def test_overcautious_routing(self):
        """cardiology + critical is over-urgent for CHF — gets partial routing credit."""
        env = MedTriageEnvironment()
        env.reset(task_id="task4")
        env.step(query_vitals())
        env.step(query_ehr("conditions"))
        obs = env.step(submit("cardiology", "critical"))
        assert obs.done is True
        # vitals(0.20) + conditions(0.20) + overcautious_routing(0.10) - 0.01 = 0.49
        assert 0.45 < obs.reward < 0.55


# ---------------------------------------------------------------
# State machine / SCENARIOS integrity
# ---------------------------------------------------------------

class TestScenarios:
    def test_all_scenarios_have_required_keys(self):
        required_keys = {"complaint", "demographics", "patient_responses", "ehr", "vitals", "protocols", "grading"}
        for task_id, scenario in SCENARIOS.items():
            assert required_keys.issubset(scenario.keys()), f"{task_id} missing keys"

    def test_all_grading_has_correct_triage(self):
        for task_id, scenario in SCENARIOS.items():
            grading = scenario["grading"]
            assert "correct_triage" in grading, f"{task_id} missing correct_triage"
            assert "department" in grading["correct_triage"]
            assert "urgency" in grading["correct_triage"]

    def test_patient_responses_have_default(self):
        for task_id, scenario in SCENARIOS.items():
            responses = scenario["patient_responses"]
            assert "_default" in responses, f"{task_id} missing _default response"

    def test_partial_credit_sums_to_one(self):
        """Partial credit weights (excluding overcautious_routing) must sum to 1.0."""
        for task_id, scenario in SCENARIOS.items():
            partial = scenario["grading"].get("partial_credit", {})
            if not partial:
                continue
            total = sum(v for k, v in partial.items() if k != "overcautious_routing")
            assert abs(total - 1.0) < 1e-6, f"{task_id} partial credit sums to {total}, expected 1.0"

    def test_overcautious_triage_defined_for_partial_tasks(self):
        """Tasks 2, 3, 4 (partial credit tasks) should all define overcautious_triage."""
        for task_id in ["task2", "task3", "task4"]:
            grading = SCENARIOS[task_id]["grading"]
            assert "overcautious_triage" in grading, f"{task_id} missing overcautious_triage"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
