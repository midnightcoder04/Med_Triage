# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""
Data models for the Clinical Triage Investigation Environment (CTIE).

The agent investigates patient complaints by querying EHRs, asking questions,
consulting protocols, and checking vitals before submitting a triage decision.
"""

from enum import Enum
from typing import Any, Dict, List, Optional

from openenv.core.env_server.types import Action, Observation
from pydantic import BaseModel, Field


class ActionType(str, Enum):
    """Available clinical investigation actions."""

    QUERY_EHR = "query_ehr"
    ASK_PATIENT = "ask_patient"
    CONSULT_PROTOCOL = "consult_protocol"
    QUERY_VITALS = "query_vitals"
    SUBMIT_TRIAGE = "submit_triage"


class PatientDemographics(BaseModel):
    """Patient demographic information visible at intake."""

    age: int
    sex: str  # "M" | "F"


class MedTriageAction(Action):
    """Action for the Clinical Triage Investigation Environment.

    Examples:
        {"action_type": "query_ehr", "parameters": {"query_type": "medications"}}
        {"action_type": "ask_patient", "parameters": {"question": "pain_level"}}
        {"action_type": "consult_protocol", "parameters": {"condition": "chest_pain_elderly"}}
        {"action_type": "query_vitals", "parameters": {}}
        {"action_type": "submit_triage", "parameters": {"urgency": "critical", "department": "er_cardiology", "reason": "suspected_MI"}}
    """

    action_type: ActionType = Field(..., description="Type of clinical investigation action")
    parameters: Dict[str, Any] = Field(default_factory=dict, description="Action-specific parameters")


class MedTriageObservation(Observation):
    """Observation from the Clinical Triage Investigation Environment.

    Fields are progressively revealed as the agent queries different data sources.
    The done and reward fields are inherited from the base Observation class.
    """

    # Always visible on reset
    patient_initial_complaint: str = Field(default="", description="The patient's presenting complaint")
    patient_id: str = Field(default="", description="Task identifier")
    patient_demographics: Optional[PatientDemographics] = Field(
        default=None, description="Age/sex, visible from intake"
    )

    # Revealed only when queried
    ehr_data_revealed: Optional[Dict[str, Any]] = Field(
        default=None, description="EHR data, null until queried"
    )
    vitals_revealed: Optional[Dict[str, Any]] = Field(
        default=None, description="Vitals, null until queried"
    )
    protocol_data_revealed: Optional[Dict[str, Any]] = Field(
        default=None, description="Protocol data, null until consulted"
    )
    patient_answers: Dict[str, str] = Field(
        default_factory=dict, description="Q&A log with patient"
    )

    # Feedback
    last_action_error: Optional[str] = Field(
        default=None, description="Error from last invalid action"
    )
