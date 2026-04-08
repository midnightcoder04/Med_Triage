# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Clinical Triage Investigation Environment Client."""

from typing import Dict

from openenv.core import EnvClient
from openenv.core.client_types import StepResult
from openenv.core.env_server.types import State

from .models import MedTriageAction, MedTriageObservation, PatientDemographics


class MedTriageEnv(
    EnvClient[MedTriageAction, MedTriageObservation, State]
):
    """
    Client for the Clinical Triage Investigation Environment.

    This client maintains a persistent WebSocket connection to the environment server,
    enabling efficient multi-step interactions with lower latency.
    Each client instance has its own dedicated environment session on the server.

    Example:
        >>> with MedTriageEnv(base_url="http://localhost:8000") as client:
        ...     result = client.reset()
        ...     print(result.observation.patient_initial_complaint)
        ...
        ...     result = client.step(MedTriageAction(
        ...         action_type="ask_patient",
        ...         parameters={"question": "pain_level"}
        ...     ))
        ...     print(result.observation.patient_answers)
    """

    def _step_payload(self, action: MedTriageAction) -> Dict:
        """Convert MedTriageAction to JSON payload for step message."""
        return {
            "action_type": action.action_type.value,
            "parameters": action.parameters,
        }

    def _parse_result(self, payload: Dict) -> StepResult[MedTriageObservation]:
        """Parse server response into StepResult[MedTriageObservation]."""
        obs_data = payload.get("observation", {})

        demographics_data = obs_data.get("patient_demographics")
        demographics = PatientDemographics(**demographics_data) if demographics_data else None

        observation = MedTriageObservation(
            patient_initial_complaint=obs_data.get("patient_initial_complaint", ""),
            patient_id=obs_data.get("patient_id", ""),
            patient_demographics=demographics,
            ehr_data_revealed=obs_data.get("ehr_data_revealed"),
            vitals_revealed=obs_data.get("vitals_revealed"),
            protocol_data_revealed=obs_data.get("protocol_data_revealed"),
            patient_answers=obs_data.get("patient_answers", {}),
            last_action_error=obs_data.get("last_action_error"),
            done=payload.get("done", False),
            reward=payload.get("reward"),
            metadata=obs_data.get("metadata", {}),
        )

        return StepResult(
            observation=observation,
            reward=payload.get("reward"),
            done=payload.get("done", False),
        )

    def _parse_state(self, payload: Dict) -> State:
        """Parse server response into State object."""
        return State(
            episode_id=payload.get("episode_id"),
            step_count=payload.get("step_count", 0),
        )
