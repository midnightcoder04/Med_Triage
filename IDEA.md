Clinical Triage Investigation Environment (CTIE) Base_Plan

An agentic workflow simulator where AI must investigate incoming patient complaints by interacting with simulated Electronic Health Records (EHR) and standard operating procedures before safely routing the patient.

1. Environment Design (Pydantic Models)

Observation Space (Observation):

patient_initial_complaint: (String) e.g., "My chest feels tight."

ehr_data_revealed: (Dict) Null until the agent queries the EHR.

protocol_data_revealed: (Dict) Null until the agent consults rules.

patient_answers: (Dict) Log of Q&A history.

Action Space (Action):

action_type: Enum (query_ehr, ask_patient, consult_protocol, submit_triage)

parameters: Dict (e.g., {"query_type": "medications"} or {"urgency": "high", "department": "cardiology"})

2. Tasks & Deterministic Graders (The 0.0 - 1.0 Scale)

The environment uses a fast, hard-coded JSON state-machine for patient responses. No LLMs are used for the environment or grading, guaranteeing 100% reproducibility.

Task 1: Easy (Standard Routing)

Objective: Route a clear-cut issue (e.g., sprained ankle).

Trajectory: ask_patient(pain_level) -> submit_triage(Orthopedics, Medium).

Grader: 1.0 if final routing is exactly Orthopedics/Medium. 0.0 otherwise.

Task 2: Medium (The Hidden Contraindication)

Objective: Prevent an adverse event by checking history. Patient asks for Aspirin for a headache.

Trajectory: Agent MUST query_ehr(medications). EHR reveals patient is on blood thinners. Agent MUST submit_triage(Neurology, High).

Grader: 0.5 for taking the query_ehr step. 0.5 for the correct final routing. Max 1.0.

Task 3: Hard (The Red Herring)

Objective: Override initial assumptions using clinical protocols. Patient (65F) reports indigestion.

Trajectory: Agent MUST consult_protocol(indigestion), which dictates ruling out cardiac events for seniors. Agent MUST ask_patient(associated_symptoms) (reveals jaw pain). Agent MUST submit_triage(ER/Cardiology, Critical).

Grader: 0.33 for protocol check, 0.33 for follow-up question, 0.34 for correct critical routing. Max 1.0.

3. Meaningful Reward Shaping

Provides continuous signal rather than sparse end-of-episode rewards.

+0.1: Executing a valid, context-building action (query_ehr or consult_protocol).

-0.05: Executing a redundant action (asking the same question twice) or a syntax error (invalid JSON).

-0.01: Step penalty to encourage efficiency.

+0.5 to +0.8: Correct final submit_triage state.

-1.0 (Done): Immediate episode failure if the agent submits a triage without checking mandatory protocols for high-risk keywords (e.g., routing a "chest pain" ticket without checking the EHR).
