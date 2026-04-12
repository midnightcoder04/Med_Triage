"""
Custom Gradio UI for the Clinical Triage Investigation Environment.

Provides an intuitive clinical interface where a human tester can
investigate a patient scenario step-by-step: ask the patient questions,
query EHR/vitals, consult protocols, and submit a triage decision.

Mounted as a "Custom" tab alongside the default OpenEnv playground
via the ``gradio_builder`` parameter of ``create_app()``.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import gradio as gr


# ── Constants ────────────────────────────────────────────────────────────────

TASK_CHOICES = [
    ("task1 — Standard Routing (easy)", "task1"),
    ("task2 — Hidden Contraindication (medium)", "task2"),
    ("task3 — The Red Herring (hard)", "task3"),
    ("task4 — The Silent Emergency (medium)", "task4"),
    ("task5 — The Dizzy Spell (hard)", "task5"),
    ("task6 — The Stomach Bug (medium)", "task6"),
]

QUESTION_CHOICES = [
    "associated_symptoms",
    "pain_level",
    "onset",
    "duration",
    "nausea",
    "mobility",
    "pain_location",
    "headache_duration",
]

EHR_CHOICES = ["all", "medications", "conditions", "allergies"]

URGENCY_CHOICES = ["low", "medium", "high", "critical"]

DEPARTMENT_CHOICES = [
    "orthopedics",
    "neurology",
    "er_cardiology",
    "cardiology",
    "gastroenterology",
    "general_practice",
    "emergency",
]

MAX_STEPS = 10

CSS = """
/* ── Section cards ──────────────────────────────────────────────────── */
.card {
    border: 1px solid var(--border-color-primary) !important;
    padding: 16px 18px !important;
    margin-bottom: 12px !important;
    background: var(--background-fill-secondary) !important;
}
.dark .card {
    border-color: var(--border-color-primary) !important;
}

/* ── Section titles inside cards ────────────────────────────────────── */
.card-title {
    margin: 0 0 8px 0 !important;
    font-size: 0.8rem !important;
    font-weight: 700 !important;
    text-transform: uppercase !important;
    letter-spacing: 0.06em !important;
    color: var(--block-label-text-color) !important;
}
.card-title p {
    margin: 0 !important;
    font-size: inherit !important;
    font-weight: inherit !important;
    text-transform: inherit !important;
    letter-spacing: inherit !important;
    color: inherit !important;
}

/* ── Patient card accent ────────────────────────────────────────────── */
.patient-card {
    border-left: 4px solid var(--primary-500) !important;
}

/* ── Status bar ─────────────────────────────────────────────────────── */
.status-bar {
    border: 1px solid var(--border-color-primary) !important;
    padding: 10px 18px !important;
    background: var(--background-fill-secondary) !important;
    margin-top: 4px !important;
}
.status-bar p {
    margin: 0 !important;
    font-family: var(--font-mono) !important;
    font-size: 0.85rem !important;
}

/* ── Scrollable log ─────────────────────────────────────────────────── */
.log-box {
    max-height: 380px !important;
    overflow-y: auto !important;
    border: 1px solid var(--border-color-primary) !important;
    padding: 14px 18px !important;
    background: var(--block-background-fill) !important;
}

/* ── Action parameter area: fixed height to prevent layout jump ────── */
.action-params {
    min-height: 64px !important;
}

/* ── Tighter internal spacing for markdown inside cards ──────────── */
.card .prose, .card .markdown-text {
    font-size: 0.92rem !important;
    line-height: 1.55 !important;
}
.log-box .prose, .log-box .markdown-text {
    font-size: 0.88rem !important;
}

/* ── Submit button: danger-colored ──────────────────────────────────── */
.submit-btn {
    background: #b91c1c !important;
    border-color: #b91c1c !important;
    color: #fff !important;
}
.submit-btn:hover {
    background: #991b1b !important;
    border-color: #991b1b !important;
}

/* ── Override Gradio default padding on inner components ─────────── */
.card .gr-dropdown, .card .gr-textbox, .card .gr-number {
    margin-bottom: 0 !important;
}

/* ── Evidence accordion tweaks ──────────────────────────────────────── */
.evidence-section .label-wrap {
    padding: 8px 0 !important;
}
"""


# ── Formatting helpers ───────────────────────────────────────────────────────

def _fmt_patient_card(obs: Dict[str, Any]) -> str:
    demo = obs.get("patient_demographics") or {}
    age = demo.get("age", "?")
    sex = {"M": "Male", "F": "Female"}.get(demo.get("sex", ""), demo.get("sex", "?"))
    complaint = obs.get("patient_initial_complaint", "")
    return (
        f"**Age:** {age} &nbsp;&nbsp; **Sex:** {sex}\n\n"
        f"*\"{complaint}\"*"
    )


def _fmt_ehr(obs: Dict[str, Any]) -> str:
    data = obs.get("ehr_data_revealed")
    if not data:
        return "*Not yet queried*"
    lines = []
    for key, val in data.items():
        if isinstance(val, dict):
            items = ", ".join(f"**{k}**: {v}" for k, v in val.items())
            lines.append(f"**{key.title()}:** {items}")
        elif isinstance(val, list):
            lines.append(f"**{key.title()}:** {', '.join(str(v) for v in val)}")
        else:
            lines.append(f"**{key.title()}:** {val}")
    return "  \n".join(lines) if lines else "*No EHR data on file*"


def _fmt_vitals(obs: Dict[str, Any]) -> str:
    data = obs.get("vitals_revealed")
    if not data:
        return "*Not yet queried*"
    if "note" in data:
        return f"*{data['note']}*"
    lines = [f"**{k.replace('_', ' ').title()}:** {v}" for k, v in data.items()]
    return "  \n".join(lines)


def _fmt_protocol(obs: Dict[str, Any]) -> str:
    data = obs.get("protocol_data_revealed")
    if not data:
        return "*Not yet consulted*"
    if "note" in data:
        return f"*{data['note']}*"
    lines = []
    for k, v in data.items():
        if isinstance(v, list):
            lines.append(f"**{k.replace('_', ' ').title()}:** {', '.join(str(i) for i in v)}")
        else:
            lines.append(f"**{k.replace('_', ' ').title()}:** {v}")
    return "  \n".join(lines)


def _fmt_step_response(action_type: str, obs: Dict[str, Any], question: str = "") -> str:
    """Format the environment response for the investigation log."""
    if action_type == "ask_patient":
        answers = obs.get("patient_answers", {})
        answer = answers.get(question, "")
        return f'> *"{answer}"*' if answer else "> *(no answer)*"
    elif action_type == "query_ehr":
        return _fmt_ehr(obs)
    elif action_type == "query_vitals":
        return _fmt_vitals(obs)
    elif action_type == "consult_protocol":
        return _fmt_protocol(obs)
    elif action_type == "submit_triage":
        error = obs.get("last_action_error")
        return f"**{error}**" if error else "Triage accepted."
    return ""


def _fmt_status(step: int, label: str, score: Optional[float] = None) -> str:
    score_text = f"**{score:.2f}**" if score is not None else "--"
    return (
        f"Steps **{step}** / {MAX_STEPS}"
        f" &nbsp;&nbsp;&bull;&nbsp;&nbsp; "
        f"Score {score_text}"
        f" &nbsp;&nbsp;&bull;&nbsp;&nbsp; "
        f"{label}"
    )


# ── Builder (called by OpenEnv create_app) ────────────────────────────────────

def build_triage_ui(
    web_manager: Any,
    action_fields: Any,
    metadata: Any,
    is_chat_env: bool,
    title: str,
    quick_start_md: Optional[str],
) -> gr.Blocks:
    """Build a clinical triage Gradio UI."""

    with gr.Blocks(title="Clinical Triage Investigation", css=CSS) as demo:
        # ── Hidden state ─────────────────────────────────────────────
        log_state = gr.State([])
        episode_active = gr.State(False)
        step_counter = gr.State(0)

        # ── Header ───────────────────────────────────────────────────
        gr.Markdown(
            "# Clinical Triage Investigation\n"
            "Investigate a patient scenario step-by-step, then submit your triage decision.",
        )

        with gr.Row(equal_height=False):
            # ════════════════════════════════════════════════════════════
            #  LEFT COLUMN — setup, patient, evidence
            # ════════════════════════════════════════════════════════════
            with gr.Column(scale=1, min_width=320):

                # ── Setup card ───────────────────────────────────
                with gr.Group(elem_classes="card"):
                    gr.Markdown("SCENARIO", elem_classes="card-title")
                    task_dropdown = gr.Dropdown(
                        choices=TASK_CHOICES,
                        value="task1",
                        label="Task",
                        container=True,
                    )
                    seed_input = gr.Number(
                        label="Seed (0 = default)",
                        value=0,
                        precision=0,
                        container=True,
                    )
                    reset_btn = gr.Button(
                        "Start Episode",
                        variant="primary",
                        size="lg",
                    )

                # ── Patient card ─────────────────────────────────
                with gr.Group(elem_classes="card patient-card"):
                    gr.Markdown("PATIENT", elem_classes="card-title")
                    patient_card = gr.Markdown(
                        "*Select a task and click **Start Episode***"
                    )

                # ── Evidence collected ───────────────────────────
                with gr.Group(elem_classes="card"):
                    gr.Markdown("EVIDENCE", elem_classes="card-title")
                    with gr.Accordion(
                        "EHR (Electronic Health Record)",
                        open=False,
                        elem_classes="evidence-section",
                    ):
                        ehr_display = gr.Markdown("*Not yet queried*")
                    with gr.Accordion(
                        "Vitals",
                        open=False,
                        elem_classes="evidence-section",
                    ):
                        vitals_display = gr.Markdown("*Not yet queried*")
                    with gr.Accordion(
                        "Clinical Protocol",
                        open=False,
                        elem_classes="evidence-section",
                    ):
                        protocol_display = gr.Markdown("*Not yet consulted*")

            # ════════════════════════════════════════════════════════════
            #  RIGHT COLUMN — actions, log, status
            # ════════════════════════════════════════════════════════════
            with gr.Column(scale=2, min_width=480):

                # ── Action card ──────────────────────────────────
                with gr.Group(elem_classes="card"):
                    gr.Markdown("ACTION", elem_classes="card-title")

                    action_radio = gr.Radio(
                        choices=[
                            ("Ask Patient", "ask_patient"),
                            ("Query EHR", "query_ehr"),
                            ("Query Vitals", "query_vitals"),
                            ("Consult Protocol", "consult_protocol"),
                            ("Submit Triage", "submit_triage"),
                        ],
                        value="ask_patient",
                        label="Choose an action",
                    )

                    # ── Parameter sub-forms ──────────────────────
                    with gr.Group(
                        visible=True,
                        elem_classes="action-params",
                    ) as ask_group:
                        question_dropdown = gr.Dropdown(
                            choices=QUESTION_CHOICES,
                            value="associated_symptoms",
                            label="Question to ask",
                            allow_custom_value=True,
                            info="Pick a common question or type your own",
                        )

                    with gr.Group(
                        visible=False,
                        elem_classes="action-params",
                    ) as ehr_group:
                        ehr_type_dropdown = gr.Dropdown(
                            choices=EHR_CHOICES,
                            value="all",
                            label="Record type",
                        )

                    with gr.Group(
                        visible=False,
                        elem_classes="action-params",
                    ) as vitals_group:
                        gr.Markdown(
                            "*No parameters needed — click Execute below.*"
                        )

                    with gr.Group(
                        visible=False,
                        elem_classes="action-params",
                    ) as protocol_group:
                        condition_input = gr.Textbox(
                            label="Condition (optional)",
                            placeholder="e.g. chest_pain_elderly — leave blank for auto-match",
                        )

                    with gr.Group(
                        visible=False,
                        elem_classes="action-params",
                    ) as triage_group:
                        with gr.Row():
                            urgency_dropdown = gr.Dropdown(
                                choices=URGENCY_CHOICES,
                                value="medium",
                                label="Urgency",
                            )
                            department_dropdown = gr.Dropdown(
                                choices=DEPARTMENT_CHOICES,
                                value="general_practice",
                                label="Department",
                            )
                        reason_input = gr.Textbox(
                            label="Reason",
                            placeholder="Brief clinical rationale",
                        )

                    execute_btn = gr.Button(
                        "Execute Action",
                        variant="primary",
                        size="lg",
                    )

                # ── Investigation log ────────────────────────────
                gr.Markdown("INVESTIGATION LOG", elem_classes="card-title")
                log_display = gr.Markdown(
                    "*No actions taken yet.*",
                    elem_classes="log-box",
                )

                # ── Status bar ───────────────────────────────────
                status_display = gr.Markdown(
                    _fmt_status(0, "Waiting"),
                    elem_classes="status-bar",
                )

        # ══════════════════════════════════════════════════════════════
        #  Callbacks
        # ══════════════════════════════════════════════════════════════

        def toggle_params(action: str):
            return tuple(
                gr.update(visible=(action == key))
                for key in (
                    "ask_patient",
                    "query_ehr",
                    "query_vitals",
                    "consult_protocol",
                    "submit_triage",
                )
            )

        action_radio.change(
            toggle_params,
            inputs=[action_radio],
            outputs=[
                ask_group,
                ehr_group,
                vitals_group,
                protocol_group,
                triage_group,
            ],
        )

        # ── Reset ────────────────────────────────────────────────
        async def on_reset(task_id: str, seed: float):
            seed_int = int(seed) if seed else None
            reset_kwargs: Dict[str, Any] = {"task_id": task_id}
            if seed_int:
                reset_kwargs["seed"] = seed_int

            data = await web_manager.reset_environment(reset_kwargs)
            obs = data.get("observation", {})

            return (
                _fmt_patient_card(obs),
                "*Not yet queried*",
                "*Not yet queried*",
                "*Not yet consulted*",
                "*Episode started — choose an action above.*",
                [],
                True,
                0,
                _fmt_status(0, "Investigating"),
            )

        reset_btn.click(
            on_reset,
            inputs=[task_dropdown, seed_input],
            outputs=[
                patient_card,
                ehr_display,
                vitals_display,
                protocol_display,
                log_display,
                log_state,
                episode_active,
                step_counter,
                status_display,
            ],
        )

        # ── Step ─────────────────────────────────────────────────
        async def on_step(
            action: str,
            question: str,
            ehr_type: str,
            condition: str,
            urgency: str,
            department: str,
            reason: str,
            log_entries: List[str],
            is_active: bool,
            steps: int,
        ):
            no_change = gr.update()
            if not is_active:
                return (
                    no_change, no_change, no_change,
                    "*Click **Start Episode** first.*",
                    log_entries, is_active, steps, no_change,
                )

            # ── Build action dict ────────────────────────────────
            if action == "ask_patient":
                q = question or "associated_symptoms"
                action_data = {
                    "action_type": "ask_patient",
                    "parameters": {"question": q},
                }
                desc = f"Asked patient: **{q}**"
            elif action == "query_ehr":
                qt = ehr_type or "all"
                action_data = {
                    "action_type": "query_ehr",
                    "parameters": {"query_type": qt},
                }
                desc = f"Queried EHR: **{qt}**"
            elif action == "query_vitals":
                action_data = {
                    "action_type": "query_vitals",
                    "parameters": {},
                }
                desc = "Queried **vitals**"
            elif action == "consult_protocol":
                params: Dict[str, Any] = {}
                cond = (condition or "").strip()
                if cond:
                    params["condition"] = cond
                action_data = {
                    "action_type": "consult_protocol",
                    "parameters": params,
                }
                desc = "Consulted **protocol**" + (f" ({cond})" if cond else "")
            elif action == "submit_triage":
                action_data = {
                    "action_type": "submit_triage",
                    "parameters": {
                        "urgency": urgency,
                        "department": department,
                        "reason": reason or "clinical judgement",
                    },
                }
                desc = f"Submitted triage: **{department}** / **{urgency}**"
            else:
                return (
                    no_change, no_change, no_change,
                    "Unknown action type.",
                    log_entries, is_active, steps, no_change,
                )

            # ── Execute ──────────────────────────────────────────
            data = await web_manager.step_environment(action_data)
            obs = data.get("observation", {})
            reward = data.get("reward", 0.0) or 0.0
            done = data.get("done", False)

            step_num = steps + 1

            # ── Format log entry ─────────────────────────────────
            response = _fmt_step_response(action, obs, question)
            sign = "+" if reward >= 0 else ""
            entry = (
                f"**Step {step_num}** &mdash; {desc}"
                f" &nbsp; `{sign}{reward:.2f}`\n\n"
                f"{response}"
            )

            # Clamped score only computed on terminal step
            final_score = None
            if done:
                final_score = max(0.01, min(0.99, reward))
                entry += (
                    f"\n\n---\n"
                    f"**Episode complete.** &nbsp; Final score: **{final_score:.2f}**"
                )

            new_log = log_entries + [entry]
            log_md = "\n\n---\n\n".join(new_log)

            # ── Updated panels ───────────────────────────────────
            status_label = "**Done**" if done else "Investigating"

            return (
                _fmt_ehr(obs),
                _fmt_vitals(obs),
                _fmt_protocol(obs),
                log_md,
                new_log,
                not done,
                step_num,
                _fmt_status(step_num, status_label, score=final_score),
            )

        execute_btn.click(
            on_step,
            inputs=[
                action_radio,
                question_dropdown,
                ehr_type_dropdown,
                condition_input,
                urgency_dropdown,
                department_dropdown,
                reason_input,
                log_state,
                episode_active,
                step_counter,
            ],
            outputs=[
                ehr_display,
                vitals_display,
                protocol_display,
                log_display,
                log_state,
                episode_active,
                step_counter,
                status_display,
            ],
        )

    return demo
