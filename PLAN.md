# PLAN.md — Clinical Triage Investigation Environment (CTIE)

## 1. Executive Summary

**CTIE** is an OpenEnv-compliant agentic benchmark where an AI agent must safely route incoming patient complaints by investigating Electronic Health Records (EHRs) and clinical protocols before submitting a triage decision.

Medical triage is one of the highest-stakes real-world tasks humans perform: an error can mean a silent MI goes home untreated or a CHF patient waits for hours in the wrong ward. CTIE is the **first OpenEnv environment for clinical decision-support evaluation**, filling a real gap for the RL/agent community benchmarking safety-critical reasoning.

This plan specifies exactly how to implement CTIE to maximize scores across all grading dimensions.