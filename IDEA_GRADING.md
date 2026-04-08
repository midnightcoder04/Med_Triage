Key Requirements

Real-world task simulation
The environment must simulate a task humans actually do. Not games, not toys. Examples: email triage, code review, data cleaning, scheduling, customer support, content moderation.
OpenEnv spec compliance
Implement the full OpenEnv interface: typed Observation, Action, and Reward Pydantic models. step(action) → returns observation, reward, done, info. reset() → returns initial observation. state() → returns current state. openenv.yaml with metadata. Tested via openenv validate.
Minimum 3 tasks with agent graders
Each task defines a concrete objective an agent must accomplish, with a programmatic grader that scores performance (0.0–1.0). Tasks should range: easy → medium → hard. Graders must have clear, deterministic success/failure criteria.
Meaningful reward function
Provides signal over the full trajectory (not just binary end-of-episode). Rewards partial progress toward task completion. Penalizes clearly undesirable behavior (e.g. infinite loops, destructive actions).
Deploy to Hugging Face Spaces + working Dockerfile
README with environment description, action/observation spaces, setup instructions


Evaluation Criteria

Real-world utility
30%
Does the environment model a genuine task? Would someone actually use this to train or evaluate agents?
Task & grader quality
25%
Are tasks well-defined with clear objectives? Do graders accurately and fairly measure success? Meaningful difficulty progression?
Environment design
20%
Clean state management, sensible action/observation spaces, good reward shaping, proper episode boundaries.
Code quality & spec compliance
15%
Follows OpenEnv spec, clean project structure, typed models, documented, tested, Dockerfile works.
Creativity & novelty
10%
Novel problem domain, interesting mechanics, clever reward design, original approach.
SCORING BREAKDOWN
Real-world utility (30%)
•  0–5: Toy/artificial problem with no practical application
•  6–15: Valid domain but shallow modeling of the real task
•  16–25: Good domain modeling, would be useful for agent evaluation
•  26–30: Excellent — fills a real gap, immediate value for the RL/agent community
Task & grader quality (25%)
•  3+ tasks with difficulty range?
•  Graders produce scores between 0.0–1.0?
•  Graders deterministic and reproducible?
•  Hard task genuinely challenges frontier models?
Environment design (20%)
•  reset() produces clean state?
•  Action/observation types well-designed and documented?
•  Reward function provides useful varying signal (not just sparse)?
•  Episode boundaries sensible?
Code quality & spec compliance (15%)
•  openenv validate passes?
•  docker build && docker run works?
•  HF Space deploys and responds?
•  Baseline script runs and reproduces scores?
Creativity & novelty (10%)
•  Domain we haven’t seen in OpenEnv before?
•  Reward design has interesting properties?
•  Clever mechanics that make the environment engaging?


