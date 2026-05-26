# Anonymous Code Release

This folder contains a cleaned implementation of the feedback-guided policy search algorithm used for literature relationship scoring.

Included:
- `src/PolicySearch/`: core search algorithm, bounded edit actions, feedback construction, policy rendering, and evaluation loop.
- `src/data_loader.py`, `src/evaluator.py`, `src/llm_client.py`: minimal shared utilities required by the algorithm.
- `data/literature_trace_dataset.json`: dataset file.
- `configs/policy_search_template.yaml`: runnable configuration template.
- `configs/seeds/seed_policy_template.yaml`: schema-only seed policy template.

Not included:
- Paper sources, figures, plotting scripts, analysis notebooks/scripts, logs, experiment outputs, patent/dev notes, and baseline-specific code.
- Initial rubrics / seed policies and task-specific initial settings. Supply these locally through `policy.seed_policy`.
- API keys or `.env` files.

## Setup

```bash
pip install -r requirements.txt
export API_BASE="https://your-api-endpoint/v1"
export API_KEY="your-api-key"
```

Edit `configs/policy_search_template.yaml` and replace `model.name` plus `policy.seed_policy` as needed.

## Run

```bash
PYTHONPATH=. python -m src.PolicySearch.run_policy_search \
  --config configs/policy_search_template.yaml \
  --output-dir outputs/example_run
```

The seed policy file should follow `configs/seeds/seed_policy_template.yaml` and should contain your own initial rubric.
