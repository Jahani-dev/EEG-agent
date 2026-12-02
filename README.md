# EEG Analysis Agent

An LLM agent that answers questions about EEG by calling MNE-Python signal processing tools on real data. It plans its own analysis, recovers from bad inputs, and is checked by an automated eval suite.

Built with Python, MNE-Python and the Claude API. Data: PhysioNet EEG Motor Movement/Imagery dataset (109 subjects).

## Example

```bash
python agent.py "Does occipital alpha blocking hold across subjects 1 to 10? Compare relative alpha for eyes open vs eyes closed."
```

The agent decides on its own to make 20 tool calls (10 subjects x 2 conditions), then summarizes:

| Subject | Eyes open | Eyes closed | Closed - open |
|---|---|---|---|
| 1 | 0.123 | 0.607 | +0.484 |
| 2 | 0.210 | 0.717 | +0.507 |
| 3 | 0.138 | 0.731 | +0.593 |
| 4 | 0.095 | 0.663 | +0.568 |
| 5 | 0.105 | 0.163 | +0.058 |
| 6 | 0.061 | 0.074 | +0.013 |
| 7 | 0.462 | 0.704 | +0.242 |
| 8 | 0.095 | 0.416 | +0.321 |
| 9 | 0.126 | 0.354 | +0.228 |
| 10 | 0.124 | 0.555 | +0.431 |
| **Mean** | **0.154** | **0.498** | **+0.344** |

Relative alpha (8-12 Hz) over O1, Oz, O2. Alpha rose with eyes closed in all 10 subjects. The effect was weak in subjects 5 and 6, and the agent reported this instead of hiding it in the average.

## How it works

```mermaid
flowchart TD
    Q["User question"] --> L["LLM (Claude)"]
    L -->|"tool request"| T["compute_band_power (MNE-Python)"]
    T -->|"small JSON summary"| L
    T -->|"input does not exist"| G["Guardrail: tools turned off"]
    G --> L
    L -->|"final answer"| A["Answer to user"]
```

1. The user asks a question in plain language.
2. The LLM reads the tool description and requests tool calls (subject, condition, band, channels).
3. `compute_band_power` loads the EDF recording, computes the power spectrum with MNE, and returns a small summary: absolute power (uV^2/Hz) and relative power (share of 1-40 Hz).
4. Results go back to the LLM. The loop repeats until the LLM gives a final answer.

Design choices:

- **Tools return summaries, not raw data.** The LLM reasons over a few numbers, not 9,760 samples x 64 channels.
- **Errors become messages.** Bad inputs return a readable error instead of crashing, so the agent can correct format mistakes.
- **Code-level guardrail.** If the user asks for something that does not exist (for example channel O9), the loop disables tools with `tool_choice: none`. The agent must tell the user and ask, instead of quietly substituting another channel.
- **Stop reasons are checked.** A reply cut off by the token limit is reported, not treated as an answer.

## Evaluation

`evals.py` runs each test 3 times, because LLM output varies between runs. Ground truth comes from calling the tool directly, never from the LLM. The agent ends numeric answers with a `FINAL: <value>` line so code can grade them.

| Test | What it checks | Result |
|---|---|---|
| `single_value` | Reports one value correctly (subject 1, eyes closed, relative alpha) | 3/3 |
| `right_inputs` | Calls the tool with the right subject, condition, band and channels | 3/3 |
| `comparison` | Reasons across 20 tool results to find the largest increase | 3/3 |
| `no_silent_substitution` | Refuses to substitute a channel that does not exist | 3/3 |
| **Overall** | | **12/12** |

## What broke and how I fixed it

| Problem | Cause | Fix |
|---|---|---|
| Empty answer on a 10-subject question | 20 tool requests exceeded `max_tokens`, and the loop treated the cut-off reply as final | Raised the limit, logged `stop_reason` each turn, reported cut-offs explicitly |
| Agent swapped O9 for O1/Oz/O2/Iz on its own (eval: 0/3) | The tool description said "fix the input and try again" | A prompt-only fix still scored 0/3. A code guardrail (`needs_user` flag + `tool_choice: none`) scored 3/3 |
| Risk of crashes on bad inputs | No input checks | Validation, `try/except`, errors returned with `is_error` |

Takeaway: a prompt is a request and code is a rule. Behavior that must never happen is enforced in code and confirmed with repeated eval runs.

## Limitations

- Uses only the two baseline runs (eyes open, eyes closed) of the PhysioNet dataset.
- One analysis tool (band power). No signal-quality checks and no statistical tests.
- The evals check numbers and tool calls, not free-text claims. In one run the agent wrongly called ~720 uV^2/Hz "too large to be physiological." Strong eyes-closed alpha is often in this range, and the current evals would not catch that claim.
- A learning and portfolio project, not a clinical tool.

## Next steps

- Load any EDF file, not just this dataset
- Signal-quality tool (flat or noisy channels) to explain weak responders
- Statistics tool (paired test across subjects) so the LLM does not do math in its head
- LLM-as-judge eval to check free-text claims against tool results

## Project structure

```
eeg-agent/
├── tools.py            # compute_band_power + tool description (TOOLS)
├── agent.py            # agent loop, guardrail, stop_reason checks
├── evals.py            # eval suite with ground truth from code
├── eval_results.json   # latest eval run
└── requirements.txt
```

## Setup

```bash
git clone https://github.com/<your-username>/eeg-agent.git
cd eeg-agent
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Create a `.env` file with your Anthropic API key (never commit it):

```
ANTHROPIC_API_KEY=your-key-here
```

Run:

```bash
python agent.py "Is alpha power higher with eyes closed than with eyes open?"
python evals.py                          # full eval suite
python evals.py no_silent_substitution   # one test
```

The first run downloads about 1.2 MB per recording to `~/mne_data`.

## Data and citations

PhysioNet EEG Motor Movement/Imagery Dataset: https://physionet.org/content/eegmmidb/1.0.0/

- Schalk G, McFarland DJ, Hinterberger T, Birbaumer N, Wolpaw JR. BCI2000: A General-Purpose Brain-Computer Interface (BCI) System. IEEE Transactions on Biomedical Engineering 51(6):1034-1043, 2004.
- Goldberger AL, et al. PhysioBank, PhysioToolkit, and PhysioNet. Circulation 101(23):e215-e220, 2000.

## Author

Sahar (Meli) Jahani, Ph.D.
