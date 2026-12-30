# Skywarden

**A security analyst agent for a docked drone.** It watches the drone's video and telemetry, tracks people and vehicles, raises alerts, saves every frame in a searchable record, and answers questions with links to the exact moment.

**[Live demo](https://skywarden-drone-analyst.vercel.app)** · [Decisions](docs/DECISIONS.md) · [How AI was used, and where it was wrong](docs/AI_LOG.md) · [Footage and licences](docs/SOURCES.md)

![The Watch screen: a teal car tracked in the car park, with the analyst answering which cars came back today](docs/images/watch.jpg)

The footage is real. The property, patrol times and GPS positions are simulated.

## What it does

| The brief asks for | What you get |
|---|---|
| Process simulated telemetry and video frames | Six patrols, 2,108 frames, telemetry at 5 Hz on its own clock |
| Identify and log vehicles and people | Every sighting stored with time, place, colour and type. The same teal car is recognised at 09:14 and 14:37 |
| Raise alerts from rules you define | After hours, loitering, returning vehicle, vehicle close to a person, altitude, battery, lost telemetry |
| Index the video frame by frame | SQLite with full-text search, one row per frame, plus an agent that queries it |

![Night patrol over a sports field: people boxed in thermal video, with alerts listed](docs/images/night-alerts.jpg)

## Run it

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m skywarden run                                 # about 2 minutes on 2 CPU cores, no key needed
python -m skywarden ask "Which cars came back today?"
python -m skywarden serve                               # dashboard at http://localhost:8000
pytest                                                  # 35 tests (one needs Node)
python eval/eval_system.py
```

`run --realtime` plays the day at video speed, so alerts print when they fire.

### Use a live AI model

By default everything runs free from recorded AI replies. To use a real model through OpenRouter, copy `.env.example` to `.env` and put your key in it (git ignores that file). Then:

```bash
python -m skywarden run --vision openrouter      # the model describes the images (about 50 calls)
python -m skywarden ask "..." --llm              # the model chooses the lookups and writes the answer
python -m skywarden serve                        # the page's chat uses the model too
```

`claude-code` works in place of `openrouter` and uses a logged-in Claude Code plan. The default model is `anthropic/claude-sonnet-5.6`; set `OPENROUTER_MODEL` to change it. These paths are tested against a stand-in server, not yet against the real services.

## How it works

```mermaid
flowchart LR
  V[Video frames] --> D[Detect people and vehicles]
  T[Telemetry 5 Hz] --> D
  D --> K[Track on the ground in metres]
  K --> R[Alert rules in code] --> A((Alert))
  K --> P[Pick key images] --> C[Claude describes them]
  K --> I[(SQLite: every frame)]
  C --> I
  Q[Your question] --> G[Analyst agent] <--> I
  G --> S[Answer with links to the video]
```

Small local models look at every frame. A large model sees only about 50 chosen images. Rules raise alerts, so an alert never waits for an LLM.

| File | Job |
|---|---|
| `telemetry.py` | Simulated 5 Hz telemetry consistent with the video, and clock sync |
| `detect.py` | YOLOX by day, our ThermalNet by night, motion detection as backup |
| `geo.py`, `track.py` | Camera geometry, tracking in metres |
| `rules.py`, `data/rules.json` | Alert rules and thresholds |
| `vision.py` | Claude requests: recorded or live |
| `memory.py` | Is this the same car as this morning? |
| `store.py`, `agent.py` | Frame index, and the agent that queries it |
| `web/` | Demo page. `web/agent.js` mirrors `agent.py`; a test keeps their answers identical |
| `pipeline.py` | Joins it together |

## Results

Person detection at night, scored on human labels from flights the model never saw (238 images, 2,452 people):

| | Precision | Recall | F1 |
|---|---|---|---|
| ThermalNet | 0.84 | 0.76 | 0.80 |
| Bright-spot baseline | 0.10 | 0.79 | 0.18 |

End to end on the six flights:

- Daylight: all 6 car, 4 person and 2 bicycle appearances tracked once each.
- 9 loitering alerts: 7 on real people, 2 on objects.
- 8 "unmoving heat source, check" notices: 7 were objects, 1 was a person standing still.
- After-hours alerts fired 1.6 s after the first person was seen. The same night flights replayed at 19:00 and 20:00 raised nothing.
- People per frame on the sports field: off by 2.1 on average, against a true mean of 14.6.
- 20 of 20 test questions pass. They were written alongside the agent, so they guard against regressions; they do not measure how it handles new phrasing.

### The mistake that taught the most

![Four bright dots in a row beside the trees at night](docs/images/lamps.jpg)

The system reported people loitering here. Claude thought so too. The dataset's human annotators had not marked these four dots as people: they are probably lamps. Anything warm that never moves is now a low-priority "check this", not a person.

## Limits

- Rule thresholds were set while looking at these flights. See `docs/AI_LOG.md`.
- Daylight clips come from a high fixed camera, not a drone.
- Position error grows with distance: about 0.2 m over 3 s at 70 m looking straight down, about 5 m on the 120 m oblique flight.
- Busy scenes break tracks: 120 tracks on the sports field, far fewer people.
- Claude's image replies were recorded in the build session. Its alert verdicts were written after seeing the human labels, so they are not evidence of accuracy.

## Retrain and deploy

To retrain: `pip install torch onnx`, clone HIT-UAV, then `python training/train_thermal.py --hit <path> --iters 4400` (27 minutes on 2 cores).

To deploy: run `python scripts/export_web.py`, then `npx vercel deploy --prod` inside `web/`. For AI answers, add `OPENROUTER_API_KEY` in the Vercel project's environment variables and redeploy. The key stays in the server function `web/api/ask.js` and never reaches the page. Set a spending limit on it, because the page is public.
