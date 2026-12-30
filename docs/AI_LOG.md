# How AI was used

Built with Claude (Opus 5.6) in one working session, which also acted as the vision model.

## Direction given
1. Shared the brief. Claude proposed the architecture and three choices: stack, vision model, footage.
2. Chose Python, real footage, and Claude Code usage instead of an API key.
3. Asked for a deployed link, a report link and a walkthrough.

Claude did the rest: footage search, code, training, evaluation, dashboard and first draft of the report.

## Where the AI's work was wrong, and what caught it
| What went wrong | How it showed | Fix |
|---|---|---|
| Four people "loitering at midnight" were probably lamps. Claude also read them as people by eye. | Human annotators had labelled the ball players in the same frame and left these four spots unlabelled | A thing never seen moving gets a low "check this" notice, not a loitering alert |
| The teal car's track was taken over by the red car | Track start time did not match the red car's arrival | Colour check in the tracker |
| Cars seen from directly above vanished for seconds | One car became two tracks | Motion detection while the drone hovers |
| The first colour check split single cars in two | White bonnet, then dark windscreen, at the box centre | Compare hue only, not brightness |
| First thermal model fired on lamps and foliage | Precision 0.55 on held-out flights, while the pictures looked fine | Half the training crops are now random background; precision 0.84 |

| Lamps drifted into "loitering" late in a long flight | Every loitering alert was checked against human labels; 5 were on objects that are not people | Movement is measured over a recent window, with an allowance for position drift |

## Thresholds and the demo data
The loitering radius and the "never moved" allowance were set after looking at these flights, so the alert results show the rules can work, not that these numbers suit another site. The 7 m vehicle-to-pedestrian limit was raised to 8 m to make an alert fire on the demo clip, then put back: that was tuning to the demo. The rule is covered by unit tests and does not fire on this footage.

## Other corrections worth knowing
- The agent first answered "at least 31 people". Lamps were in the count, so "at least" was false. Fixed objects are now left out and the answer says "about 26".
- All 20 agent questions passed only after fixes to time and place parsing ("car park" was read as a question about cars).
- The Ask button on the demo looked broken: with an empty box it did nothing, and only the example buttons had been tested. The user found it. Every control now has an automated browser check.
