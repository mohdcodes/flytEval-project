# Decisions

| Decision | Why | Rejected, and why |
|---|---|---|
| Alerts are raised by plain code | Must be instant, repeatable and explainable. A rule can be unit-tested. | LLM decides alerts: slow, can change its mind between runs |
| Two tiers: local detectors on every frame, Claude on selected images | Cost and latency. Claude is asked about dozens of images, not 2,108. | A vision model on every frame |
| Track in ground metres, not pixels | The drone moves. In pixels a parked car "drives" when the camera pans, and loitering cannot be measured. | Pixel-space tracking |
| Train a small thermal detector | COCO models have not seen people as 8-pixel warm dots. HIT-UAV has human labels to train and score on. | Bright-spot thresholding: kept as a baseline to compare against |
| Did not use a ready-made thermal checkpoint found on GitHub | A `.pt` file is a pickle and can run code when loaded, and its training set includes the demo flights, which would make our scores meaningless | |
| Hold out every image at the altitude and angle of a demo flight | Neighbouring video frames are near-copies. A random split would leak. | The dataset's own random split |
| SQLite with FTS5 | One file, no server. Questions here are about time, place, colour and type, which SQL answers exactly. | Vector database: worth adding once people ask in ways the captions do not cover |
| Vehicle memory needs colour + type + model to agree | "White SUV" alone would merge different cars. A colour clash is a veto. | Matching on an image embedding: hard to explain to a guard |
| People are never matched between flights | The footage cannot support it, and quietly re-identifying people is not something to build by default | |
| Answers state coverage | The drone flew for a few minutes in the day. "No red car" must not sound like "no red car came". | |
| "Seen twice", not "entered twice" | The drone sees moments. It did not watch the gate between flights. | |
| VIRAT parking-lot footage not used | Its licence forbids redistribution and this demo is public | |
| The demo page has a small JavaScript copy of the analyst | Answers at once on any host. A test asks both versions 29 questions and fails if they differ. | Running Python in the browser: a 10 MB download that some hosts block |
