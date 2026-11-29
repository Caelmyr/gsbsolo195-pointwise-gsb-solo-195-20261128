# WeaveFolio

WeaveFolio measures registered fabric frames and the native displacement scales on independent bridge cards. It retains the detector image, acquisition support and saved findings.

Run `docker compose up -d --build` and open <http://127.0.0.1:8381/>. Open the procedural F-17 sample or import a PNG with a separately captured support mask. **Warp mount ledger** records the lower and upper marks on each corner stop. **Bridge scale receipt** reopens a saved warp register and reads AB, BC, CD and DA on a separate registered capture. This report keeps the independent unsigned magnitudes and their actual original detector locations. **Native woven scale row** reads the detector samples along a selected original row.

Fabric stock analysis measures detached fabric regions, optical variation, local color and native marks. Saved findings can be reproduced from registered captures and exported with their original masks. Measurements on example F-17 are from generated calibration cards.

## Flat-bed transfer proofing bench

Open <http://127.0.0.1:8381/transfer-bench> for the racked xfer proofing page. It reads a fixed-geometry cuff card: seven distinct coloured live loops on the front bed at `(10,10)` spaced 10 px, six old-yarn gauge windows from `(10,25)` with a solid black dot every 3 px (the dot count minus one is the allowed horizontal span of each adjacent segment), and two colour chips per front needle from `(10,38)` naming the original-colour loops wanted there.

The planner exhaustively scores the bounded-displacement permutations reachable at rack stops `0,+2,-1,0`. A transfer only happens while parked, onto the directly facing empty needle, with no stacking, yarn breaking or loop substitution. It first maximises the number of colour chips honoured (when both chips cannot be met it keeps one and records which), then minimises the number of transfers, and emits a `;!knitout-2` file containing only `rack` and `xfer` lines, ending with all seven loops back on `f0..f6`, one per needle.

The verifier replays a received knitout file instruction by instruction against the measured segment spans and the colour chips. A file whose final needle picture matches is still rejected if an intermediate rack move or transfer over-stretches an old yarn segment; the report names the failing step and the yarn segment between the two affected loops.
