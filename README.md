# WeaveFolio

WeaveFolio measures registered fabric frames and the native displacement scales on independent bridge cards. It retains the detector image, acquisition support and saved findings.

Run `docker compose up -d --build` and open <http://127.0.0.1:8381/>. Open the procedural F-17 sample or import a PNG with a separately captured support mask. **Warp mount ledger** records the lower and upper marks on each corner stop. **Bridge scale receipt** reopens a saved warp register and reads AB, BC, CD and DA on a separate registered capture. This report keeps the independent unsigned magnitudes and their actual original detector locations. **Native woven scale row** reads the detector samples along a selected original row.

Fabric stock analysis measures detached fabric regions, optical variation, local color and native marks. Saved findings can be reproduced from registered captures and exported with their original masks. Measurements on example F-17 are from generated calibration cards.

## Three-strand braid sample-copy workbench

The **Fabric stock** group also contains the B3 three-strand braid (三股编绦) sample-copy station. The procedural demo adds a braid order card: rows begin at y = 14 and step 20 px, the old braid is read on left lines x = 18/38/58 and the eye buckle board on right lines x = 92/112/132 with a green pin beside each pinned row.

- **Three-strand braid copy order** reads the old braid word from the fully visible over-strand at each crossing, records the green pins and red/blue eyes, and chooses an equivalent fixed-end braid (one adjacent crossing per pin) that keeps as many flowers as possible. Braid equivalence uses the faithful integer SL(2,Z) representation of B3, so only the braid element and the clamped end permutation are fixed — the braid relations (`s1 s2 s1 = s2 s1 s2`, inverse cancellation) allow different steps. Clamp-hidden rows stay explicitly unknown and ambiguous originals are refused until another view is supplied.
- **Three-strand braid copy receipt** checks a separately photographed returned braid against the saved order's original pins and eyes. Different braid steps that still reproduce the same element and flowers are accepted. The decision is **accept** when every completion consistent with the evidence keeps the order, **reject** when none does, and **need-more-evidence** when clamp-hidden rows leave a possible completion that cannot yet be confirmed.

Run the unit tests with `python3 -m unittest discover -s tests`.
