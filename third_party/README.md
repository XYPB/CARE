# Vendored components

This directory contains only the training/model sources required by CARE. Project-specific behavior includes the InternVL DAPO reward dispatch, paper-aligned optimal entity-name matching, and language-conditioned SA-Med2D architecture.

Release changes make imports and paths portable, remove credentials/internal
defaults, make W&B optional, restrict checkpoint loading to weights-only state,
use the paper's entity-matching denominator, and register a clearly named
`sentence_similarity_entity` reward alias. The vendored SA-Med2D tree derives
from Meta's `segment-anything`; its Apache-2.0 license and notices are in
`licenses/Segment-Anything-Apache-2.0.txt`. The Open-R1 reward code also contains
COCO API evaluation helpers under BSD-2-Clause. See `../PROVENANCE.md`,
`../THIRD_PARTY_NOTICES.md`, and `licenses/` for the component inventory and
license texts.
