# SAR training data: what exists, what labels users want, what our world can give (FRK-182)

Written 2026-12-07. Scope source: [ADR-0015](../adr/0015-sar-is-a-physics-product-on-the-dsm.md). Real SAR chips are
**looking only** (ADR-0006): never in a world, a synthetic dataset or a public artefact.

**Licence status is unverified for every row.** A web search on 2026-12-07 confirmed the dataset
descriptions but not a single licence text. Before anyone downloads one to look at it, read the
licence on the official page and record it here. The "leads" column is what the search or memory
suggested, nothing more.

## Public SAR datasets

| Dataset | What it is | Labels | Licence lead (unverified) |
|---|---|---|---|
| SpaceNet 6 (Capella X-band quad-pol, Rotterdam, with optical) | 0.5 m SAR beside optical, aerial test collection | Building footprints (from 3DBAG) | Described as openly or permissively licensed; exact licence not seen; footprints come from 3DBAG with its own terms |
| Sen1Floods11 | 4,831 chips of 512 px, Sentinel-1 and -2, 11 flood events | Flood water; 446 hand-labelled, the rest weak (NDVI and MNDWI thresholds) | Not seen. Check the repository |
| SEN12MS | Sentinel-1 and -2 pairs, global | Land cover (MODIS) | Not seen |
| xView3-SAR | Sentinel-1 scenes for dark-vessel detection | Ships, fishing flag | Not seen; a CC BY 4.0 Zenodo hit is a different (Umbra) dataset |
| OpenSARShip | Sentinel-1 ship chips | Ship class | Free download from SJTU, no licence text seen |
| SARDet-100K | Multi-source object detection collection | Ships, aircraft, vehicles, bridges, tanks | Leads say CC BY-NC 4.0 (non-commercial) and one mirror mislabels it |
| ICEYE, Umbra, Capella open data | Sample scenes | None or few | Open-data programmes; terms differ per programme, read each |
| Kuro Siwo | Multi-temporal Sentinel-1 flood mapping | Flood extent | Not seen |

Note for ADR-0007: a non-commercial lead (SARDet-100K) means that set must not be used even to
tune something we sell. Looking at a licensed-for-research set to check realism is a separate,
weaker question; ask Jian before relying on it.

## What users ask for

1. **Ship detection** (xView3, OpenSARShip, SARDet): at sea. We have no sea or ships; a world with
   a coast could add water and boats later, but ship signatures (ringing, wakes, ambiguities)
   are far from our first physics. Out of scope.
2. **Flood extent** (Sen1Floods11, Kuro Siwo): open water is dark in SAR, flooded vegetation and
   urban areas change brightness. The easiest first use, and it pairs with the disaster
   before/after card (world-state diff, render twice).
3. **Building footprints** (SpaceNet 6): the hardest in real data (layover, shadow) and the one
   our world labels exactly, because every pixel's building id is known.
4. **Land cover** (SEN12MS): our land-cover raster is exact, but our backscatter is a class lookup,
   so a model would learn the lookup, not real texture.

## What our world can label exactly, today

| Label | Source in our world | Honest caveat |
|---|---|---|
| Building footprints in SAR geometry | Footprint raster, projected with the same range shift as the image (not done yet: `sar_labels.tif` has layover and shadow only) | Projecting the footprint mask is a small follow-up |
| Layover and shadow | `sar_labels.tif` (FRK-180) | Ground range only, nearest-pixel DSM |
| Water and flood extent | Land cover 80 and the paddy and canal classes; a flood is a class change | No wind roughening, no flooded-vegetation double bounce yet |
| Land cover | `landcover.tif` | See above |
| Ships | none | No sea, no vessels |

## Risks to say out loud

- Backscatter levels are textbook values, not fitted. A model trained on our SAR learns our model.
  Judge by looking at real chips next to ours (evaluation only) before any claim, as with optical.
- No speckle statistics beyond gamma, no texture inside a class, no soil moisture, no look-angle
  dependence of vegetation. Real urban scenes also have strong multi-bounce off cars, fences and
  balconies that a DSM cannot give.
- ADR-0009 applies: build coverage, measure to steer. The benchmark is deferred (Jian, 2026-12-07).

## Suggested next steps

1. Verify the licence of one or two sets (start with SpaceNet 6 and Sen1Floods11) and note it here.
2. Project the footprint mask into SAR geometry so building labels match the image.
3. A flood before/after pair on one world (shares the disaster card), as the first demonstrable SAR use.
