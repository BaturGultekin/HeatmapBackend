# Third-Party Notices

ClusterChirp incorporates and uses third-party software,
dependencies, datasets, and biological reference resources.

The AGPL-3.0 license governing original ClusterChirp software
does not replace the applicable licenses and terms of these
third-party materials.

## Clustergrammer2

- Upstream project: Clustergrammer2
- Reference version: 0.17.3
- Copyright: Copyright (c) 2021 Nicolas Fernandez
- License: MIT
- Source: https://github.com/ismms-himc/clustergrammer2
- Python package: https://pypi.org/project/clustergrammer2/0.17.3/

ClusterChirp incorporates an adapted implementation of
Clustergrammer2 within `heatviz/clustergrammer2/`.

The original copyright and license notice is preserved in
[heatviz/clustergrammer2/LICENSE.txt](heatviz/clustergrammer2/LICENSE.txt).

## Biological Pathway Resources

ClusterChirp includes pathway gene-set libraries corresponding
to the following Enrichr collections:

| Library | Bundled pathways |
|---|---:|
| BioCarta_2016 | 237 |
| KEGG_2021_Human | 320 |
| MSigDB_Hallmark_2020 | 50 |
| Reactome_2022 | 1818 |
| WikiPathway_2023_Human | 801 |
| Total | 3226 |

Enrichr: https://maayanlab.cloud/Enrichr/

Comparison against the corresponding Enrichr libraries in
December 2026 identified matching pathway names for all 3226
pathways and identical gene memberships for 3219 pathways.
Seven KEGG pathways differed in gene membership.

These biological reference resources remain subject to their
respective attribution, licensing, and redistribution terms.
They are not relicensed under the ClusterChirp AGPL-3.0 license.

## Other Dependencies and Assets

Python dependencies are documented in `requirements.txt`.

Each dependency and third-party asset remains subject to its
respective licensing terms.

This notice is not an exhaustive dependency license inventory
or a declaration of redistribution clearance.
