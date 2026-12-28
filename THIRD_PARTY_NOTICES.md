# Data attribution and licenses

## OpenStreetMap data

The bundled road maps and Rio de Janeiro graph contain and/or are derived from
data made available by OpenStreetMap contributors.

- Attribution: **© OpenStreetMap contributors**
- Data license: **Open Database License (ODbL) 1.0**
- Copyright and license information: https://www.openstreetmap.org/copyright
- ODbL information: https://opendatacommons.org/licenses/odbl/1-0/
- OpenStreetMap Foundation attribution guidelines:
  https://osmfoundation.org/wiki/Licence/Attribution_Guidelines

This notice applies to the geodata under `maps/` and to
`rio_drive_graph.graphml`. The MIT license in `LICENSE` applies to the original
software code and does not replace the data license.

The bundled maps were cropped, projected and converted for offline
demonstration. `tools/build_maps.py` documents the processing performed for
the Harbin, Shanghai and Paris maps. The original Rio de Janeiro graph was
retained as the fourth demonstration map.

## Python dependencies

Dependencies are not vendored in this repository. Their respective licenses
apply when installed from their official package distributions. See
`requirements.txt` and `tools/requirements-build.txt`.
