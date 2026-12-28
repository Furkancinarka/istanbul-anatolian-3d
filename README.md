# Istanbul, Anatolian side, in 3D (1:1)

Double-click **Start Istanbul 3D.bat**. It needs Python 3 and works offline. One unit is one real metre, with no height exaggeration.

**Look / Drive / Fly** (keys 1, 2, 3). Driving: W S A D, Space handbrake, C camera, V change car (saloon, taxi, minibus), R back to the road. Flying: S W nose up and down, A D bank, Q E rudder, Shift and Space for power; you can land. Buildings, bridges, ramps, other cars and the sea are solid. Trees, lamps, people and the hand-built landmarks are not.

## What is measured and what is estimated

| Part | Source | Accuracy |
|---|---|---|
| Building outlines | OpenStreetMap, Microsoft footprints (Overture, 16 Dec 2026) | Real position and shape |
| Building heights | Tagged height or floor count where mapped; otherwise TUM satellite height, corrected with the tagged buildings | See the numbers below |
| Ground height | GEDTM30 bare-earth model, 30 m source, resampled to 10 m | Summits come out 2 to 20 m low |
| Ground colour | Sentinel-2, 27 July 2026, 10 m | Real, but soft at street level |
| Roads, bridges | OpenStreetMap centrelines | Real routes; widths are typical for the road class |
| Bosphorus bridges, Camlica Tower and Mosque, Maiden's Tower | Modelled by hand from published dimensions | Real size, simplified detail |
| Facades, photographed buildings | Panoramax 360 degree street photos, 2025-2026, projected onto the wall | **The real facade** of 12,379 walls on 9,713 buildings, mostly Kartal, Pendik and Kadikoy. Parked cars and trees in front of a wall are in the picture too |
| Facades, all other apartment blocks | Library of 145 of those real facades, chosen by building height, area and district | Real local architecture, but **not that building's own facade** |
| Shop signs | Overture Maps places | Real names, 99,333 of them, on the nearest street wall; sign design is generated |
| Building shapes above the ground plan: rounded or cut corners, stepped-back top floors, bays, recessed and hanging balconies, eaves, dormers, roof terraces | Generated for buildings within about 800 m. They stay on the real outline and never exceed the building's height; bays and balconies reach up to about 1.8 m past the wall | **Invented**, typical of the city. Not that building's real shape |
| Awnings, cafe tables, plants, air conditioners, solar heaters, kerbs, pavements, lamps, street trees, parked cars, traffic, people | Generated from the road and wall data | **Invented** |
| Glass towers, factories, ground floors without photos, roof shapes, tree positions within green areas | Generated | Plausible, not a copy |
| Corner towers of Haydarpasa, Selimiye, Kuleli, Hidiv Kasri and the Saracoglu stadium | Placed on the real outline | Approximate heights and shapes |
| Overpass heights | Not in any source; decks are lifted to clear the road below, with ramps aimed at 7.5% (half are under 7%, one in ten is steeper than 13%) | Drivable, not surveyed |

Height check, on 1.5 km blocks the correction never saw (mean absolute error / bias):

| True height | Buildings | Raw satellite | Corrected |
|---|---|---|---|
| All | 31,321 | 7.5 m / -5.8 m | 5.3 m / -1.2 m |
| Under 11 m | 11,574 | 3.2 / +0.6 | 4.0 / +3.3 |
| 11 to 20 m | 13,072 | 6.4 / -6.1 | 3.4 / -1.0 |
| 20 to 32 m | 4,575 | 13.2 / -12.6 | 7.5 / -5.8 |
| 32 to 50 m | 1,644 | 19.9 / -19.1 | 14.1 / -12.3 |
| Over 50 m | 456 | 44.3 / -43.5 | 41.1 / -35.6 |

So a low building nobody has tagged tends to come out about one floor too tall, and an untagged tower comes out too short. Buildings with a recorded height or floor count use that value directly. Adding `building:levels` in OpenStreetMap and rebuilding corrects any building.

## How it runs

Only what is near the camera is loaded. The far city comes in 8 km squares, full tiles within a few kilometres, reshaped buildings within about 800 m, and balconies, cars, people and grass within a few hundred metres. All of it is dropped again behind you. Quality adjusts itself to keep the picture smooth; add `#fix=1` to the address to stop that.

| File in `app/` | Job |
|---|---|
| `main.js` | Streaming, materials, sun and sky, traffic, people, controls |
| `worker.js` | Unpacks tiles, reshapes buildings, places balconies, street furniture and roads |
| `fx.js` | Light shafts, haze, ambient shadow, glow, colour grading, edge smoothing |
| `models.js`, `parts.js`, `people.js` | Cars and plane; building parts and street furniture; pedestrians |
| `drive.js` | Car and plane physics |

## Data for further work

`app/data/t/<ix>_<iy>_r.json.gz` holds each tile's roads: `[class, width m, g|b|r (ground, bridge, ramp), one-way, name, [x,y,z in decimetres from the tile centre...]]`.
`groundAt(x,z)` in `app/main.js` returns ground height in metres; `surf(x,z,y)` in `app/drive.js` also knows bridges and ramps. World axes: x east, y up, z south, origin 41.0 N 29.4 E.

## Rebuild

`build/` has every step: `fetch_*`, `prep_raster`, `prep_vector`, `calibrate_heights`, `prep_tiles`, `prep_places`, `facade_plan`, `fetch_px`, then `build_all.sh` (facades, tiles, landmarks, index). `fetch_px.py` resumes where it stopped, so more real facades can be added later. Set `IST_WORK` to a folder for the raw data (about 1.5 GB, plus about 5 GB if you download all 20,000 street photos).

## Licences

Buildings and roads: (c) OpenStreetMap contributors, Microsoft, Overture Maps, ODbL. Facade images (`app/data/f`): cut from street photos by Panoramax contributors **burakonder** and **p20r4h08zu8**, CC BY-SA 4.0; these derived images are shared under the same licence. Heights: GlobalBuildingAtlas (Zhu et al. 2025, TUM), **CC BY-NC 4.0, so non-commercial use only**. Terrain: GEDTM30, OpenGeoHub, CC BY 4.0. Imagery: contains modified Copernicus Sentinel data 2026. three.js: MIT.
