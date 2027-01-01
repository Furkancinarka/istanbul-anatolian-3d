# Istanbul in 3D (1:1)

The whole Anatolian side, plus Fatih (the old city), Beyoğlu and Beşiktaş on the European side: 17 districts.

Double-click **Start Istanbul 3D.bat**. It needs Python 3 and works offline. One unit is one real metre, with no height exaggeration.

**Look / Drive / Fly** (keys 1, 2, 3). Driving: W S A D, Space handbrake, C camera, V change car (saloon, taxi, minibus), R back to the road. Flying: S W nose up and down, A D bank, Q E rudder, Shift and Space for power; you can land. Buildings, bridges, ramps, other cars and the sea are solid. Trees, lamps, people and the hand-built landmarks are not.

## What is measured and what is estimated

| Part | Source | Accuracy |
|---|---|---|
| Building outlines | OpenStreetMap, Microsoft footprints (Overture, 16 Dec 2026) | Real position and shape |
| Building heights | Tagged height or floor count where mapped; otherwise TUM satellite height, corrected with the tagged buildings | See the numbers below |
| Ground height | GEDTM30 bare-earth model, 30 m source, resampled to 10 m | Summits come out 2 to 20 m low |
| Ground colour | Sentinel-2, 27 July 2026, 10 m | Real, but soft at street level |
| Roads, bridges | OpenStreetMap centrelines | Real routes, mapped crossings and names; widths are typical for the road class, and narrowed where real buildings leave less room |
| Junction corners, kerbs, pavements, lane markings, traffic islands | Generated from the centrelines as one joined surface | **Invented** in detail |
| Tunnels | 338 short or flat underpasses are drawn as ordinary streets at ground level, so what should pass below crosses on the level. The other 122 (Avrasya, Dolmabahçe-Levazım and so on) have a portal at each mapped end; driving in takes you out at the real other end | Real places and lengths; the portal shape and the dark ride are **invented** |
| Ground across a street | Levelled so that streets do not lean sideways on hills; raised where a mapped street would lie under water | Adjusted |
| Bosphorus bridges, Camlica Tower and Mosque, Maiden's Tower | Modelled by hand from published dimensions | Real size, simplified detail |
| Great mosques (20) | Modelled one by one from published dimensions on their real position and axis: window rows, drums, half domes, courtyards, galleries, minarets | Real overall size; window counts and ornament follow the usual layout of the type, **not a survey** |
| Dolmabahçe Palace (Ceremonial Hall, Selamlık, Harem, both great gates, sea fence, clock tower, gardens) | Real outline, lawns, ponds, walls and fence line from the map; heights and bays read off photographs by eye | Plan real; heights within about a metre or two; carving **in the style of** the original, not a copy |
| Ground of the palace park | The height data had taken the palace for a 10 m hill; laid flat by hand at 2.3 m | Adjusted |
| Galata and Beyazıt towers, obelisks | Modelled from published dimensions on their real position | Real overall size, simplified detail |
| Palaces, Grand Bazaar, land and sea walls, Aqueduct of Valens | Real mapped outline or line; heights from published figures for the palaces and estimated for the rest; roofs, domes, arches and towers generated | Recognisable, **not a survey**. The walls are drawn whole where the real ones are partly in ruins |
| Timber houses, carved stone fronts, Ottoman stone and brick | Named historic buildings by their name; ordinary houses in the old quarters at random, as often as is typical there | Which ordinary house gets one is **invented** |
| Shopping malls | Real outline and name; glass and cladding bands, entrance and sign generated | **Not the real front** |
| Villas, their gardens, hedges and garden walls | Detached small low buildings in loose or green surroundings, judged from satellite height, greenery and spacing; round Çamlıca Tower from local knowledge. Checked on buildings with recorded floors: about 8 in 10 have 1 to 3 | Plausible; the garden layout is **invented** |
| Quay walls | Real shoreline; drawn wherever streets or houses are close by | Plausible |
| Facades, photographed buildings | Panoramax 360 degree street photos, 2025-2026, projected onto the wall | **The real facade** of 12,379 walls on 9,713 buildings, mostly Kartal, Pendik and Kadikoy. Parked cars and trees in front of a wall are in the picture too |
| Facades, all other apartment blocks | Library of 111 of those real facades, chosen by building height, area and district | Real local architecture, but **not that building's own facade** |
| Shop signs | Overture Maps places | Real names, 99,333 of them, on the nearest street wall; sign design is generated |
| Building shapes above the ground plan: rounded or cut corners, stepped-back top floors, bays, recessed and hanging balconies, eaves, dormers, roof terraces | Generated for buildings within about 800 m. They stay on the real outline and never exceed the building's height; bays and balconies reach up to about 1.8 m past the wall | **Invented**, typical of the city. Not that building's real shape |
| Awnings, cafe tables, plants, air conditioners, solar heaters, kerbs, pavements, lamps, street trees, parked cars, traffic | Generated from the road and wall data | **Invented** |
| Glass towers, factories, ground floors without photos, roof shapes, tree positions within green areas | Generated | Plausible, not a copy |
| Corner towers of Haydarpasa, Selimiye, Kuleli, Hidiv Kasri and the Saracoglu stadium | Placed on the real outline | Approximate heights and shapes |
| Overpass heights | Not in any source; decks are lifted to clear the road below, with ramps kept as gentle as the space allows. About 275 of 3,964 crossings have less headroom than they should. 20 of 10,470 bridge and ramp ends for cars do not quite meet the street (17 by less than 2 m; 3 are loose ends in the map data) | Drivable, not surveyed |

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

Only what is near the camera is loaded. The far city comes in 8 km squares, full tiles within a few kilometres, reshaped buildings within about 800 m, and balconies, cars and grass within a few hundred metres. All of it is dropped again behind you. Blocks hidden behind other buildings are not drawn. Quality adjusts itself to keep the picture smooth; add `#fix=1` to the address to stop that.

| File in `app/` | Job |
|---|---|
| `main.js` | Streaming, materials, sun and sky, traffic, controls, the mirror image in the water |
| `worker.js` | Unpacks tiles, reshapes buildings, places balconies, street furniture and roads |
| `fx.js` | Light shafts, haze, ambient shadow, glow, colour grading, motion blur, edge smoothing |
| `models.js`, `parts.js` | Cars and plane; building parts and street furniture |
| `monuments.js` | The individually modelled landmarks in three levels of detail, and their stone, lead and glass |
| `drive.js` | Car and plane physics |

## Data for further work

`app/data/t/<ix>_<iy>_r.json.gz` holds each tile's roads: `[class, width m, g|b|r (ground, bridge, ramp), one-way, name, [x,y,z in decimetres from the tile centre...]]`.
`groundAt(x,z)` in `app/main.js` returns ground height in metres; `surf(x,z,y)` in `app/drive.js` also knows bridges and ramps. World axes: x east, y up, z south, origin 41.0 N 29.4 E.

## Rebuild

`build/` has every step (`streets.py` makes the road surfaces and gardens, `historic.py` the smaller mosques, palaces, walls, bazaar and malls; `arch.py` is the kit of columns, arches, mouldings and carved textures with which `mosques.py` and `dolmabahce.py` model the landmarks, written out by `monuments.py`; `fetch_west` and `fetch_s2_west` add the western strip of Fatih): `fetch_*`, `prep_raster`, `prep_vector`, `calibrate_heights`, `prep_tiles`, `prep_places`, `landmarks`, `facade_plan`, `fetch_px`, then `build_all.sh` (facades, tiles, landmarks, index). `fetch_px.py` resumes where it stopped, so more real facades can be added later. Set `IST_WORK` to a folder for the raw data (about 1.5 GB, plus about 5 GB if you download all 20,000 street photos).

## Visual reference

The municipality's own 3D map, https://3bistanbul.ibb.gov.tr, was looked at to compare shapes and colours. It is marked all rights reserved, so nothing was copied from it: no geometry, textures or images.

## Licences

Buildings and roads: (c) OpenStreetMap contributors, Microsoft, Overture Maps, ODbL. Facade images (`app/data/f`): cut from street photos by Panoramax contributors **burakonder** and **p20r4h08zu8**, CC BY-SA 4.0; these derived images are shared under the same licence. Heights: GlobalBuildingAtlas (Zhu et al. 2025, TUM), **CC BY-NC 4.0, so non-commercial use only**. Terrain: GEDTM30, OpenGeoHub, CC BY 4.0. Imagery: contains modified Copernicus Sentinel data 2026. three.js: MIT.

## Light and surfaces

* The sky is calculated, baked once per time of day into an HDR map, and lights everything; it is not a photograph.
* Sun shadows widen with distance from what casts them. Ambient shadow, light shafts and haze are added afterwards.
* The sea mirrors the shore (a second picture of the scene from below the surface) when you are near it and lower than 170 m.
* Weathering, damp streaks, tile patches, roughness and stone joints are procedural noise: plausible, **not** real stains.
* Roof tile colours are spread by chance over five real tones; which house has which is **invented**.
* On weak graphics the mirror image, soft shadow edges and motion blur are off, and fewer pixels are drawn (never under 55%) and then scaled up and sharpened. The game aims at 60 frames a second and cuts sharpness last. Start it with `Start Istanbul 3D.bat`: an ordinary browser window often runs on the slower graphics chip.
