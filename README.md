# GeoNaselje 3D

**Interaktivni 3D pregledovalnik primernosti prostora za načrtovanje stanovanjskih naselij** *(Interactive 3D Spatial Suitability & Residential Settlement Planning Workbench)*

GeoNaselje 3D is a geodetic & urban-planning web application built with **Streamlit**, operating strictly on a unified metric raster grid in the official Slovenian coordinate reference system **D96/TM (`EPSG:3794`)**. Developed for **Geoinformatika II**, it connects satellite earth observation, official Slovenian spatial layers (`GURS`, `ARSO`, `DRSV`, `GeoZS`, `PIS`), Multi-Criteria Decision Analysis (**MCDA**), municipal spatial plan (**OPN / NRP**) concordance, parametric **LoD 0–2** 3D settlement modeling, 5-rule topological validation, **2D-vs-3D** site benchmarking, **CityJSON v2.0** interoperability, and an AI orchestration assistant (**Gemini 4 Hydrogen → 3.8 Flash → 3.6 Flash** with automatic Free-to-Paid API failover).

---

## Delovni prostori / 5 Interactive Workspaces

| # | Delovni prostor | Ključne funkcionalnosti |
|---|---|---|
| **1** | **🤖 AI Pomočnik** *(privzeto)* | Pogovorna orkestracija vseh analiz v slovenščini/angleščini: prostorski dejavniki, MCDA, analiza občutljivosti (`±20 %`), primerjava z OPN, 3D zasnova naselja (`LoD 0–2`), topološka kontrola (5 pravil), 3D primerjava Top 5 lokacij (`2D vs. 3D`), 300 DPI kartografski izpis in izvoz `CityJSON v2.0`. |
| **2** | **🗺️ Podatki in Dejavniki** | Enotna mreža `D96/TM (EPSG:3794)`, izbor celotne občine (meja `admin_level=8`) ali radija, dinamični register uradnih lokalnih slojev `data/<obcina>/`, jasne oznake **🟢 Uradni podatek** vs. **🟡 Približek (odprti vir)**, **GURS Ortofoto (DOF 0,25 m)** in **GURS Kataster nepremičnin (KN)** WMS sloji. |
| **3** | **⚖️ Večkriterijska analiza (MCDA)** | 7 normaliziranih kriterijev (`0–100`), trde omejitve (stavbe, vodotoki + 15 m, poplave, plazljivost, naklon, opcijsko gozd), 4 scenariji, Top 5 kandidatnih območij in vektorizirana **analiza občutljivosti (OAT ±20 % + scenariji = 18 zagonov)** s stabilnostjo ranga in Tornado grafom. |
| **4** | **🏛️ Primerjava z OPN** | Branje uradnega občinskega OPN/NRP (`.gpkg`, `.geojson`, `.zip` Shapefile) ali transparentnega informativnega približka, 4-razredna matrika skladnosti (`Skladno`, `Neizkoriščen potencial`, `Konflikt`, `Ostalo`), indeks prekrivanja **IoU (Jaccard)**, analiza vzrokov konfliktov in **300 DPI PNG/PDF** izpis kart. |
| **5** | **🏙️ 3D Zasnova naselja** | 3 načini izbire območja (*Top 5 MCDA*, *ročni izris poligona* prek GURS DOF/KN, *uvoz katastrske parcele*), parametrične kontrole (ciljno št. stanovanj, etažnost, odmiki, parkirišča `PM`, `FZP`, strategija platoja), **3 urbanistične zasnove** (A: hiše, B: vrstne hiše, C: vila bloki), **urna astronomska osončenost (`06:00–19:00`)** s sencami in horizontom DMR, ločena bilanca **izkop / nasip (`m³`)**, **2D geodetski prerez terena**, **LoD 0 / LoD 1 / LoD 2** (dvokapnica, štirikapnica, enokapnica, atika), klikabilni **semantični pregledovalnik stavb**, **5-točkovna topološka kontrola** z rdečim označevanjem napak v 3D, **3D primerjava vseh Top 5 lokacij (`2D MCDA vs. 3D`)** ter validiran izvoz **CityJSON v2.0 (`.city.json`)**. |

---

## Uradni lokalni podatki (`data/<obcina>/`)

Aplikacija samodejno pregleda vse podmape v `data/` (npr. `data/sempeter_vrtojba/`, `data/ravne_na_koroskem/`, ali katerakoli druga občina `data/<ime_obcine>/`):

- `lidar_dmr.tif` — ARSO LiDAR DMR (`EPSG:3794`)
- `poplave_drsv.geojson / .gpkg / .zip / .tif` — DRSV poplavna nevarnost
- `plazljivost_geozs.geojson / .gpkg / .zip / .tif` — GeoZS plazljivost
- `opn_nrp.geojson / .gpkg / .zip` — uradni občinski OPN (namenska raba prostora — NRP)

Če lokalni uradni sloj še ni naložen, GeoNaselje 3D samodejno uporabi odprte vire (**Copernicus DEM GLO-30**, **Sentinel-2 L2A**, **ESA WorldCover 10 m**, **OpenStreetMap**) in to jasno označi kot *Približek (odprti vir)*.

---

## Interoperabilnost — CityJSON v2.0 (`EPSG:3794`)

Izvožene datoteke `.city.json` sledijo specifikaciji **CityJSON v2.0**:
- `transform` (`scale: [0.001, 0.001, 0.001]`, `translate`) in celoštevilsko kvantizirana oglišča
- `metadata.referenceSystem`: `https://www.opengis.net/def/crs/EPSG/0/3794`
- `Building` CityObjects z bogatimi semantičnimi atributi ter `GroundSurface`, `WallSurface`, `RoofSurface`
- Neposreden uvoz v **[ninja.cityjson.org](https://ninja.cityjson.org/)** in **QGIS (CityJSON Loader)**

---

## Metodologija in formule (`ℹ️` razlage v aplikaciji)

Vsak delovni prostor vključuje kompaktne **`ℹ️`** gumbe s formulami v zapisu LaTeX:
- **Relief in razdalje:** Horn/centralne diference za naklon in ekspozicijo, metrična Evklidska razdalja v `EPSG:3794`.
- **MCDA:** Utežena linearna kombinacija (WLC) z masko trdih izključitev in OAT `±20 %` analizo občutljivosti.
- **OPN:** Matrika prekrivanja in indeks `IoU (Jaccard)`.
- **3D naselje:** `FZ`, `FI`, `FZP`, `N_PM`, astronomska višina Sonca `α` + dolžina sence `L_s = H / tan(α)`, ločena integracija `V_izkop`, `V_nasip` in `B = V_izkop - V_nasip`.

---

## Zagon / Local Run

```bash
pip install -r requirements.txt
streamlit run app.py
```

*Opcijsko:* nastavite `GEMINI_API_KEY_FREE` in `GEMINI_API_KEY_PAID` v `.streamlit/secrets.toml` ali okoljskih spremenljivkah za Gemini AI poročila (brez ključa deluje zanesljiv lokalni analizator in usmerjevalnik).