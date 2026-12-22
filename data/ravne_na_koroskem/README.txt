GeoNaselje 3D — Lokalni uradni prostorski sloji za občino Ravne na Koroškem
===========================================================================

Status samodejnega prenosa:
- Državni portali (eProstor/GURS, ARSO LiDAR, DRSV, GeoZS, PIS) blokirajo
  samodejne strežniške zahteve iz oblaka (HTTP 403 / zavrnjena povezava).
- Aplikacija zato samodejno uporablja visoko-podrobne odprte vire (Copernicus
  DEM GLO-30 z bikubično interpolacijo, Sentinel-2 L2A / Landsat, ESA WorldCover
  10 m in OpenStreetMap Overpass) na enotni mreži 10 m v D96/TM (EPSG:3794).

1-koračna navodila za ročno dodajanje uradnih slojev (shranite datoteko sem ali naložite v stranskem meniju):

1. `lidar_dmr.tif` (Uradni ARSO LiDAR DMR 1 m / 5 m, EPSG:3794)
   - Portal: https://gis.arso.gov.si/evode/ (zavihek LiDAR) ali https://ipi.eprostor.gov.si/jgp/
   - Ob prisotnosti datoteke se mreža samodejno zgosti na 5 m.

2. `poplave_drsv.geojson` ali `poplave_drsv.gpkg` / `.zip` (DRSV Poplavna nevarnost Q10/Q100/Q500)
   - Portal: https://gis.arso.gov.si/evode/ ali Atlas voda (DRSV) -> izvoz poligonov za občino Ravne na Koroškem.

3. `plazljivost_geozs.geojson` ali `plazljivost_geozs.gpkg` / `.zip` (GeoZS Plazljivost)
   - Portal: https://www.geo-zs.si/ (Karta verjetnosti pojavljanja zemeljskih plazov).

4. `opn_nrp.geojson` ali `opn_nrp.gpkg` / `.zip` (OPN — Namenska raba prostora)
   - Uradni portal: https://pis.eprostor.gov.si/pis/prenos-podatkov
   - Pot prenosa: Občinsko načrtovanje -> Občinski prostorski načrt ->
     Zaključeni akti - namenska raba prostora (občina Ravne na Koroškem).
   - Alternativa za celotno Slovenijo: naložite `nrp_nrp_pas.gpkg` (~666 MB) kot
     GitHub Release asset v repozitoriju `zanlesnik13-cpu/Geonaselje-3D`.

Izbirni sloji pravnih režimov (`.geojson`, `.gpkg`, `.zip`, `.shp`):
Aplikacija samodejno zazna tudi naslednje sloje po ključnih besedah v imenu datoteke:
- Vodovarstvena območja (VVO):          `vvo`, `vodovarst`
- Natura 2000:                          `natura`, `n2000`, `spa`, `sac`
- Naravne vrednote in zavarovana obm.:  `naravn`, `zavarovan`, `epo`, `park`
- Kulturna dediščina (RKD):             `kulturn`, `rkd`, `dediscin`, `heritage`
- Koridorji daljnovodov in plinovodov:  `daljnovod`, `plinovod`, `elektro`, `koridor`, `gji`
- Državni prostorski načrti (DPN):      `dpn`, `drzavn`
- Drugi evidentirani pravni režimi:     `rezim`, `omejit`, `varoval`
