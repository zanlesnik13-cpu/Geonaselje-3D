GeoNaselje 3D — Lokalni uradni prostorski sloji za občino Ravne na Koroškem
===========================================================================

Ko je v aplikaciji izbrana občina **Ravne na Koroškem** (način Visoka podrobnost),
modul `prostorski_podatki.py` samodejno zazna in naloži spodnje uradne datoteke,
če so prisotne v tej mapi (v nasprotnem primeru samodejno uporabi 10 m Sentinel-2,
ESA WorldCover, Copernicus DEM GLO-30 in OSM):

1. `lidar_dmr.tif`
   - Uradni ARSO LiDAR DMR (GeoTIFF, EPSG:3794 / D96/TM).
   - Ob prisotnosti te datoteke se mreža samodejno zgosti na visoko ločljivost (5 m).

2. `poplave_drsv.geojson` ali `poplave_drsv.gpkg` (ali `.zip` Shapefile)
   - Uradni sloj poplavne nevarnosti (DRSV / eVode — razredi Q10, Q100, Q500).

3. `plazljivost_geozs.geojson` ali `plazljivost_geozs.gpkg` (ali `.zip` Shapefile)
   - Uradni sloj verjetnosti pojavljanja zemeljskih plazov (GeoZS).

4. `opn_nrp.geojson` ali `opn_nrp.gpkg` (ali `.zip` Shapefile)
   - Uradni sloj namenske rabe prostora iz OPN občine Ravne na Koroškem (PIS / eProstor).
