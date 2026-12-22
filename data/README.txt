GeoNaselje 3D — Struktura mape `data/` (uradni prostorski podatki in pravila PIP)
=================================================================================

Ta mapa vsebuje lokalne uradne prostorske sloje po občinah ter strukturirano
bazo pravil prostorskih izvedbenih pogojev (`pip_rules.json`).

Struktura mape:
---------------
data/
├── README.txt                  (ta datoteka)
├── pip_rules.json              (baza pravil OPN/OPPN/DPN in PIP po PNRP/EUP)
├── sempeter_vrtojba/           (uradni sloji za občino Šempeter–Vrtojba)
│   └── README.txt
└── ravne_na_koroskem/          (uradni sloji za občino Ravne na Koroškem)
    └── README.txt

Dodajanje katerekoli druge slovenske občine:
--------------------------------------------
Ustvarite podmapo `data/<ime_obcine>/` z malimi črkami in podčrtaji (brez šumnikov:
č->c, š->s, ž->z, presledki/vezaji -> `_`), npr.:
  - `data/ljubljana/`
  - `data/nova_gorica/`
  - `data/maribor/`
  - `data/ajdovscina/`

Aplikacija samodejno prepozna vsako podmapo v `data/` in prikaže število
najdenih uradnih slojev (npr. `2/4 uradnih slojev`) v stranskem meniju.

1. Štirje glavni uradni sloji (v `data/<ime_obcine>/`):
--------------------------------------------------------
Podprti formati vektorskih slojev: `.geojson`, `.gpkg`, `.zip`, `.shp`.
(Datoteke so lahko poimenovane natančno kot spodaj ali s pripadajočo ključno besedo.)

  1. `lidar_dmr.tif`
     - Uradni ARSO LiDAR DMR (1 m / 5 m, EPSG:3794).
     - Ob prisotnosti datoteke se mreža samodejno zgosti na 5 m.
     - Portal: https://gis.arso.gov.si/evode/ (zavihek LiDAR) ali https://ipi.eprostor.gov.si/jgp/

  2. `poplave_drsv.geojson` / `poplave_drsv.gpkg` / `.zip`
     - DRSV Poplavna nevarnost (Q10/Q100/Q500).
     - Portal: https://gis.arso.gov.si/evode/ (Atlas voda / DRSV)

  3. `plazljivost_geozs.geojson` / `plazljivost_geozs.gpkg` / `.zip`
     - GeoZS Karta verjetnosti pojavljanja zemeljskih plazov.
     - Portal: https://www.geo-zs.si/

  4. `opn_nrp.geojson` / `opn_nrp.gpkg` / `.zip`
     - OPN — Namenska raba prostora (NRP / PNRP).
     - Uradni portal: https://pis.eprostor.gov.si/pis/prenos-podatkov
     - Pot prenosa: Občinsko načrtovanje -> Občinski prostorski načrt ->
       Zaključeni akti - namenska raba prostora.
     - OPOMBA za celotno Slovenijo (`nrp_nrp_pas.gpkg`, ~666 MB):
       Ker GitHub ne dovoli datotek > 100 MB v repozitoriju, datoteko za celotno
       Slovenijo naložite kot GitHub Release asset v repozitoriju
       `zanlesnik13-cpu/Geonaselje-3D` — aplikacija jo samodejno odkrije,
       pretoči in obreže po aktivnem območju (bbox) z nizko porabo RAM.

2. Sedem izbirnih slojev pravnih režimov (v `data/<ime_obcine>/`):
-------------------------------------------------------------------
Aplikacija samodejno prepozna naslednje izbirne vektorske sloje (`.geojson`,
`.gpkg`, `.zip`, `.shp`) po ključnih besedah v imenu datoteke. Če sloj manjka,
aplikacija to pošteno označi kot `manjkajoči podatki` (nikoli tiho ne predpostavi,
da omejitve ni):

  - Vodovarstvena območja (VVO):        `vvo`, `vodovarst`
  - Natura 2000:                        `natura`, `n2000`, `spa`, `sac`
  - Naravne vrednote in zavarovana obm.:`naravn`, `zavarovan`, `epo`, `park`
  - Kulturna dediščina (RKD):           `kulturn`, `rkd`, `dediscin`, `heritage`
  - Koridorji daljnovodov in plinovodov:`daljnovod`, `plinovod`, `elektro`, `koridor`, `gji`
  - Državni prostorski načrti (DPN):    `dpn`, `drzavn`
  - Drugi evidentirani pravni režimi:   `rezim`, `omejit`, `varoval`

3. Baza pravil PIP (`data/pip_rules.json`):
-------------------------------------------
Vsebuje strukturirana pravila OPN/OPPN/DPN in prostorsko izvedbene pogoje (PIP)
po oznakah PNRP (`SS`, `SB`, `SK`, `SP`, `CU`, `K1`, `K2`, `G`, `V`, `P` idr.).
Ne brišite in ne prepisujte te datoteke, saj jo uporablja Način 1
(»Načrtovanje v skladu s prostorskimi akti«) pri preverjanju dopustnosti
tipologij (A/B/C), etažnosti, FZ/FI, odmikov, zelenih površin in parkirnih mest.
