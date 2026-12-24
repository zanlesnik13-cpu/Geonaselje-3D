# GeoNaselje 3D — Tehnična in metodološka dokumentacija za seminarsko poročilo (Geoinformatika II)

> **Repozitorij:** `zanlesnik13-cpu/Geonaselje-3D`  
> **Namen dokumenta:** Celovit, strokoven pregled arhitekture, podatkovnih virov, matematičnih metod, 3D geoinformacijskih standardov ter omejitev aplikacije **GeoNaselje 3D**, pripravljen kot neposredna podlaga za pisanje akademskega seminarskega poročila pri predmetu *Geoinformatika II*.

---

## 1. Namen in splošna arhitektura aplikacije GeoNaselje 3D

**GeoNaselje 3D** je spletna geoinformacijska aplikacija za prostorsko vrednotenje lokacij, preverjanje pravne dopustnosti gradnje glede na Občinski prostorski načrt (OPN), večkriterijsko analizo primernosti prostora (MCDA), primerjavo modela z uradno namensko rabo prostora (NRP) ter parametrično **3D-modeliranje zasnov stanovanjskih naselij** (LoD 0–2) z izvozom v standard **CityJSON v2.0** in generiranjem celovitega **PDF elaborata**.

### 1.1 Državni koordinatni sistem D96/TM (`EPSG:3794`)
Vse prostorske analize, rastrske operacije, vektorski preseki, izračuni površin, naklonov, razdalj, bilanc zemeljskih del in 3D-geometrije potekajo **izključno v slovenskem državnem koordinatnem sistemu D96/TM (`EPSG:3794`)**:
- Projekcija je konformna prečna Mercatorjeva projekcija na elipsoidu GRS80 (merilo $k_0 = 0{,}9999$, osrednji poldnevnik $15^\circ\text{ E}$, lažni vzhod $500\,000\text{ m}$, lažni sever $-5\,000\,000\text{ m}$).
- Enotna metrična rastrska mreža (*master grid*) ima prilagodljivo ločljivost $\Delta x = \Delta y \in [10\text{ m}, 40\text{ m}]$ (samodejno prilagojena velikosti občine, npr. $10\text{–}20\text{ m}$ za manjše občine, $30\text{–}40\text{ m}$ za celotne velike občine $> 100\text{ km}^2$).
- S tem se popolnoma izognemo površinskim in dolžinskim popačenjem projekcije Web Mercator (`EPSG:3857`), ki se uporablja zgolj kot prikazna podlaga v spletnem brskalniku (Leaflet / PyDeck).

### 1.2 Tehnološki sklad
- **Uporabniški vmesnik:** Python 3.12+, Streamlit (`@st.fragment` za odzivno posodabljanje posameznih modulov brez ponovnega zagona celotne strani).
- **Prostorska obdelava:** `geopandas`, `shapely` (2.0+, `STRtree`), `rasterio`, `rioxarray`, `xarray`, `pyproj`, `scipy` (`distance_transform_edt`, `ndimage.label`, `RegularGridInterpolator`), `numpy`, `pandas`.
- **Daljinsko zaznavanje (STAC):** `pystac-client`, `planetary-computer`, `odc-stac` (Copernicus DEM, Sentinel-2 L2A, ESA WorldCover).
- **Kartografija, 3D vizualizacija in poročila:** `folium`, `streamlit-folium`, `pydeck`, `plotly`, `matplotlib`, `reportlab` (Platypus za večstranski A4 PDF elaborat z ovijanjem besedila in pisavo DejaVu Sans za šumnike).
- **Umetna inteligenca:** Google Gemini API (`google-genai` / REST z avtomatskim preklopom *Free → Paid* in determinističnim lokalnim usmerjevalnikom).

### 1.3 Pregled programskih modulov

| Modul | Glavna vloga v arhitekturi |
| :--- | :--- |
| `app.py` | Glavna Streamlit aplikacija: upravljanje seje (`st.session_state`), stranski meni (izbira občine/območja, način delovanja, nalaganje uradnih slojev), vseh 5 delovnih okolij ter izvozi. |
| `geodezija_crs.py` | Koordinatne pretvorbe med `EPSG:4326` (WGS84) in `EPSG:3794` (D96/TM), izdelava metričnih okvirjev (*bbox*), izračun metričnih razdalj ter izvoz rastrov v GeoTIFF (`EPSG:3794`). |
| `prostorski_podatki.py` | Izgradnja enotne metrične mreže (`master_grid`), nalaganje meja slovenskih občin, DMR (ARSO LiDAR ali Copernicus DEM), satelitskih slojev (Sentinel-2 NDVI/NDBI, ESA WorldCover), OSM infrastrukture (z omejenim časovnim oknom za velike občine) ter uradnih/informativnih slojev nevarnosti. |
| `mcda_primernost.py` | Normalizacija 7 prostorskih kriterijev na lestvico $0\text{–}100$, gradnja maske trdih omejitev, izračun tehtane linearne kombinacije (WLC), avtomatsko iskanje Top 5 kandidatnih območij (`scipy.ndimage.label`) ter analiza občutljivosti (OAT $\pm 10/20/30\,\%$ + 4 scenariji). |
| `opn_primerjava.py` | Nalaganje celotnega slovenskega uradnega PIS OPN (prek GitHub Releases ali lokalno/ročno), klasifikacija podrobne namenske rabe (PNRP), izdelava 4-razredne karte dopustnosti (`ZELENA/RUMENA/RDEČA/SIVA`), matrika skladnosti z OPN in indeks IoU, točni vektorski preseki v `EPSG:3794` ter 300 DPI karte. |
| `model_3d.py` | Generiranje 3 urbanističnih zasnov (`A`, `B`, `C`), 3D geometrija za **LoD 0 / LoD 1 / LoD 2** (strehe, semantične ploskve), bilanca izkop/nasip na 2 m DMR pod-mreži, urna osončenost (`06:00–19:00`) s senčenjem stavb in reliefa, 5-točkovna topološka kontrola, 3D primerjava Top 5 lokacij, preveritev skladnosti s PIP in validiran izvoz **CityJSON v2.0**. |
| `kartografija.py` | Kartografski sestavljalnik (QGIS-slog za 300 DPI PNG/PDF izpise) ter generator celovitega večstranskega **PDF elaborata** (ReportLab Platypus + vdelane D96/TM karte, grafi, 2D geodetski prerez terena in *Kratek zaključek*). |
| `map_overlay.py` | Pretvorba D96/TM rastrov v georeferencirane prozorne PNG sloje za Leaflet, integracija uradnih **GURS WMS** slojev (DOF, Kataster nepremičnin) ter interaktivna izbira točke/poligona. |
| `ai_pomocnik.py` | Dvoslojni AI Pomočnik: prepoznavanje namena, lokacije, tipologije stavb (`A/B/C`) in števila enot iz naravnega slovenskega jezika, izvedba prostorskih analiz in generiranje strokovne interpretacije (Gemini z varovalom proti odrezanim odgovorom). |
| `data/pip_rules.json` | Strukturirana baza splošnih pravil PNRP (`SSe`, `SSs`, `SSv`, `SS`, `SK`, `CU`, `K1`, `G`, `V`, …) z oznako `verified: false`, kadar občinski tekstualni odlok PIP še ni posebej verificiran. |

---

## 2. Dva načina delovanja aplikacije

Aplikacija strogo ločuje med **pravno-skladnim načrtovanjem** in **raziskovalnim vrednotenjem prostorskega načrta**, s čimer preprečuje metodološko napako zamenjevanja fizične primernosti zemljišča s pravno dopustnostjo gradnje. Ob preklopu načina se zastareli rezultati v seji samodejno počistijo.

### 2.1 Način 1: Načrtovanje v skladu s prostorskimi akti (`compliant`)
Namenjen realnemu prostorskemu načrtovanju znotraj veljavnega pravnega okvira:
1. **Obvezna predhodna presoja dopustnosti (`Korak 1`):** Pred MCDA se na osnovi uradnega OPN/NRP, izbrane tipologije stavb (`A`, `B` ali `C`) in pravnih režimov izračuna **4-razredna karta dopustnosti stanovanjske gradnje**:
   - 🟢 **ZELENA (Dopustno):** Stavbno zemljišče z dopustno stanovanjsko rabo za izbrano tipologijo, brez absolutnih prepovedi in brez nerešenih pogojnih omejitev. **Samo ZELENE celice vstopajo v MCDA.**
   - 🟡 **RUMENA (Pogojno dopustno / potrebna soglasja):** Območja, kjer so potrebni dodatni pogoji ali soglasja (npr. VVO, kulturna dediščina ZVKDS, Natura 2000, varovalni pasovi cest/vodotokov, predvideni OPPN). Izključena iz samodejne izbire lokacij v Načinu 1.
   - 🔴 **RDEČA (Prepoved / nedopustno):** Kmetijska zemljišča (`K1`, `K2`), gozdovi (`G`), vodna telesa (`V`), obstoječe stavbe, visoka poplavna/plazljiva nevarnost ali nedopustna tipologija (npr. bloki tipa `C` na `SSe`).
   - ⚪ **SIVA (Manjkajoči podatki):** Kadar uradni grafični OPN ni naložen; aplikacija v Načinu 1 **nikoli** ne uporabi informativnega približka kot pravnega dokaza.
2. **Stroga matematična blokada v MCDA:**
   $$S(x, y) = M_{\text{dopustnost}}(x, y) \cdot M_{\text{omejitve}}(x, y) \cdot \sum_{i=1}^{7} w_i \, c_i(x, y)$$
   kjer je $M_{\text{dopustnost}}(x, y) \in \{0, 1\}$ (enako $1$ izključno na ZELENIH celicah) in $M_{\text{omejitve}}(x, y) \in \{0, 1\}$ zaklenjena maska zakonskih/tehničnih prepovedi (obstoječe stavbe, vode, poplave, plazovi). Vse nedopustne celice dobijo vrednost `NaN` — visoka osončenost ali bližina cest zato **nikoli ne moreta preglasiti zakonske prepovedi**.
3. **Diagnostika razdrobljenosti:** Kadar v občini obstajajo ZELENE površine ($> 0\text{ ha}$), a noben strnjen sklop ne dosega minimalne velikosti kandidata (`min_area_ha`), aplikacija izpiše jasno diagnostično pojasnilo in ločeno prikaže uradne OPN izključitve ter informativne približke (DEM).

### 2.2 Način 2: Vrednotenje smiselnosti OPN (`evaluate_opn`)
Namenjen raziskovalnemu in kritičnemu vrednotenju obstoječega OPN:
1. **Neodvisna MCDA brez OPN:** OPN je strogo izključen iz omejitev in uteži MCDA. Model oceni prostor izključno po naravnih, reliefnih, okoljskih in infrastrukturnih kriterijih.
2. **Primerjava z OPN (4 razredi skladnosti):** Rezultat neodvisne MCDA se nato v 4. delovnem okolju prekrije z uradnim OPN in razdeli na 4 razrede (*Skladno*, *Neizkoriščen potencial*, *Konflikt / odstopanje*, *Ostalo*).
3. **Hipotetični 3D scenarij:** Generiranje 3D zasnov je mogoče tudi na površinah zunaj stanovanjskega OPN, vendar je v celotnem vmesniku in na 1. strani PDF elaborata jasno označeno z opozorilom, da gre za **raziskovalni, hipotetični scenarij**, ki ne predstavlja potrditve dopustnosti gradnje.

---

## 3. Podroben opis vseh 5 delovnih okolij (Zavihkov 1–5)

| Zavihek | Ime delovnega okolja | Kaj uporabnik opravi in kaj prejme |
| :--- | :--- | :--- |
| **1** | **🤖 1. AI Pomočnik** | Interaktivni pogovorni vmesnik v slovenščini. Uporabnik zapiše naravno zahtevo (npr. *»Analiziraj primernost gradnje 20 vrstnih hiš v občini Novo mesto«*). Pomočnik prepozna občino, tipologijo (`A/B/C`) in število enot, samodejno naloži sloje v D96/TM, izvede MCDA/OPN/3D analize, prikaže karte in tabele ter ponudi 1-klik gumbe za nadaljnje korake (npr. `3D: 20 enot (Tip B) na #1`). |
| **2** | **🗺️ 2. Podatki in Dejavniki** | Izbira območja (celotna občina v Sloveniji ali krog z izbranim radijem), pregled kakovosti in izvora slojev (*Uradni* vs. *Približek*), kartografski vpogled v posamezne dejavnike (DMR, naklon, ekspozicija, osončenost, NDVI, WorldCover, razdalje do cest/storitev/vodotokov, poplave, plazljivost) s podlago **GURS DOF / Kataster nepremičnin WMS** ter izvoz slojev v GeoTIFF (`EPSG:3794`). |
| **3** | **⚖️ 3. MCDA Primernost** | V Načinu 1 najprej prikaže **Karto dopustnosti stanovanjske gradnje** z interaktivnimi kliki na poligone OPN/EUP (status, NRP/EUP, akt, tipologije, omejitve, vir). Nato uporabnik nastavi scenarij ali ročne uteži 7 kriterijev, trde omejitve in minimalno površino kandidata. Sistem izračuna 5 razredov primernosti, poišče Top 5 kandidatnih območij ter omogoča **analizo občutljivosti MCDA** (OAT $\pm 10/20/30\,\%$ in 4 scenariji). |
| **4** | **🏛️ 4. Primerjava z OPN** | Kvantitativna primerjava modela MCDA z uradnim občinskim OPN: 4-razredna karta skladnosti, matrika skladnosti (`ha`, `%`), indeks prekrivanja **IoU / Jaccard**, grafični pregled glavnih vzrokov konfliktov znotraj stanovanjskih površin OPN, analiza Top 5 potencialnih in konfliktnih območij ter 300 DPI kartografski izpis (PNG/PDF). |
| **5** | **🏙️ 5. 3D Zasnova Naselja** | Izbira lokacije (kandidat `#1–#5` ali lasten narisan poligon / parcela), tipologije (`A`, `B`, `C`), ciljnega števila stanovanj, etažnosti, odmikov, parkirnih mest in **ravni podrobnosti (LoD 0 / LoD 1 / LoD 2)**. Vključuje interaktivni 3D pregledovalnik (PyDeck + Plotly), **semantični pregledovalnik stavb**, 2D geodetski prerez terena (*Izkop/Nasip*), urno krivuljo osončenosti (`06:00–19:00`), 5-točkovno topološko kontrolo, **3D primerjavo Top 5 lokacij (2D vs. 3D)**, preveritev skladnosti s PIP ter izvoz v **CityJSON v2.0**, GeoJSON, CSV in celoten **PDF elaborat**. |

---

## 4. Podatkovni viri (Uradni vs. Odprti približki)

Aplikacija dosledno označuje izvor in zanesljivost vsakega podatkovnega sloja v vmesniku, poročilih in PDF elaboratu.

| Podatkovni sloj | Vir podatkov | Status | Ločljivost / format | Opombe in omejitve |
| :--- | :--- | :--- | :--- | :--- |
| **Občinski prostorski načrt (OPN / NRP)** | Uradni **PIS / GURS** (celotna Slovenija prek GitHub Releases `opn-slovenija-v1`, ali ročni uvoz GeoJSON/GPKG/SHP) | 🟢 **Uradni grafični sloj** | Vektor (`EPSG:3794`) | Grafični poligoni NRP/EUP so uradni; občinski tekstualni odloki (PIP) za posamezno EUP niso samodejno verificirani. |
| **Ortofoto in kataster (DOF / KN)** | **GURS WMS** (`prostor.zrc-sazu.si` / `ipi.eprostor.gov.si`) | 🟢 **Uradna podlaga** | WMS (prikazni sloj) | Uporabljen kot referenčna kartografska podlaga na interaktivnih zemljevidih. |
| **Digitalni model reliefa (DMR)** | **Copernicus DEM GLO-30** (Planetary Computer STAC) ali ročno naložen **ARSO LiDAR DMR** | 🟡 Približek / 🟢 Uradni (ob nalaganju) | $30\text{ m}$ (GLO-30) / $1\text{ m}$ (LiDAR) | Za študentsko/občinsko raven zadostuje GLO-30; za projektno natančnost izkopov je priporočljiv ARSO LiDAR DMR 1 m. |
| **Vegetacija in pozidava (NDVI / NDBI)** | **Sentinel-2 L2A** (Planetary Computer STAC, brezoblačni kompozit) | 🟡 Odprti satelitski vir | $10\text{–}20\text{ m}$ | Izračun vegetacijskega indeksa NDVI in indeksa pozidanosti NDBI. |
| **Pokrovnost tal** | **ESA WorldCover** | 🟡 Odprti satelitski vir | $10\text{ m}$ | Razredi: gozd (`10`), grmičevje (`20`), travinje (`30`), njive (`40`), pozidano (`50`), voda (`80`). |
| **Ceste, stavbe, storitve, vodotoki** | **OpenStreetMap** (OSM 0.6 CGImap / Overpass API z omejenim časom čakanja) | 🟡 Odprti vektorski vir | Vektor → evklidska razdalja | Na zelo velikih občinah ($> 200\text{ km}^2$) lahko Overpass poteče; aplikacija takrat pošteno označi `OSM nedosegljiv` (brez lažnih `0 m` ali `999 m`). |
| **Poplavna nevarnost** | Informativni model (DMR + bližina vodotokov) ali ročni uvoz **DRSV eVode** | 🟡 Približek (manjka uradni DRSV) | Rastrska ocena $0\text{–}100$ | Uradni sloj **DRSV** ni vključen privzeto; v Načinu 1 je označen kot `missing_data`, dokler ni naložen. |
| **Plazljivost terena** | Informativni model (naklon terena $> 18^\circ$) ali ročni uvoz **GeoZS** | 🟡 Približek (manjka uradni GeoZS) | Rastrska ocena $0\text{–}100$ | Uradna karta plazljivosti **GeoZS** ni vključena privzeto; v Načinu 1 označena kot `missing_data`. |
| **Komunalna infrastruktura (GJI)** | Ni naložen (ocena po bližini pozidave) | ⚪ **Manjkajoč uradni sloj** | — | Dejanskih kapacitet vodovoda, kanalizacije in elektrike brez uradnega **GJI** ni mogoče potrditi. |
| **Tekstualni PIP (odloki OPN/OPPN)** | `data/pip_rules.json` (splošni okvir PNRP) | ⚪ **Neverificirano za EUP** | JSON | Služi kot tipološki okvir; za pravno zavezujočo preveritev je nujen vpogled v uradni občinski odlok. |

---

## 5. Uporabljene metode in matematične formule

### 5.1 Morfometrija reliefa in osončenost terena
Iz digitalnega modela reliefa $z(x, y)$ v metrični mreži D96/TM se s centralnimi diferencami izračunata parcialna odvoda $p = \frac{\partial z}{\partial x}$ in $q = \frac{\partial z}{\partial y}$:
- **Naklon terena ($\alpha$):**
  $$\alpha = \arctan\!\left(\sqrt{p^2 + q^2}\right) \cdot \frac{180^\circ}{\pi}$$
- **Ekspozicija / azimut pobočja ($\psi$):**
  $$\psi = \left(\operatorname{atan2}(-p, q) \cdot \frac{180^\circ}{\pi}\right) \bmod 360^\circ$$
- **Indeks osončenosti terena ($I_{\text{sonce}} \in [0, 100]$):** prilagojen geografski širini Slovenije ($\varphi \approx 46^\circ\text{ N}$), kjer južna, jugovzhodna in jugozahodna pobočja z zmernim naklonom dosežejo najvišjo vrednost, strma severna pobočja pa najnižjo (kombinacija kosinusa vpadnega kota sončnih žarkov in teže za južno orientacijo).

### 5.2 Evklidske razdalje do infrastrukture
Za vsak linijski/točkovni vektorski sloj (ceste, javne storitve, vodotoki, obstoječa pozidava), rasteriziran na mrežo `EPSG:3794`, se izračuna točna evklidska razdalja z metodo `scipy.ndimage.distance_transform_edt`:
$$d(x, y) = \Delta x \cdot \min_{(x_0, y_0) \in F} \sqrt{(x - x_0)^2 + (y - y_0)^2}$$
kjer je $F$ množica celic infrastrukturnega sloja in $\Delta x$ ločljivost mreže v metrih.

### 5.3 Večkriterijska analiza primernosti (MCDA — WLC) in analiza občutljivosti
1. **Normalizacija 7 kriterijev ($c_i \in [0, 100]$):**
   - `slope` (naklon terena), `solar` (osončenost), `roads` (bližina cest), `services` (dostopnost javnih storitev), `utilities` (bližina pozidave/komunale), `landcover` (raba tal in varstvo gozdov), `hazards` (varnost pred poplavami in plazovi). Vsi kriteriji so strogo zamaskirani na poligon občine (`aoi_mask`).
2. **Tehtana linearna kombinacija (WLC):**
   $$w_i^{\text{norm}} = \frac{w_i}{\sum_{j=1}^{7} w_j}, \qquad S(x, y) = \sum_{i=1}^{7} w_i^{\text{norm}} \, c_i(x, y)$$
   (v Načinu 1 dodatno pomnoženo z $M_{\text{dopustnost}} \cdot M_{\text{omejitve}}$). Celice se razvrstijo v 5 razredov primernosti (Razred 1: izključeno / $< 35$, Razred 2: $35\text{–}50$, Razred 3: $50\text{–}65$, Razred 4: $65\text{–}80$, Razred 5: $\ge 80$).
3. **Avtomatsko iskanje kandidatnih območij:** Povezane komponente (`scipy.ndimage.label`, 8-sosednost) nad pragom ocene in minimalne površine `min_area_ha`, razvrščene po povprečni oceni in površini (Top 5).
4. **Analiza občutljivosti (OAT $\pm 10/20/30\,\%$ + 4 scenariji):** Metoda *One-At-a-Time* sistematično poveča in zmanjša utež vsakega posameznega kriterija za $\pm \delta\,\%$ (ob renormalizaciji preostalih uteži) ter izračuna stabilnost zmagovalne lokacije `#1` (`top1_stability_pct`), razpon površine Razreda 5 in najbolj vpliven kriterij.

### 5.4 Skladnost z OPN — indeks prekrivanja IoU (Jaccard)
Naj bo $A$ množica celic stanovanjskih površin po uradnem OPN in $B$ množica celic, ki jih model MCDA oceni kot primerne ($\ge$ prag primernosti):
$$\text{IoU} = \frac{|A \cap B|}{|A \cup B|} \cdot 100\,\%$$
Dodatna kazalnika sta **potrjenost OPN** ($\frac{|A \cap B|}{|A|} \cdot 100\,\%$) in pokritost modela z OPN ($\frac{|A \cap B|}{|B|} \cdot 100\,\%$). Štirje razredi matrike skladnosti so:
- **Skladno:** $A \cap B$
- **Neizkoriščen potencial:** $B \setminus A$
- **Konflikt / odstopanje:** $A \setminus B$
- **Ostalo:** $(A \cup B)^c$

### 5.5 Urbanistični kazalniki, urna osončenost in bilanca zemeljskih del
Za vsako 3D zasnovo (`A`, `B`, `C`) na parceli površine $P_{\text{parc}}$ se izračunajo:
- **Faktor zazidanosti (FZ):** $\text{FZ} = \frac{\sum A_{\text{tloris}}}{P_{\text{parc}}}$
- **Faktor izrabe (FI):** $\text{FI} = \frac{\sum \text{BTP}}{P_{\text{parc}}}$
- **Faktor zelenih površin (FZP):** $\text{FZP} = \frac{P_{\text{zelene}}}{P_{\text{parc}}} \cdot 100\,\%$
- **Parkirna mesta (PM):** $\text{PM}_{\text{skupaj}} \ge N_{\text{stanovanj}} \cdot \text{normativ PM/stan.}$ (za tip `C` z možnostjo podzemne garaže).
- **Urna osončenost (`06:00–19:00`):** Za izbrano sezono (zima, enakonočje, poletje) se za vsako uro izračunata sončni azimut in elevacija na $\varphi \approx 46^\circ\text{ N}$; s sledenjem žarkov (*ray-casting*) prek `STRtree` indeksa sosednjih predlaganih in OSM stavb ter horizonta DMR se določi delež neosenčenih stavb in povprečno število sončnih ur na dan.
- **Bilanca zemeljskih del (Izkop / Nasip):** Na $2\text{ m}$ interpolirani DMR pod-mreži pod tlorisom vsake stavbe z izravnano koto platoja $z_{\text{pad}}$:
  $$V_{\text{izkop}} = \sum_{z > z_{\text{pad}}} (z - z_{\text{pad}}) \cdot A_{\text{cel}}, \qquad V_{\text{nasip}} = \sum_{z < z_{\text{pad}}} (z_{\text{pad}} - z) \cdot A_{\text{cel}}$$

---

## 6. 3D-modeliranje in geoinformacijski standardi

### 6.1 Ravni podrobnosti (LoD 0, LoD 1, LoD 2)
- **LoD 0 (Tlorisi):** 2D tlorisne projekcije stavb (`FootPrint`) na koti terena v `EPSG:3794`.
- **LoD 1 (Prizmatični volumni):** Ekstrudirani kvadri od kote platoja $z_{\text{pad}}$ do višine objekta $z_{\text{pad}} + H$ z ravno streho.
- **LoD 2 (Arhitekturne strehe in semantične ploskve):** Generiranje realnih strešnih oblik glede na tipologijo (dvokapnica *gable*, štirikapnica *hip*, enokapnica *shed*, ravna streha z atiko *flat_parapet*) ter eksplicitna razčlenitev telesa stavbe na semantične površine: `GroundSurface`, `WallSurface` in `RoofSurface`.

### 6.2 Semantični pregledovalnik in 5-točkovna topološka kontrola
- **Semantični pregledovalnik:** Omogoča izbiro posamezne stavbe v 3D zasnovi in vpogled v vse njene geometrijske in urbanistične atribute (ID, tipologija, etažnost, višina, BTP, število stanovanj, kota platoja, izkop/nasip, naklon strehe, topološki status).
- **5-točkovna topološka kontrola (`run_topology_validation`):** Samodejno preveri vsako predlagano stavbo po 5 pravilih:
  1. *Prekrivanje stavb* (brez medsebojnih presekov tlorisov),
  2. *Minimalni odmiki* (medsosedski odmik in odmik od meje območja),
  3. *Dostop do ceste* (povezljivost z interno dovozno cesto),
  4. *Pravilna lega na terenu* (brez lebdenja ali prekomernega vkopavanja),
  5. *Znotraj območja gradnje* (100 % stavb znotraj dovoljene vektorske meje).

### 6.3 3D primerjava Top 5 lokacij (2D MCDA vs. 3D realnost)
Modul `benchmark_top5_sites_in_3d` postavi enako naselje (enaka tipologija, parametri, odmiki, PM in FZP) na vseh Top 5 lokacij iz 2D MCDA ter preveri, ali lokacija `#1` iz 2D analize ostane zmagovalna tudi po 3D oceni (osončenost, zemeljska dela, topologija, dejansko doseženo število enot).

### 6.4 Preveritev skladnosti s PIP in izvoz CityJSON v2.0
- **Preveritev skladnosti s PIP (`run_compliance_audit`):** 6-stolpčna revizijska tabela (*Preverjeni pogoj, Predpisano, Modelirano, Rezultat, Pravni vir, Odstopanje*) s 4 dovoljenimi statusi: `Izpolnjeno`, `Neizpolnjeno`, `Pogojno`, `Ni bilo mogoče preveriti`.
- **CityJSON v2.0 (`export_settlement_to_cityjson`):** Izvoz v odprti OGC standard **CityJSON v2.0** v `EPSG:3794` s celoštevilsko kvantizacijo oglišč (`transform.scale = [0.001, 0.001, 0.001]`), atributom `geographicalExtent`, objekti `Building`, `Road`, `LandUse`, semantičnimi ploskvami (`GroundSurface`, `WallSurface`, `RoofSurface`) ter vgrajeno strukturno validacijo. Izvoženo datoteko `.city.json` je mogoče neposredno odpreti v spletnem pregledovalniku **[ninja.cityjson.org](https://ninja.cityjson.org/)** ali v **QGIS (CityJSON Loader)**.

---

## 7. AI Pomočnik (`ai_pomocnik.py`) in PDF elaborat (`kartografija.py`)

### 7.1 AI Pomočnik
- **Dvoslojno usmerjanje:** Najprej deterministični lokalni razčlenjevalnik iz slovenskega besedila izlušči občino, radij ali celotno občino, želeno akcijo, tipologijo stavb (`A` = enodružinske, `B` = vrstne hiše, `C` = vila bloki) in ciljno število enot (npr. `20 vrstnih hiš` → `building_typology="B"`, `target_units=20`). Če je konfiguriran API ključ, Gemini JSON usmerjevalnik dopolni parametre uteži in omejitev, pri čemer ohrani izluščeno tipologijo in število enot.
- **Zanesljivo generiranje poročila:** Gemini klici uporabljajo `maxOutputTokens >= 6144` (zaradi porabe žetonov za razmišljanje pri novejših modelih) ter avtomatsko preverjanje popolnosti odgovora (ponovitev ob praznem, prekratkem ali sredi stavka prekinjenem besedilu; deterministični lokalni povzetek ob nedosegljivosti API-ja).
- **Spoštovanje Načina 1:** AI Pomočnik ne more zaobiti pravne blokade Načina 1 — če uporabnik zahteva 3D zasnovo na prepovedanem zemljišču, jo sistem zavrne z obrazložitvijo.

### 7.2 Večstranski PDF elaborat
Generator `build_full_elaborat_pdf` v modulu `kartografija.py` z uporabo knjižnice **ReportLab Platypus** (pisava `DejaVuSans` za polne slovenske šumnike in proporcionalne tabele z ovijanjem besedila `Paragraph`) samodejno sestavi dinamično poimenovan A4 elaborat (npr. `geonaselje_3d_elaborat_bled.pdf` ali `geonaselje_3d_elaborat_kamnik.pdf`), ki obsega do 5 vsebinskih sklopov:
1. **Stran 1:** Glava, opozorilo za Način 2 (če je aktiven), tabela izvora prostorskih slojev, statistika dejavnikov ter karta DMR v D96/TM.
2. **Stran 2:** Presoja dopustnosti gradnje in pravni režimi, povzetek MCDA + občutljivost, tabela Top 5 lokacij ter karta MCDA / dopustnosti.
3. **Stran 3:** Matrika skladnosti z OPN in indeks IoU, karta skladnosti z OPN ter stolpčni graf vzrokov konfliktov.
4. **Stran 4:** Primerjava 3D zasnov (A/B/C), tabela topološke kontrole (5 pravil) in CityJSON v2.0, graf urne osončenosti (`06:00–19:00`), bilanca zemeljskih del (ali 2D vs. 3D primerjava) ter **2D geodetski prerez terena (Izkop / Nasip + stavbe)**.
5. **Stran 5 + Kratek zaključek:** Tabela preveritve skladnosti s PIP ter uokvirjen **Kratek zaključek** z zmagovalno zasnovo, ključnimi kompromisi in seznamom manjkajočih uradnih slojev.

---

## 8. Prednosti, omejitve in predlogi za nadaljnji razvoj

### 8.1 Prednosti sistema
- **Enotna metrična natančnost (`EPSG:3794`):** Vse analize od 2D rastrov do 3D CityJSON v2.0 potekajo v uradnem slovenskem koordinatnem sistemu D96/TM.
- **Metodološka poštenost:** Stroga ločitev Načina 1 in Načina 2, jasno razlikovanje med uradnimi sloji in odprtimi približki ter brez lažnih številčnih vrednosti ob nedosegljivosti zunanjih servisov (npr. OSM).
- **Celovit delotok (*end-to-end*):** Od nalaganja prostorskih podatkov za poljubno slovensko občino prek MCDA, analize občutljivosti in primerjave z uradnim PIS OPN do 3D zasnov (LoD 0–2), topološke kontrole, CityJSON v2.0 in PDF elaborata.

### 8.2 Omejitve trenutne različice
- **Manjkajoči uradni sektorski sloji:** Uradni sloji poplavne nevarnosti (**DRSV**), plazljivosti (**GeoZS**), vodovarstvenih območij, kulturne dediščine (**RKD**), Nature 2000 ter gospodarske javne infrastrukture (**GJI**) niso samodejno vključeni prek državnih WFS/API storitev (potreben je ročni uvoz).
- **Tekstualni odloki PIP:** Grafični sloj OPN (NRP/EUP) je na voljo za celotno Slovenijo, medtem ko so številčni prostorski izvedbeni pogoji (FZ, FI, višina, streha) iz občinskih tekstualnih odlokov zastopani le kot splošni PNRP okvir (`verified: false`).
- **Odvisnost od javnih strežnikov Overpass/STAC:** Pri zelo velikih občinah ($> 200\text{ km}^2$) lahko javni strežniki Overpass za OSM zavrnejo ali prekinejo poizvedbo, zato manjkajo podatki o cestah in storitvah.
- **Ločljivost Copernicus DEM (30 m):** Za detajlno projektiranje zemeljskih del in mikrolokacijo posameznih parcel je potrebna uporaba uradnega **ARSO LiDAR DMR (1 m)**.

### 8.3 Predlogi za nadaljnji razvoj
1. Neposredna WFS/OGC API povezava na uradne slovenske sloje (**DRSV eVode**, **GeoZS**, **ARSO DMR 1 m**, **RKD**, **Natura 2000**, **GJI**).
2. Strukturirana digitalizacija in semantična povezava občinskih tekstualnih odlokov (PIP) po posameznih EUP (npr. prek strojno berljivega registra PIS).
3. Predpomnjenje (*pre-tile* / PBF) slovenskega cestnega in stavbnega omrežja OSM/GURS v lokalni podatkovni shrambi za takojšnje nalaganje tudi pri največjih občinah brez odvisnosti od javnih strežnikov Overpass.
4. Nadgradnja 3D-modela na **LoD 3** (odprtine, fasadni elementi, osončenost posameznih oken) ter avtomatski izračun komunalnih vodov in stroškovne ocene komunalnega opremljanja.
