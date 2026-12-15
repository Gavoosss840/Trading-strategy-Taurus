# `taurus.fair_value` — valorisation pour le tableau de bord

Composant **discrétionnaire**, séparé de l'algorithme. Rien dans Taurus ne
l'importe, aucune quantité d'ordre ne le lit, et l'appeler ne modifie aucun
fichier que la stratégie utilise. Il existe pour qu'un tableau de bord
demande un prix sans rien connaître des internes.

## Deux modes, et la différence est tout le sujet

```python
from taurus.fair_value import fair_value, fair_value_batch

fair_value("AAPL", required_return=0.09, price=230.0)   # fourchette ±3 à 8 %
fair_value("AAPL")                                       # fourchette ±15 à 30 %
```

**`required_return` donné** — le taux d'actualisation cesse d'être une
estimation et devient votre décision. Son erreur sort du calcul ; il ne
reste que l'incertitude sur la croissance. **Mesuré : ±3,2 % à ±7,5 %** sur
AAPL, MSFT, KO, JNJ. C'est le mode d'un choix discrétionnaire.

**`required_return` omis** — le taux est estimé depuis le bêta du titre et
la prime de marché de long terme de sa région. Répond à « combien ça
vaut », question qui n'a pas de réponse serrée : un point de taux déplace
la valeur de 15 à 20 %, et un point *est* l'erreur d'estimation ordinaire
— la prime de risque américaine porte un écart-type de 1,94 point sur
63 ans de données. **Mesuré : ±15 % à ±30 %.**

## Ce qu'il renvoie

Toujours `ticker`, `ok`, `reason`. Quand `ok` :

| champ | sens |
|---|---|
| `fair_value`, `low`, `high` | prix par action, et sa fourchette |
| `band_pct` | demi-largeur en % du centre — « 168 ± 7,5 % » |
| `price`, `upside_pct` | prix actuel et écart au juste prix |
| `implied_growth`, `growth_gap_pts` | la croissance que le prix actuel suppose, et son écart avec celle que la société a délivrée |
| `terminal_share` | part du prix venant de la perpétuité, typiquement 0,55 à 0,70 |
| `wacc`, `cost_of_equity`, `growth`, `growth_source` | les intrants |
| `notes` | ce que le calcul n'a **pas** pu faire |

Il ne renvoie **jamais un nombre nu**. Un prix sans sa fourchette se lit
comme une mesure, et un flux de trésorerie actualisé n'en est pas une.

## Actions du monde entier

`universe` est devenu **facultatif**. La devise, l'unité de cotation et la
région se déduisent du suffixe du ticker :

```python
fair_value("7203.T", required_return=0.10, price=2800.0)      # Tokyo, JPY
fair_value("NESN.SW", required_return=0.10, price=78.0)       # Zurich, CHF
fair_value("RELIANCE.NS", required_return=0.10, price=1300.0) # Mumbai, INR
```

39 places couvertes : Amérique du Nord, zone euro, Suisse, Nordiques, Londres,
Tel Aviv, Tokyo, Hong Kong, Australie, Nouvelle-Zélande, Singapour, Corée,
Taïwan, Inde, Brésil, Mexique, Afrique du Sud, Pologne, Turquie, Chine
continentale. Un suffixe inconnu retombe sur le dollar et la région
américaine, **avec une note** : une mauvaise devise est un mauvais prix.

Cinq régions de primes, mesurées sur l'historique complet de Kenneth French
et rétrécies entre elles : US 6,77 %, Europe 6,20 %, Asie-Pacifique hors Japon
6,65 %, Émergents 6,76 %, Japon 4,82 %.

**Unités de cotation — le contrat.** Londres cote en pence, Tel Aviv en
agorot, Johannesburg en cents : un cours de 964,40 vaut 9,64 livres.

`price=` et les prix renvoyés (`fair_value`, `low`, `high`) sont **tous dans
l'unité de COTATION**, celle qui s'affiche à l'écran. Passez 2850 pour une
action londonienne à 2850 pence, et le juste prix revient en pence.

Ça n'a pas toujours été vrai : jusqu'au commit 5bafd55 la fonction renvoyait
l'unité **principale** — `v / shares` donne des livres — alors que cette page
demandait l'unité de cotation. Tout appelant qui suivait la documentation se
trompait d'un facteur 100 sur Londres, Tel Aviv et Johannesburg. Corrigé, et
vérifié sur SHEL.L et ULVR.L.

**Le taux sans risque reste celui des bons du Trésor américain**, quelle que
soit la région : les fichiers internationaux de Kenneth French ne portent pas
de taux local. Il plafonne la croissance perpétuelle et plancher le coût de la
dette, donc pour une société japonaise ou suisse il faudrait le taux local —
passez `risk_free=`. Une note le signale à chaque appel hors États-Unis.

## Le taux à exiger

```python
from taurus.fair_value import suggested_required_return
suggested_required_return("sp500")
# {"required_return": 0.1079, "risk_free": 0.0432, "premium": 0.0647, ...}
```

Taux sans risque + prime de marché de long terme de la région : ce qu'un
investisseur a historiquement été payé pour porter le risque actions moyen.
**10,79 % pour les États-Unis.**

Ce n'est **pas** le WACC par titre. Celui-là est estimé et porte son erreur,
d'où une fourchette de 15 à 30 %. Celui-ci est un **choix**, le même pour
toutes les sociétés, donc son erreur sort du calcul et la fourchette tombe
à ~5 %. Le prix à payer : il ignore le risque propre à la société — une
compagnie des eaux et un fabricant de semi-conducteurs reçoivent le même
seuil. Pour **comparer** des titres c'est un avantage, l'hypothèse partagée
s'annule ; pour un verdict absolu sur un titre isolé c'est une
simplification qu'il faut connaître.

**Au taux suggéré, tout ressort surévalué** — de −17 % à −55 % sur AAPL,
MSFT, KO, JNJ, XOM, PG et NVDA. C'est mécanique : plus le taux exigé est
haut, plus tout paraît cher. Affichez donc le **rang**, pas le verdict.
« La moins chère des sept » tient ; « surévaluée de 40 % » veut dire
« surévaluée de 40 % *si* 10,79 % est le bon taux », et à 8 % Apple ne
serait plus qu'à −15 %.

Affichez le taux **à côté** du prix, jamais en réglage caché.

## Second avis : le multiple sectoriel

```python
fair_value("NEE", universe="sp500", required_return=0.09, price=72.0,
           multiple_fallback=True)
```

Désactivé par défaut : il télécharge le panel des pairs, ce que le mode
« taux exigé » évite justement. Activez-le pour les titres où le DCF refuse.

Champs ajoutés : `multiple_ok`, `multiple_fair_value`, `multiple_low`,
`multiple_high`, `multiple_band_pct`, `multiple_adj_r2`, `multiple_n_peers`,
`multiple_implied_mult`, `multiple_reason`.

**Ce n'est PAS un mélange 50/50 comme le pratique Goldman.** Mesuré sur tout
le S&P 500, les caractéristiques n'expliquent rien du multiple : R² de 0,042
avant effets sectoriels, fourchette ±66 %. L'argument qui plaidait pour —
une fourchette observée plutôt que postulée — se retourne, puisque le résidu
observé fait huit à dix fois celui du DCF.

À l'intérieur d'un secteur, la validation croisée un-contre-tous sépare les
vrais ajustements du sur-ajustement :

| secteur | R² ajusté | hors échantillon | médiane seule |
|---|---|---|---|
| Services aux collectivités | 0,72 | **±12 %** | 22 % |
| Immobilier | 0,62 | **±34 %** | 47 % |
| Technologie | 0,39 | ±66 % | 83 % |
| Santé | 0,30 | ±52 % | 61 % |
| Conso. défensive | 0,23 | ±44 % | 44 % |
| Industrie | 0,09 | ±42 % | 39 % |
| Services financiers | **−0,04** | **±296 %** | 62 % |

**Aucun secteur n'est codé en dur.** Le modèle se valide à l'appel et refuse
s'il ne bat pas la médiane de son secteur d'au moins un dixième. Quatre
passent aujourd'hui : collectivités, immobilier, technologie, santé.

**Où il sert vraiment** : là où le DCF échoue. NextEra et CBRE sont refusés
par le DCF et valorisés par le multiple. American Tower est pire que refusée
— le DCF répond 57 par action contre 190 de cours et 214 au multiple, un
désaccord de 3,7× dont le DCF ne donne aucun signe. **Quand les deux
divergent fortement, affichez-le : l'écart est l'information.**

Sur la technologie la fourchette reste à ±66 %, trop large pour servir de
prix. Affichez-la quand même : elle dit que le marché ne paie pas la
technologie en fonction de ces caractéristiques.

Les **banques** restent invalorisables par les deux routes. Le DCF dit
« no EBIT », et le multiple sort à 296 % hors échantillon sur un R² ajusté
négatif. Ce n'est pas un manque de données, c'est que ni l'un ni l'autre
n'est l'outil.

## Paramètres utiles

- `price=` / `market_cap=` — le point de données le plus fragile. Le
  fournisseur throttle son endpoint de cotation bien avant ses états
  financiers ; sans prix il n'y a ni `upside_pct` ni `implied_growth`. Un
  tableau de bord a déjà ses prix : passez-les.
- `growth=` — fige la croissance, rend la réponse reproductible.
- `universe=` — fixe la région, la devise et la place. Défaut `sp500`.
- `required_return=`, `beta=`, `risk_free=`, `horizon=`, `d_growth=`.

## En ligne de commande

```bash
python main.py --mode fair-value --tickers AAPL MSFT \
    --required-return 0.09 --json out/fv.json
```

JSON sur la sortie standard, et dans le fichier si `--json` est donné.
`--price` ne s'applique qu'à un ticker unique.

## Limites, qui sont celles du modèle et pas de ce module

La valorisation est `taurus.valuation.dcf_equity_value` : EBIT vers NOPAT,
réinvestissement **déduit** de la croissance par `g = ROIC × réinvestissement`,
dix ans explicites s'estompant vers une croissance perpétuelle plafonnée au
taux sans risque, valeur terminale de Gordon sans rente perpétuelle, moins
la dette nette.

- **La valeur terminale fait 55 à 70 % de la réponse.** Le prix est donc
  majoritairement une hypothèse sur la perpétuité. `terminal_share` est
  renvoyé pour que ça se voie.
- **La croissance est plafonnée** à `min(15 %, ROIC)` : on ne croît pas
  au-delà de ce que rapporte le capital qui le finance. Quand le plafond
  mord, une note le dit et la fourchette devient asymétrique.
- **Pour un titre isolé, les expositions SMB/HML/RMW/CMA sont omises** :
  estimer quatre bêtas sur 42 mois d'une seule action est du bruit, et le
  poolage sectoriel de la stratégie n'est pas disponible ici. Une note le
  signale à chaque appel en mode estimé.
- **Le bêta vient du secteur, réendetté sur la dette propre.** Une
  régression sur 40 mois d'un seul titre est du bruit : mesuré sur le
  S&P 500, KO sortait à 0,12 avec un t de 0,60 et un R² de 0,01, et XOM à
  **−0,48**. Le bêta d'actif est donc mutualisé par secteur, désendetté du
  levier médian du secteur, puis réendetté sur le D/E de la société, enfin
  rétréci par Blume (`0,67 × β + 0,33`). `beta_source` trace la chaîne
  entière. Le premier appel construit le pool (prix et fondamentaux de
  l'univers) ; les suivants sont gratuits.
- **Les banques ne sont pas valorisables ici.** JPMorgan renvoie
  `ok: false, reason: "no EBIT"`. Un établissement financier n'a pas de
  résultat d'exploitation au sens industriel, et un flux de trésorerie
  disponible à la firme n'a pas de sens pour lui. Comme les foncières, il
  relève d'une autre méthode.
- **Valeur négative supprimée** : quand la dette nette dépasse la valeur
  actualisée de l'entreprise, le module renvoie `ok: false` avec le motif
  plutôt qu'un prix négatif. Ça frappe surtout les foncières, qu'un flux de
  trésorerie actualisé ne sait pas valoriser — elles relèvent de l'actif net.
- Mesuré sur le S&P 500, la valeur médiane ressort autour de **0,58× le
  prix**. Soit le marché est cher sur ces hypothèses, soit le modèle rate
  encore quelque chose — probablement l'immatériel passé en charges. Ce
  n'est pas tranché, et le niveau absolu doit être lu avec ça en tête.
  Le **classement** entre titres est la partie robuste : quand le taux
  bouge d'un point, seuls 4 à 7 % des verdicts relatifs changent.
