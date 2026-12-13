# Gestion des stocks : la formule tient-elle sa promesse sur des ventes réelles ?

Ce projet applique les règles classiques de gestion des stocks (classement ABC-XYZ, quantité économique de commande, stock de sécurité et point de commande) aux ventes réelles d'un grossiste, puis rejoue jour par jour le dernier trimestre pour vérifier si le taux de service promis par les formules est réellement obtenu. Il s'appuie sur le jeu public Online Retail (UCI), qui décrit 540 000 lignes de ventes d'un grossiste britannique en ligne de décembre 2010 à décembre 2011.

**Outils** : Python (pandas, numpy, scipy, matplotlib).

## Les données et le classement des articles

Les ventes annulées sont retirées (5 307 lignes, dont deux commandes de plus de 74 000 unités annulées le jour même), de même que les frais de port et les bons cadeaux. Les paramètres sont calculés sur les neuf premiers mois et testés sur le dernier trimestre (septembre à décembre 2011), que le calcul n'a jamais vu.

Sur la période d'apprentissage, 21 % des 3 602 articles font 80 % du chiffre d'affaires, ce qui correspond à la loi de Pareto. Le projet suit ces 753 articles de classe A. Le classement XYZ, fondé sur la régularité de la demande hebdomadaire, révèle une particularité du commerce de gros : seuls 6 articles A ont une demande régulière (classe X), alors que 446 ont une demande erratique (classe Z), car les ventes arrivent par grosses commandes de quelques clients professionnels.

![Pareto](sorties/1_pareto_abc.png)

## Les paramètres de stock

Faute de données de coûts dans le jeu public, le projet retient des hypothèses courantes : un coût d'achat égal à la moitié du prix de vente, 30 £ par commande passée, un coût de possession de 25 % par an et un délai fournisseur de 10 jours ouvrés. Pour chaque article, le script calcule la quantité économique de commande (formule de Wilson), le stock de sécurité pour un service visé de 95 % et le point de commande.

Le stock étant contrôlé chaque soir, il passe un peu sous le point de commande avant que l'on s'en aperçoive. Pour cette raison, la protection doit couvrir le délai plus un jour de revue, soit 11 jours. Une simulation sur une demande théorique normale confirme qu'avec cette règle, la formule donne bien le service visé (98 % obtenus pour 95 % visés), alors qu'elle n'en donne que 84 % si l'on ne protège que le délai.

Pour le sac Jumbo Bag Red Retrospot, la quantité économique ressort à 3 079 unités. La courbe de coût est très plate autour de cet optimum : commander 50 % de plus ne coûte que 8 % de plus par an, ce qui laisse de la souplesse pour arrondir aux palettes ou profiter de remises.

![Quantité économique](sorties/2_quantite_economique.png)

## Le test sur le dernier trimestre

Le dernier trimestre correspond au pic de Noël : la demande journalière des articles A y dépasse de 34 % celle des neuf mois précédents.

![Saisonnalité](sorties/3_saisonnalite.png)

Quatre règles ont été rejouées jour par jour sur ce trimestre, avec des ventes perdues en cas de rupture :

| Règle | Service par cycle | Quantités servies | Stock moyen |
|---|---|---|---|
| Paramètres figés, calculés sur 9 mois | 80,2 % | 90,7 % | 604 k£ |
| Recalcul mensuel sur les 60 derniers jours (loi normale) | 85,8 % | 93,7 % | 618 k£ |
| Recalcul mensuel, quantiles observés au lieu de la loi normale | 86,0 % | 93,9 % | 621 k£ |
| Demande du trimestre connue d'avance (référence) | 95,5 % | 98,8 % | 632 k£ |

Aucune des règles applicables en pratique n'atteint les 95 % promis. Remplacer la loi normale par la distribution réellement observée n'apporte presque rien, ce qui montre que la forme de la demande n'est pas en cause. En revanche, lorsque les paramètres sont calculés avec la demande réelle du trimestre, la même formule donne 95,5 %, exactement le service visé, et ce pour les trois classes X, Y et Z. La formule est donc juste ; ce qui manque, c'est une prévision qui anticipe la hausse de saison, alors que l'historique récent la sous-estime toujours avec un temps de retard.

![Service obtenu](sorties/4_service_obtenu.png)

## Ce que coûte chaque point de service

Relever le service visé sans améliorer la prévision coûte cher. En visant 99 % au lieu de 95 %, le stock moyen passe de 618 k£ à 681 k£ (de 43 à 47 jours de couverture), mais le service obtenu ne monte qu'à 90,6 %. Avec la demande connue d'avance, 632 k£ suffisent pour obtenir 95,5 %. À stock presque égal, le service dépend donc surtout de la qualité de la prévision, car c'est elle qui place le stock sur les bons articles au bon moment. Pour un directeur financier, c'est la mesure de la valeur d'une bonne prévision : moins de capital immobilisé dans le besoin en fonds de roulement pour un meilleur service.

![Frontière service-stock](sorties/5_frontiere_service_stock.png)

Le détail par article (classes, paramètres, service obtenu selon chaque règle) se trouve dans `sorties/parametres_articles_A.csv`.

## Limites

Les coûts et le délai fournisseur sont des hypothèses, car le jeu de données ne contient que les ventes. Les ventes observées sont des ventes réalisées : en cas de rupture réelle chez le grossiste, la demande non servie n'apparaît pas, si bien que la demande vraie est un peu sous-estimée. Le résultat sur la classe X ne porte que sur 6 articles et reste fragile. Enfin, 13 articles A ne se vendent plus du tout au dernier trimestre : leur stock devient dormant, un risque qu'une gestion réelle traiterait par une revue des fins de série.

La suite logique est un modèle de prévision qui intègre la saisonnalité (lissage de Holt-Winters ou régression), dont on mesurera le gain directement avec le simulateur de ce projet.

## Reproduire

```
pip install -r requirements.txt
python analyse.py
```

Le script commence par des contrôles automatiques (exemples chiffrés et simulation sur une demande théorique) et s'arrête si l'un d'eux échoue. Données : Online Retail, UCI Machine Learning Repository, licence CC BY 4.0 ; copie figée dans `donnees/`.
