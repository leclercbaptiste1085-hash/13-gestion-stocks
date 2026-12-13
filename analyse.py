"""Gestion des stocks sur des ventes réelles : ABC-XYZ, quantité économique, stock de sécurité,
point de commande, puis simulation jour par jour pour vérifier le taux de service obtenu.

Données : Online Retail (UCI), ventes d'un grossiste britannique en ligne, déc. 2010 - déc. 2011.
Premier lancement : téléchargement puis copie figée dans donnees/.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm

ICI = Path(__file__).parent
DONNEES, SORTIES = ICI / "donnees", ICI / "sorties"
SORTIES.mkdir(exist_ok=True)
BLEU, VERT, GRIS, ROUGE, ORANGE = "#1F5A8C", "#2E8B57", "#9AA5B1", "firebrick", "#D98C2B"
plt.rcParams.update({"font.family": "Calibri", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/00352/Online%20Retail.xlsx"
FIN_APPRENTISSAGE = "2011-08-31"   # 9 mois pour calibrer, le dernier trimestre (pic de Noël) pour tester

# Hypothèses (le jeu de données ne donne que les ventes) : à ajuster pour un cas réel
TAUX_COUT_ACHAT = 0.50     # coût d'achat = 50 % du prix de vente médian (marge brute de grossiste)
COUT_COMMANDE = 30.0       # £ par commande passée (traitement, transport, réception)
TAUX_POSSESSION = 0.25     # coût de possession annuel, en % de la valeur du stock
DELAI = 10                 # délai fournisseur en jours ouverts (environ deux semaines)
REVUE = 1                  # le stock est contrôlé chaque soir : on protège délai + revue = 11 jours
PROTECTION = DELAI + REVUE
SERVICE_CIBLE = 0.95       # taux de service par cycle visé
FENETRE_GLISSANTE = 60     # jours ouverts utilisés pour le recalcul mensuel
PAS_RECALCUL = 20          # recalcul tous les 20 jours ouverts (environ un mois)


# ---------------------------------------------------------------- formules du manuel (chapitre 3)
def eoq(demande_an, cout_commande, cout_possession_unitaire):
    """Quantité économique de commande (Wilson) : √(2DS/H)."""
    return np.sqrt(2 * demande_an * cout_commande / cout_possession_unitaire)


def stock_securite(sigma_jour, delai, service):
    """z × σ × √L, pour une demande journalière supposée normale et un délai fixe."""
    return norm.ppf(service) * sigma_jour * np.sqrt(delai)


def simuler(demande, s, Q, delai=DELAI):
    """Politique (s, Q) : dès que la position de stock (physique + en commande) passe sous s,
    on commande Q (ou plusieurs Q si un pic l'a fait plonger), livré `delai` jours plus tard.
    Ventes perdues en cas de rupture. Tableaux (jours × articles) ; s et Q par jour ou fixes.

    Renvoie par article : taux de service en quantités (fill rate), taux de service par cycle,
    stock moyen en unités et nombre de commandes.
    """
    T, N = demande.shape
    s = np.broadcast_to(s, (T, N))
    Q = np.broadcast_to(Q, (T, N))
    physique = s[0] + Q[0]                        # on part d'une livraison qui vient d'arriver
    en_commande = np.zeros(N)
    arrivees = np.zeros((T + delai + 1, N))
    servi = np.zeros(N); stock_cumule = np.zeros(N); commandes = np.zeros(N)
    cycles = np.zeros(N); cycles_rupture = np.zeros(N); rupture_en_cours = np.zeros(N, bool)
    for t in range(T):
        arrive = arrivees[t]
        recu = arrive > 0
        physique = physique + arrive
        en_commande -= arrive
        cycles += recu                             # une livraison clôt un cycle
        cycles_rupture += recu & rupture_en_cours
        rupture_en_cours &= ~recu
        vente = np.minimum(physique, demande[t])
        rupture_en_cours |= vente < demande[t]
        servi += vente
        physique = physique - vente
        stock_cumule += physique
        position = physique + en_commande
        manque = position <= s[t]
        if manque.any():
            n = np.maximum(1, np.ceil((s[t] - position + 1e-9) / Q[t]))
            qte = np.where(manque, n * Q[t], 0)
            arrivees[t + delai + 1] += qte         # commandé le soir de t, exposé pendant `delai` jours pleins
            en_commande += qte
            commandes += manque
    return pd.DataFrame({
        "fill_rate": np.divide(servi, demande.sum(0), out=np.full(N, np.nan), where=demande.sum(0) > 0),
        "service_cycle": 1 - cycles_rupture / np.maximum(cycles, 1),
        "stock_moyen": stock_cumule / T,
        "commandes": commandes,
    })


def verifier():
    """Contrôles : exemples chiffrés du manuel et simulation sur une demande normale théorique."""
    assert round(eoq(12_000, 150, 10)) == 600
    assert round(stock_securite(15, 9, 0.95)) == 74          # 1,645 × 15 × 3 = 74,0 (≈ 75 dans le manuel, z arrondi à 1,65)
    # Revue quotidienne : on ne voit le stock passer sous s que le soir, avec un « dépassement ».
    # Protéger seulement le délai (10 j) donne 84 % ; protéger délai + revue (11 j) rend la formule juste.
    rng = np.random.default_rng(0)
    mu, sigma = 50, 15
    d = np.clip(rng.normal(mu, sigma, (20_000, 1)), 0, None)
    s = mu * PROTECTION + stock_securite(sigma, PROTECTION, 0.95)
    r = simuler(d, s, np.array([600.0]))
    assert 0.93 < r.service_cycle[0] < 0.99, r.service_cycle[0]   # la formule tient quand ses hypothèses tiennent
    print(f"Contrôles OK : demande normale simulée, service par cycle obtenu {r.service_cycle[0]:.1%} pour 95 % visé")


# ---------------------------------------------------------------- données
def charger():
    f = DONNEES / "Online Retail.xlsx"
    if not f.exists():
        import requests
        DONNEES.mkdir(exist_ok=True)
        f.write_bytes(requests.get(URL, timeout=300).content)
    df = pd.read_excel(f, dtype={"InvoiceNo": str, "StockCode": str})
    annul = df[df.InvoiceNo.str.startswith("C")]
    cles_annulees = set(zip(annul.CustomerID, annul.StockCode, -annul.Quantity))
    df = df[~df.InvoiceNo.str.startswith("C") & (df.Quantity > 0) & (df.UnitPrice > 0)]
    df = df[df.StockCode.str.match(r"^\d{5}")]                     # retire port, frais, bons cadeaux
    annulee = [k in cles_annulees for k in zip(df.CustomerID, df.StockCode, df.Quantity)]
    print(f"{sum(annulee)} lignes retirées car annulées ensuite (dont deux commandes de plus de 74 000 unités)")
    df = df[~np.array(annulee)].copy()
    df["jour"] = df.InvoiceDate.dt.normalize()
    df["CA"] = df.Quantity * df.UnitPrice
    return df


def main():
    verifier()
    df = charger()
    jours = np.sort(df.jour.unique())                                # jours ouverts (fermé le samedi)
    jours_par_an = len(jours) / ((jours[-1] - jours[0]) / np.timedelta64(365, "D"))
    appr = df[df.jour <= FIN_APPRENTISSAGE]

    # ---- ABC sur le chiffre d'affaires de la période d'apprentissage (pas d'information future)
    art = appr.groupby("StockCode").agg(CA=("CA", "sum"), prix=("UnitPrice", "median"),
                                        designation=("Description", "first")).sort_values("CA", ascending=False)
    art["part_cumulee"] = art.CA.cumsum() / art.CA.sum()
    art["ABC"] = np.select([art.part_cumulee <= 0.80, art.part_cumulee <= 0.95], ["A", "B"], "C")

    # ---- demande journalière (jours ouverts × articles), zéros compris
    demande = df.pivot_table(index="jour", columns="StockCode", values="Quantity", aggfunc="sum")
    demande = demande.reindex(jours).fillna(0)
    d_appr, d_test = demande.loc[:FIN_APPRENTISSAGE], demande.loc[FIN_APPRENTISSAGE:].iloc[1:]

    # ---- XYZ : coefficient de variation de la demande hebdomadaire
    hebdo = d_appr.groupby(pd.Index(d_appr.index).to_period("W")).sum()
    cv = hebdo.std() / hebdo.mean()
    art["CV"] = cv.reindex(art.index)
    art["XYZ"] = np.select([art.CV <= 0.5, art.CV <= 1.0], ["X", "Y"], "Z")

    # ---- paramètres de stock des articles A
    A = art[(art.ABC == "A") & (d_appr[art.index].gt(0).sum() >= 20).values].copy()
    mu, sigma = d_appr[A.index].mean(), d_appr[A.index].std()
    A["demande_jour"], A["ecart_type_jour"] = mu.values, sigma.values
    A["cout_unitaire"] = TAUX_COUT_ACHAT * A.prix
    A["demande_an"] = A.demande_jour * jours_par_an
    A["EOQ"] = np.maximum(1, eoq(A.demande_an, COUT_COMMANDE, TAUX_POSSESSION * A.cout_unitaire)).round()
    A["stock_securite"] = stock_securite(A.ecart_type_jour, PROTECTION, SERVICE_CIBLE)
    A["point_commande"] = A.demande_jour * PROTECTION + A.stock_securite
    print(f"\n{len(art)} articles vendus sur 9 mois ; {len(A)} articles A suivis "
          f"({A.CA.sum() / art.CA.sum():.0%} du chiffre d'affaires)")
    print(A.groupby("XYZ").size().rename("articles A par classe XYZ").to_string())

    # ---- 1. Pareto
    fig, ax = plt.subplots(figsize=(7, 4))
    x = np.arange(1, len(art) + 1) / len(art)
    ax.plot(x, art.part_cumulee, color=BLEU)
    for seuil, lab in ((0.80, "A"), (0.95, "B")):
        k = (art.part_cumulee <= seuil).mean()
        ax.axvline(k, color=GRIS, ls=":"); ax.text(k, 0.05, f" fin {lab} : {k:.0%} des articles", color=GRIS)
    ax.set(xlabel="Part des articles (classés par chiffre d'affaires)", ylabel="Part cumulée du chiffre d'affaires",
           title="Analyse ABC : peu d'articles font l'essentiel des ventes")
    ax.xaxis.set_major_formatter("{x:.0%}"); ax.yaxis.set_major_formatter("{x:.0%}")
    fig.tight_layout(); fig.savefig(SORTIES / "1_pareto_abc.png", dpi=150); plt.close(fig)

    # ---- 2. Courbe de coût autour de la quantité économique, pour le premier article A de classe X
    ex = A[A.XYZ == "X"].iloc[0]
    q = np.linspace(ex.EOQ * 0.2, ex.EOQ * 3, 200)
    c_cmd = ex.demande_an / q * COUT_COMMANDE
    c_pos = q / 2 * TAUX_POSSESSION * ex.cout_unitaire
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(q, c_cmd, color=ORANGE, label="coût de passation"); ax.plot(q, c_pos, color=VERT, label="coût de possession")
    ax.plot(q, c_cmd + c_pos, color=BLEU, lw=2, label="coût total")
    ax.axvline(ex.EOQ, color=GRIS, ls=":")
    total = lambda qq: ex.demande_an / qq * COUT_COMMANDE + qq / 2 * TAUX_POSSESSION * ex.cout_unitaire
    ecart = total(1.5 * ex.EOQ) / total(ex.EOQ) - 1
    ax.set(xlabel="Quantité commandée", ylabel="£ par an", ylim=(0, None),
           title=f"{ex.designation.title()} : EOQ = {ex.EOQ:.0f} unités ; commander 50 % de plus ne coûte que {ecart:.0%} de plus")
    ax.title.set_fontsize(9); ax.legend()
    fig.tight_layout(); fig.savefig(SORTIES / "2_quantite_economique.png", dpi=150); plt.close(fig)

    # ---- 3. Saisonnalité : demande hebdomadaire totale des articles A
    sem = demande[A.index].groupby(pd.Index(demande.index).to_period("W")).sum().sum(axis=1)
    sem = sem.iloc[1:-1]                                            # semaines incomplètes
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.plot(sem.index.to_timestamp(), sem.values, color=BLEU)
    ax.axvline(pd.Timestamp(FIN_APPRENTISSAGE), color=ROUGE, ls="--")
    ax.text(pd.Timestamp(FIN_APPRENTISSAGE), sem.max() * 0.95, "  test (T4)", color=ROUGE)
    ax.text(sem.index[2].to_timestamp(), sem.max() * 0.95, "apprentissage (9 mois)", color=GRIS)
    ax.set(ylabel="Unités par semaine", title="Demande des articles A : le dernier trimestre dépasse tout l'historique")
    fig.tight_layout(); fig.savefig(SORTIES / "3_saisonnalite.png", dpi=150); plt.close(fig)
    hausse = d_test[A.index].sum(axis=1).mean() / d_appr[A.index].sum(axis=1).mean() - 1
    print(f"Demande journalière des articles A au T4 : {hausse:+.0%} par rapport aux 9 mois d'apprentissage")

    # ---- 4. Test sur le T4 : trois règles comparées
    #   a) paramètres figés, calculés une fois sur les 9 mois (loi normale)
    #   b) recalcul mensuel sur les 60 derniers jours ouverts (loi normale)
    #   c) recalcul mensuel, mais point de commande = quantile observé de la demande sur 11 jours
    #   d) référence impossible en pratique : paramètres calculés sur la demande réelle du T4
    Dt = d_test[A.index].to_numpy()
    cout = A.cout_unitaire.to_numpy()
    historique = demande[A.index]
    debut = historique.index.get_loc(d_test.index[0])

    def regle_glissante(methode, service):
        s_gl, Q_gl = np.zeros_like(Dt, dtype=float), np.zeros_like(Dt, dtype=float)
        for t in range(len(Dt)):
            if t % PAS_RECALCUL == 0:
                fen = historique.iloc[debut + t - FENETRE_GLISSANTE: debut + t]
                m = fen.mean().to_numpy()
                if methode == "normale":
                    s_cur = m * PROTECTION + stock_securite(fen.std().to_numpy(), PROTECTION, service)
                else:                                        # demande cumulée sur 11 jours, toutes les fenêtres
                    cumuls = fen.rolling(PROTECTION).sum().dropna()
                    s_cur = cumuls.quantile(service).to_numpy()
                Q_cur = np.maximum(1, eoq(m * jours_par_an, COUT_COMMANDE, TAUX_POSSESSION * cout)).round()
            s_gl[t], Q_gl[t] = s_cur, Q_cur
        return simuler(Dt, s_gl, Q_gl)

    vendus = Dt.sum(0)
    def bilan(r):
        return {"service par cycle (moyenne des articles)": r.service_cycle.mean(),
                "fill rate (quantités servies / demandées)": (r.fill_rate.fillna(1) * vendus).sum() / vendus.sum(),
                "stock moyen (k£, au coût)": (r.stock_moyen.to_numpy() * cout).sum() / 1e3,
                "commandes passées": r.commandes.sum()}

    regles = {"figés (9 mois)": simuler(Dt, A.point_commande.to_numpy(), A.EOQ.to_numpy()),
              "recalcul mensuel, loi normale": regle_glissante("normale", SERVICE_CIBLE),
              "recalcul mensuel, quantile observé": regle_glissante("empirique", SERVICE_CIBLE),
              "demande du T4 connue d'avance": simuler(
                  Dt, Dt.mean(0) * PROTECTION + stock_securite(Dt.std(0, ddof=1), PROTECTION, SERVICE_CIBLE),
                  A.EOQ.to_numpy())}
    resume = pd.DataFrame({nom: bilan(r) for nom, r in regles.items()})
    print("\nTest sur le T4 2011 (service visé 95 %) :\n" + resume.round(3).to_string())
    for (nom, r), code in zip(regles.items(), ("fige", "normale", "quantile", "connue")):
        A[f"service_cycle_{code}"] = r.service_cycle.to_numpy()
        A[f"fill_rate_{code}"] = r.fill_rate.to_numpy()
    sc = ["service_cycle_fige", "service_cycle_normale", "service_cycle_quantile", "service_cycle_connue"]
    par_classe = A.groupby("XYZ")[sc].mean()
    print("\nService par cycle moyen, par classe XYZ :\n" + par_classe.round(3).to_string())
    arretes = int((vendus == 0).sum())
    print(f"{arretes} articles A ne se vendent plus du tout au T4 : leur stock dort")

    fig, ax = plt.subplots(figsize=(7, 4))
    xx = np.arange(len(par_classe))
    trace = {"service_cycle_fige": (GRIS, "paramètres figés (9 mois)"),
             "service_cycle_normale": (BLEU, "recalcul mensuel (60 derniers jours)"),
             "service_cycle_connue": (VERT, "demande du T4 connue d'avance (référence)")}
    for k, (col, (coul, lab)) in enumerate(trace.items()):
        ax.bar(xx + (k - 1) * 0.27, par_classe[col], 0.27, color=coul, label=lab)
    ax.axhline(SERVICE_CIBLE, color=ROUGE, ls="--", label="service visé : 95 %")
    for i, c in enumerate(par_classe.index):
        ax.text(i, 0.03, f"{(A.XYZ == c).sum()} art.", ha="center", color="white", fontsize=9)
    ax.set_xticks(xx, [f"Classe {c}" for c in par_classe.index])
    ax.set(ylabel="Service par cycle obtenu au T4", ylim=(0, 1.32),
           title="La formule tient sa promesse quand la demande est connue ; c'est la prévision qui manque")
    ax.set_yticks(np.arange(0, 1.01, 0.2)); ax.yaxis.set_major_formatter("{x:.0%}")
    ax.legend(loc="upper center", fontsize=8, ncol=2, frameon=False)
    fig.tight_layout(); fig.savefig(SORTIES / "4_service_obtenu.png", dpi=150); plt.close(fig)

    # ---- 5. Frontière service-stock : ce que coûte chaque point de service
    niveaux = [0.80, 0.85, 0.90, 0.95, 0.98, 0.99]
    front = []
    for methode in ("normale",):
        for niv in niveaux:
            b = bilan(regle_glissante(methode, niv))
            front.append((methode, niv, b["fill rate (quantités servies / demandées)"],
                          b["service par cycle (moyenne des articles)"], b["stock moyen (k£, au coût)"]))
    front = pd.DataFrame(front, columns=["methode", "service_vise", "fill_rate", "service_cycle", "stock_k£"])
    print("\nFrontière service-stock (T4, recalcul mensuel) :\n" + front.round(3).to_string(index=False))
    fig, ax = plt.subplots(figsize=(7, 4))
    for methode, coul, lab in (("normale", BLEU, "recalcul mensuel"),):
        f = front[front.methode == methode]
        ax.plot(f["stock_k£"], f.service_cycle, "o-", color=coul, label=lab)
        for _, r in f.iterrows():
            ax.annotate(f"{r.service_vise:.0%}", (r["stock_k£"], r.service_cycle), textcoords="offset points",
                        xytext=(0, 7), ha="center", fontsize=8, color=coul)
    ref = bilan(regles["demande du T4 connue d'avance"])
    ax.plot(ref["stock moyen (k£, au coût)"], ref["service par cycle (moyenne des articles)"], "*", ms=14, color=VERT,
            label="cible 95 % avec la demande du T4 connue d'avance")
    ax.set(xlabel="Valeur du stock moyen (k£, au coût d'achat)", ylabel="Service par cycle obtenu au T4",
           title="Viser plus haut coûte du stock sans rattraper l'erreur de prévision (étiquettes : service visé)")
    ax.title.set_fontsize(9)
    ax.yaxis.set_major_formatter("{x:.0%}"); ax.legend(loc="lower right")
    fig.tight_layout(); fig.savefig(SORTIES / "5_frontiere_service_stock.png", dpi=150); plt.close(fig)

    # ---- sorties chiffrées
    cols = ["designation", "ABC", "XYZ", "CV", "prix", "cout_unitaire", "demande_jour", "ecart_type_jour",
            "EOQ", "stock_securite", "point_commande"] + sc + ["fill_rate_fige", "fill_rate_normale", "fill_rate_quantile", "fill_rate_connue"]
    A[cols].round(3).to_csv(SORTIES / "parametres_articles_A.csv", encoding="utf-8-sig")
    front.round(4).to_csv(SORTIES / "frontiere_service_stock.csv", index=False)
    resume.round(4).to_csv(SORTIES / "resume_test_T4.csv", encoding="utf-8-sig")


if __name__ == "__main__":
    main()
