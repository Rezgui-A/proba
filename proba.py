# -*- coding: utf-8 -*-
"""
Simulation de l'arrêt du tabac avec une chaîne de Markov.
Code simple, fait pour un projet.
"""

import numpy as np
import matplotlib.pyplot as plt

# ------------------------------------------------------------
# 1. Paramètres du modèle
# ------------------------------------------------------------

# États : 0 = Fumeur, 1 = Sevré, 2 = Rechute
P = np.array([
    [0.70, 0.20, 0.10],   # depuis Fumeur
    [0.15, 0.80, 0.05],   # depuis Sevré
    [0.60, 0.30, 0.10]    # depuis Rechute
])

N_sim = 10000      # nombre de personnes simulées
T = 24             # 24 mois
start = 0          # tout le monde commence fumeur

# ------------------------------------------------------------
# 2. Fonctions utiles
# ------------------------------------------------------------

def une_trajectoire(P, T, debut):
    """Simule une seule personne sur T mois"""
    traj = [debut]
    for _ in range(T):
        etat = traj[-1]
        prochain = np.random.choice([0,1,2], p=P[etat])
        traj.append(prochain)
    return traj

def plusieurs_traj(P, N, T, debut):
    """Simule N personnes"""
    toutes = []
    for i in range(N):
        toutes.append(une_trajectoire(P, T, debut))
    return np.array(toutes)

def proportions(trajectoires, etat_cible=1):
    """Calcule pour chaque mois la proportion de personnes dans l'état cible
       et l'intervalle de confiance (TCL)"""
    N, Tp1 = trajectoires.shape
    prop = []
    inf = []
    sup = []
    for mois in range(Tp1):
        nb = np.sum(trajectoires[:, mois] == etat_cible)
        p = nb / N
        prop.append(p)
        # intervalle de confiance 95%
        if 0 < p < 1:
            sigma = np.sqrt(p*(1-p)/N)
            ic_inf = p - 1.96*sigma
            ic_sup = p + 1.96*sigma
        else:
            ic_inf = p
            ic_sup = p
        inf.append(ic_inf)
        sup.append(ic_sup)
    return np.array(prop), np.array(inf), np.array(sup)

# ------------------------------------------------------------
# 3. Simulation SANS interférence
# ------------------------------------------------------------
print("Simulation sans interférence...")
traj_sans = plusieurs_traj(P, N_sim, T, start)
p_sans, inf_sans, sup_sans = proportions(traj_sans, etat_cible=1)

# ------------------------------------------------------------
# 4. Simulation AVEC interférence (modulation de p_FS)
# ------------------------------------------------------------
def matrice_avec_interf(alpha=0.5):
    """Crée une matrice modifiée pour un mois donné.
       La probabilité F->S est multipliée par (1 - alpha*xi) avec xi ~ U(0,1)"""
    xi = np.random.uniform(0, 1)
    facteur = max(0, 1 - alpha * xi)   # on ne descend pas sous 0
    P_new = P.copy()
    p_FS_orig = P[0, 1]
    p_FS_nouveau = p_FS_orig * facteur
    # on enlève la différence aux deux autres colonnes (proportionnellement)
    delta = p_FS_orig - p_FS_nouveau
    p_F = P[0, 0]
    p_R = P[0, 2]
    total = p_F + p_R
    if total > 0:
        P_new[0, 0] = p_F + delta * (p_F / total)
        P_new[0, 2] = p_R + delta * (p_R / total)
        P_new[0, 1] = p_FS_nouveau
    # on renormalise pour être sûr
    P_new[0, :] = P_new[0, :] / P_new[0, :].sum()
    return P_new

def plusieurs_traj_interf(N, T, debut, alpha=0.5):
    """Simulation avec interférence : à chaque mois, la matrice change"""
    toutes = []
    for i in range(N):
        traj = [debut]
        for _ in range(T):
            P_courant = matrice_avec_interf(alpha)
            etat = traj[-1]
            prochain = np.random.choice([0,1,2], p=P_courant[etat])
            traj.append(prochain)
        toutes.append(traj)
    return np.array(toutes)

print("Simulation avec interférence (stress aléatoire)...")
traj_avec = plusieurs_traj_interf(N_sim, T, start, alpha=0.5)
p_avec, inf_avec, sup_avec = proportions(traj_avec, etat_cible=1)

# ------------------------------------------------------------
# 5. Affichage des résultats
# ------------------------------------------------------------
mois = np.arange(T+1)

plt.figure(figsize=(10,5))
plt.plot(mois, p_sans, 'b-', label='Sans interférence')
plt.fill_between(mois, inf_sans, sup_sans, color='blue', alpha=0.2)
plt.plot(mois, p_avec, 'r-', label='Avec interférence')
plt.fill_between(mois, inf_avec, sup_avec, color='red', alpha=0.2)
plt.xlabel('Mois')
plt.ylabel('Probabilité d\'être sevré')
plt.title('Chance d\'arrêter de fumer (chaîne de Markov)')
plt.legend()
plt.grid(True)
plt.show()

# Résultats à 12 mois (indice 12)
print("\n--- Résultats à 12 mois ---")
print(f"Sans interférence : proba = {p_sans[12]:.4f}  IC95% = [{inf_sans[12]:.4f}, {sup_sans[12]:.4f}]")
print(f"Avec interférence : proba = {p_avec[12]:.4f}  IC95% = [{inf_avec[12]:.4f}, {sup_avec[12]:.4f}]")

# Vérification rapide du TCL : on refait pour différentes tailles d'échantillon
print("\n--- Validation TCL (largeur de l'IC) ---")
for N_test in [100, 500, 1000, 5000]:
    traj_test = plusieurs_traj(P, N_test, T, start)
    p_test, _, sup_test = proportions(traj_test, etat_cible=1)
    largeur = (sup_test[12] - p_test[12]) * 2
    print(f"N = {N_test:5d} -> largeur IC à 12 mois = {largeur:.4f}")