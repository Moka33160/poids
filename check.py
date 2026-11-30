"""Vérificateur automatique du projet Boids.

Usage (dans le dossier du projet, à côté de boids.py) :
    python check.py              # vérifie ./boids.py
    python check.py chemin/      # vérifie chemin/boids.py

Interface attendue dans boids.py (voir le squelette fourni) :
    PARAMS                         dict des paramètres (clés du squelette)
    Bird(x, y, vx, vy)             attributs x, y, vx, vy
    step(birds, params, predator=None)
        mise à jour SYNCHRONE des vitesses puis des positions de tous les oiseaux ;
        le prédateur (un Bird) ne subit que la règle des bords.

Chaque règle est testée isolément en mettant à 0 les coefficients des autres :
votre step doit donc lire ses coefficients dans `params`, pas dans des constantes.
Barème indicatif : 20 points (partie « fonctionnement » de la grille du projet).
"""
import copy
import importlib.util
import math
import random
import sys
import time
import traceback
from pathlib import Path


def charger(dossier):
    chemin = Path(dossier) / "boids.py"
    if not chemin.exists():
        sys.exit(f"Fichier introuvable : {chemin}")
    sys.path.insert(0, str(chemin.parent))
    spec = importlib.util.spec_from_file_location("boids_etudiant", chemin)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def norme(vx, vy):
    return math.hypot(vx, vy)


def polarisation(birds):
    sx = sum(b.vx / norme(b.vx, b.vy) for b in birds)
    sy = sum(b.vy / norme(b.vx, b.vy) for b in birds)
    return math.hypot(sx, sy) / len(birds)


class Verif:
    def __init__(self, m):
        self.m = m
        self.P = m.PARAMS
        self.resultats = []

    def p(self, **changes):
        """Paramètres de base où l'on isole une règle (les autres coefficients à 0)."""
        q = copy.deepcopy(self.P)
        q.update(centering_factor=0.0, avoid_factor=0.0, matching_factor=0.0,
                 turnfactor=0.0, predator_factor=0.0, min_speed=0.0, max_speed=1e9)
        q.update(changes)
        return q

    def centre(self):
        return self.P["largeur"] / 2, self.P["hauteur"] / 2

    def B(self, x, y, vx, vy):
        return self.m.Bird(x, y, vx, vy)

    # ------------------------------------------------------------------ tests
    def t_interface(self):
        cles = {"largeur", "hauteur", "marge", "turnfactor", "visual_range", "protected_range",
                "centering_factor", "avoid_factor", "matching_factor", "min_speed",
                "max_speed", "predator_range", "predator_factor"}
        manque = cles - set(self.P)
        assert not manque, f"clés absentes de PARAMS : {sorted(manque)}"
        b = self.B(1, 2, 3, 4)
        assert (b.x, b.y, b.vx, b.vy) == (1, 2, 3, 4), "Bird(x, y, vx, vy) mal initialisé"
        self.m.step([b], self.p())
        assert (b.x, b.y) == (4, 6), "un oiseau seul sans règle doit avancer de sa vitesse"

    def t_seul(self):
        cx, cy = self.centre()
        b = self.B(cx, cy, 4, 1)
        self.m.step([b], copy.deepcopy(self.P))
        assert abs(b.vx - 4) < 1e-9 and abs(b.vy - 1) < 1e-9, \
            "un oiseau seul, loin des bords, à vitesse autorisée, doit garder sa vitesse"

    def t_synchrone(self):
        rng = random.Random(1)
        cx, cy = self.centre()
        base = [(cx + rng.uniform(-30, 30), cy + rng.uniform(-30, 30),
                 rng.uniform(-3, 3), rng.uniform(-3, 3)) for _ in range(20)]
        a = [self.B(*t) for t in base]
        ordre = list(range(20))
        rng.shuffle(ordre)
        b = [self.B(*base[k]) for k in ordre]
        P = copy.deepcopy(self.P)
        self.m.step(a, P)
        self.m.step(b, P)
        assert any(abs(o.vx - t[2]) > 1e-9 or abs(o.vy - t[3]) > 1e-9 for o, t in zip(a, base)), \
            "aucune vitesse n'a changé : les règles d'interaction ne sont pas encore codées"
        for k, j in enumerate(ordre):
            assert abs(a[j].x - b[k].x) < 1e-9 and abs(a[j].vy - b[k].vy) < 1e-9, \
                "le résultat dépend de l'ordre de la liste : la mise à jour n'est pas synchrone"

    def t_separation(self):
        cx, cy = self.centre()
        q = self.p(avoid_factor=0.05)
        a, b = self.B(cx, cy, 1, 0), self.B(cx + 4, cy, 1, 0)
        self.m.step([a, b], q)
        assert a.vx < 1 and b.vx > 1, "deux oiseaux trop proches doivent s'écarter"
        far1, far2 = self.B(cx, cy, 1, 0), self.B(cx + 30, cy, 1, 0)
        self.m.step([far1, far2], q)
        assert far1.vx == 1 and far2.vx == 1, "la séparation ne doit agir que dans la portée protégée"

    def t_alignement(self):
        cx, cy = self.centre()
        q = self.p(matching_factor=0.1)
        b = self.B(cx, cy, 2, 0)
        voisins = [self.B(cx + 20, cy, 0, 2), self.B(cx - 20, cy, 0, 2), self.B(cx, cy + 20, 0, 2)]
        self.m.step([b] + voisins, q)
        assert abs(b.vx - 1.8) < 1e-6 and abs(b.vy - 0.2) < 1e-6, \
            f"alignement : vitesse attendue (1.8, 0.2), obtenue ({b.vx:.3f}, {b.vy:.3f})"
        loin = self.B(cx, cy, 2, 0)
        self.m.step([loin, self.B(cx + 100, cy, 0, 2)], q)
        assert loin.vy == 0, "l'alignement ne doit agir que dans la portée visuelle"

    def t_cohesion(self):
        cx, cy = self.centre()
        q = self.p(centering_factor=0.01)
        b = self.B(cx, cy, 0, 0.0001)
        groupe = [self.B(cx + 20, cy + 10, 0, 0), self.B(cx + 20, cy - 10, 0, 0)]
        self.m.step([b] + groupe, q)
        assert abs(b.vx - 0.2) < 1e-6, f"cohésion : vx attendu 0.2, obtenu {b.vx:.4f}"

    def t_vitesse(self):
        q = copy.deepcopy(self.P)
        cx, cy = self.centre()
        rapide, lent = self.B(cx, cy, 30, 40), self.B(cx + 200, cy, 0.3, 0.4)
        self.m.step([rapide], q)
        self.m.step([lent], q)
        for b, cible in ((rapide, q["max_speed"]), (lent, q["min_speed"])):
            v = norme(b.vx, b.vy)
            assert abs(v - cible) < 1e-6, f"vitesse {v:.3f} au lieu de {cible}"
            assert abs(b.vx / v - 0.6) < 1e-6, "la direction de la vitesse doit être conservée"

    def t_bords(self):
        q = copy.deepcopy(self.P)
        W, H = q["largeur"], q["hauteur"]
        b = self.B(W - 5, H / 2, q["max_speed"], 1)   # vy ≠ 0 : voir le sujet
        xs, demi_tour = [b.x], False
        for _ in range(400):
            self.m.step([b], q)
            assert abs(b.x - xs[-1]) <= q["max_speed"] + 1e-6, \
                "l'oiseau saute d'un bord à l'autre : il doit tourner, pas réapparaître"
            xs.append(b.x)
            demi_tour |= b.vx < 0
        assert demi_tour and max(xs) < W + 150 and min(xs) > -150, \
            "l'oiseau doit faire demi-tour près des bords"

    def t_predateur(self):
        cx, cy = self.centre()
        q = self.p(predator_factor=0.5)
        b = self.B(cx, cy, 0, 1)
        pred = self.B(cx - 30, cy, 1, 0)
        self.m.step([b], q, pred)
        assert b.vx > 0.3, "un oiseau proche du prédateur doit s'en éloigner"
        b2 = self.B(cx, cy, 0, 1)
        self.m.step([b2], q, self.B(cx - 300, cy, 1, 0))
        assert abs(b2.vx) < 1e-9, "le prédateur ne doit agir qu'à moins de predator_range"
        x0 = pred.x
        self.m.step([self.B(cx, cy, 0, 1)], q, pred)
        assert pred.x != x0, "le prédateur doit se déplacer"

    def t_emergence(self):
        """100 oiseaux, 5 graines, 800 étapes : polarisation moyenne des 100 dernières.
        Référence : environ 0,45 à l'étape 800 (régime encore transitoire : la valeur stable, vers 0,8, n'est atteinte qu'après 2 500 étapes) ; 0,1 sans alignement."""
        P = copy.deepcopy(self.P)
        pols = []
        for graine in range(5):
            rng = random.Random(graine)
            birds = []
            for _ in range(100):
                a = rng.uniform(0, 2 * math.pi)
                v = rng.uniform(P["min_speed"], P["max_speed"])
                birds.append(self.B(rng.uniform(0, P["largeur"]), rng.uniform(0, P["hauteur"]),
                                    v * math.cos(a), v * math.sin(a)))
            hist = []
            for _ in range(800):
                self.m.step(birds, P)
                hist.append(polarisation(birds))
            pols.append(sum(hist[-100:]) / 100)
        moy = sum(pols) / len(pols)
        assert moy > 0.2, f"polarisation finale moyenne {moy:.2f} < 0.2 : la nuée ne s'organise pas"
        return f"polarisation finale moyenne {moy:.2f}"

    def t_performance(self):
        rng = random.Random(0)
        P = copy.deepcopy(self.P)
        birds = [self.B(rng.uniform(0, P["largeur"]), rng.uniform(0, P["hauteur"]), 3, 1)
                 for _ in range(150)]
        t = time.perf_counter()
        for _ in range(100):
            self.m.step(birds, P)
        d = time.perf_counter() - t
        assert d < 20, f"{d:.1f} s pour 100 étapes de 150 oiseaux (limite 20 s)"
        return f"{d:.2f} s pour 100 étapes de 150 oiseaux"

    TESTS = [("Interface du module", "t_interface", 2),
             ("Oiseau seul inchangé", "t_seul", 1),
             ("Mise à jour synchrone", "t_synchrone", 2),
             ("Séparation", "t_separation", 2),
             ("Alignement", "t_alignement", 2),
             ("Cohésion", "t_cohesion", 2),
             ("Bornes de vitesse", "t_vitesse", 2),
             ("Demi-tour aux bords", "t_bords", 2),
             ("Prédateur", "t_predateur", 2),
             ("Émergence (polarisation)", "t_emergence", 2),
             ("Performance", "t_performance", 1)]

    def lancer(self):
        total = obtenu = 0
        for nom, meth, pts in self.TESTS:
            total += pts
            try:
                info = getattr(self, meth)()
                obtenu += pts
                print(f"[OK]    {nom:<28} {pts}/{pts}" + (f"   ({info})" if info else ""))
            except AssertionError as e:
                print(f"[ÉCHEC] {nom:<28} 0/{pts}   {e}")
            except Exception:
                print(f"[ERREUR]{nom:<28} 0/{pts}")
                print("        " + traceback.format_exc().strip().replace("\n", "\n        "))
        print(f"\nTotal : {obtenu}/{total}")
        return obtenu, total


if __name__ == "__main__":
    dossier = sys.argv[1] if len(sys.argv) > 1 else "."
    Verif(charger(dossier)).lancer()
