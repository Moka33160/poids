"""Projet Boids — séance 2.

Simulation des oiseaux : séparation, alignement, cohésion, gestion des bords,
limitation de vitesse, polarisation, dispersion, groupes et prédateurs.
"""

import math
import random
from collections import deque

PARAMS = {
    "largeur": 640, "hauteur": 480, "marge": 100, "turnfactor": 0.2,
    "visual_range": 40, "protected_range": 8,
    "centering_factor": 0.0005, "avoid_factor": 0.05, "matching_factor": 0.05,
    "min_speed": 3, "max_speed": 6,
    "predator_range": 100, "predator_factor": 0.05,
    "predator_count": 3, "predator_min_speed": 1.5,
    "predator_max_speed": 3, "predator_randomness": 0.3,
    "show_predator_range": True,
}

class Predator:
    def __init__(self, x, y):
        self.x = x
        self.y = y

        a = random.uniform(0, 2 * math.pi)
        self.vx = 2 * math.cos(a)
        self.vy = 2 * math.sin(a)

    @classmethod
    def aleatoire(cls, params=PARAMS):
        return cls(random.uniform(0, params["largeur"]),
                   random.uniform(0, params["hauteur"]))

class Bird:
    def __init__(self, x, y, vx, vy):
        self.x, self.y, self.vx, self.vy = float(x), float(y), float(vx), float(vy)

    @classmethod
    def aleatoire(cls, p=PARAMS, rng=random):
        a = rng.uniform(0, 2 * math.pi)
        v = rng.uniform(p["min_speed"], p["max_speed"])
        return cls(rng.uniform(0, p["largeur"]), rng.uniform(0, p["hauteur"]),
                   v * math.cos(a), v * math.sin(a))


def deplacer_predateur(predator, params=PARAMS):

    # Variation aléatoire progressive de la direction
    variation = params["predator_randomness"]
    predator.vx += random.uniform(-variation, variation)
    predator.vy += random.uniform(-variation, variation)

    # Garder le prédateur en mouvement, sans accélération illimitée
    vitesse = math.hypot(predator.vx, predator.vy)
    if vitesse == 0:
        a = random.uniform(0, 2 * math.pi)
        predator.vx, predator.vy = math.cos(a), math.sin(a)
        vitesse = 1
    cible = max(params["predator_min_speed"],
                min(vitesse, params["predator_max_speed"]))
    predator.vx *= cible / vitesse
    predator.vy *= cible / vitesse

    # Déplacement
    predator.x += predator.vx
    predator.y += predator.vy

    # Rebond sur les bords
    if predator.x < 0:
        predator.x = 0
        predator.vx = abs(predator.vx)

    elif predator.x > params["largeur"]:
        predator.x = params["largeur"]
        predator.vx = -abs(predator.vx)

    if predator.y < 0:
        predator.y = 0
        predator.vy = abs(predator.vy)

    elif predator.y > params["hauteur"]:
        predator.y = params["hauteur"]
        predator.vy = -abs(predator.vy)


def force_fuite(x, y, predator, params=PARAMS):
    """Retourne la force de fuite et indique si le prédateur est détecté."""
    dx = x - predator.x
    dy = y - predator.y
    distance = math.hypot(dx, dy)
    rayon = params["predator_range"]
    if distance >= rayon:
        return 0.0, 0.0, False

    # La force pointe à l'opposé du prédateur et augmente à proximité.
    if distance == 0:
        a = random.uniform(0, 2 * math.pi)
        ux, uy = math.cos(a), math.sin(a)
    else:
        ux, uy = dx / distance, dy / distance
    force = params["predator_factor"] * (rayon - distance / 2)
    return ux * force, uy * force, True


def eviter_predateur(oiseau, predator, params=PARAMS):
    if predator is not None:
        fx, fy, _ = force_fuite(oiseau.x, oiseau.y, predator, params)
        oiseau.vx += fx
        oiseau.vy += fy


def step(birds, params=PARAMS, predator=None, *, predators=None):
    # Compatibilité avec l'ancien appel step(birds, params, predator).
    if predators is None:
        predators = () if predator is None else (
            (predator,) if isinstance(predator, Predator) else tuple(predator)
        )
    else:
        predators = tuple(predators)

    # État initial pour une mise à jour synchrone
    copies = [
        (b.x, b.y, b.vx, b.vy)
        for b in birds
    ]

    nouvelles_vitesses = []

    for i, (x, y, vx, vy) in enumerate(copies):

        sepx = sepy = 0
        somme_x = somme_y = 0
        somme_vx = somme_vy = 0
        n = 0

        # Une seule recherche de voisins
        for j, (ox, oy, ovx, ovy) in enumerate(copies):
            if i == j:
                continue

            dx = x - ox
            dy = y - oy
            d2 = dx**2 + dy**2

            if d2 < params["protected_range"]**2:
                sepx += dx
                sepy += dy

            elif d2 < params["visual_range"]**2:
                somme_x += ox
                somme_y += oy
                somme_vx += ovx
                somme_vy += ovy
                n += 1

        # Séparation
        nvx = vx + sepx * params["avoid_factor"]
        nvy = vy + sepy * params["avoid_factor"]

        # Détection des prédateurs : les forces de fuite se cumulent.
        danger = False
        for predateur in predators:
            fx, fy, detecte = force_fuite(x, y, predateur, params)
            if detecte:
                danger = True
                nvx += fx
                nvy += fy

        # En présence d'un danger, la fuite et la séparation sont prioritaires.
        # La cohésion et l'alignement reprennent dès que le danger disparaît.
        # Cohésion et alignement
        if n > 0 and not danger:
            nvx += (
                (somme_x / n - x) * params["centering_factor"]
                + (somme_vx / n - vx) * params["matching_factor"]
            )
            nvy += (
                (somme_y / n - y) * params["centering_factor"]
                + (somme_vy / n - vy) * params["matching_factor"]
            )

        # Gestion des bords
        if x < params["marge"]:
            nvx += params["turnfactor"]
        elif x > params["largeur"] - params["marge"]:
            nvx -= params["turnfactor"]

        if y < params["marge"]:
            nvy += params["turnfactor"]
        elif y > params["hauteur"] - params["marge"]:
            nvy -= params["turnfactor"]

        # Limitation de vitesse
        vitesse = math.hypot(nvx, nvy)

        if vitesse > params["max_speed"]:
            facteur = params["max_speed"] / vitesse
            nvx *= facteur
            nvy *= facteur

        elif 0 < vitesse < params["min_speed"]:
            facteur = params["min_speed"] / vitesse
            nvx *= facteur
            nvy *= facteur

        nouvelles_vitesses.append((nvx, nvy))

    # Appliquer simultanément les nouvelles vitesses
    for b, (vx, vy) in zip(birds, nouvelles_vitesses):
        b.vx = vx
        b.vy = vy
        b.x += vx
        b.y += vy

        # Empêcher les oiseaux en fuite de quitter la fenêtre.
        if b.x < 0 or b.x > params["largeur"]:
            b.x = max(0, min(b.x, params["largeur"]))
            b.vx = -b.vx
        if b.y < 0 or b.y > params["hauteur"]:
            b.y = max(0, min(b.y, params["hauteur"]))
            b.vy = -b.vy

    # Déplacement aléatoire de chaque prédateur à chaque image.
    for predateur in predators:
        deplacer_predateur(predateur, params)


def voisins_proteges(oiseau, oiseaux, params):
    voisins = []
    rayon = params["protected_range"]
    for autre in oiseaux:
        if autre is oiseau:
            continue
        dx = oiseau.x - autre.x
        dy = oiseau.y - autre.y
        distance_carre = dx**2 + dy**2
        if distance_carre < rayon**2:
            voisins.append(autre)
    return voisins


def voisin_portee_visuelle(oiseau, oiseaux, params):
    voisins = []
    rayon = params["visual_range"]
    for autre in oiseaux:
        if autre is oiseau:
            continue
        dx = oiseau.x - autre.x
        dy = oiseau.y - autre.y
        distance_carre = dx**2 + dy**2
        if params["protected_range"]**2 <= distance_carre < rayon**2:
            voisins.append(autre)
    return voisins


def separation(oiseau: Bird, oiseaux: tuple[Bird], params=PARAMS):
    avoidfactor = params["avoid_factor"]
    voisins = voisins_proteges(oiseau, oiseaux, params)
    sepx = 0
    sepy = 0
    for v in voisins:
        dx = oiseau.x - v.x
        dy = oiseau.y - v.y
        sepx += dx
        sepy += dy
    oiseau.vx += sepx * avoidfactor
    oiseau.vy += sepy * avoidfactor


def limiter_vitesse(oiseau: Bird, params=PARAMS):
    vitesse = math.sqrt(oiseau.vx**2 + oiseau.vy**2)
    if vitesse > params["max_speed"]:
        facteur = params["max_speed"] / vitesse
        oiseau.vx *= facteur
        oiseau.vy *= facteur
    elif 0 < vitesse < params["min_speed"]:
        facteur = params["min_speed"] / vitesse
        oiseau.vx *= facteur
        oiseau.vy *= facteur


def cohesion_alignement(oiseau: Bird, oiseaux: tuple[Bird], params=PARAMS):
    voisins = voisin_portee_visuelle(oiseau, oiseaux, params)
    if len(voisins) == 0:
        return
    somme_x = 0
    somme_y = 0
    somme_vx = 0
    somme_vy = 0
    for v in voisins:
        somme_x += v.x
        somme_y += v.y
        somme_vx += v.vx
        somme_vy += v.vy
    n = len(voisins)
    barycentre_x = somme_x / n
    barycentre_y = somme_y / n
    moyenne_vx = somme_vx / n
    moyenne_vy = somme_vy / n
    vx_initial = oiseau.vx
    vy_initial = oiseau.vy
    oiseau.vx = (
        vx_initial
        + (barycentre_x - oiseau.x) * params["centering_factor"]
        + (moyenne_vx - vx_initial) * params["matching_factor"]
    )
    oiseau.vy = (
        vy_initial
        + (barycentre_y - oiseau.y) * params["centering_factor"]
        + (moyenne_vy - vy_initial) * params["matching_factor"]
    )


def polarisation(birds):
    somme_x = 0
    somme_y = 0
    n = 0
    for oiseau in birds:
        vitesse = math.hypot(oiseau.vx, oiseau.vy)
        if vitesse == 0:
            continue
        somme_x += oiseau.vx / vitesse
        somme_y += oiseau.vy / vitesse
        n += 1
    if n == 0:
        return 0
    return math.hypot(somme_x / n, somme_y / n)


def dispersion(oiseaux: tuple[Bird]):
    n = len(oiseaux)
    if n == 0:
        return 0
    gx = sum(oiseau.x for oiseau in oiseaux) / n
    gy = sum(oiseau.y for oiseau in oiseaux) / n
    somme_distances = 0
    for oiseau in oiseaux:
        distance = math.hypot(oiseau.x - gx, oiseau.y - gy)
        somme_distances += distance
    return somme_distances / n



def groupes(birds, rayon=None, params=PARAMS):
    """Composantes connexes du graphe « i voit j » ; parcours en largeur."""
    if rayon is None:
        rayon = params["visual_range"]
    groupes_trouves = []
    visites = set()
    for oiseau in birds:
        if oiseau in visites:
            continue
        groupe = []
        file = deque([oiseau])
        visites.add(oiseau)
        while file:
            actuel = file.popleft()
            groupe.append(actuel)
            for autre in birds:
                if autre in visites:
                    continue
                dx = actuel.x - autre.x
                dy = actuel.y - autre.y
                if dx**2 + dy**2 < rayon**2:
                    visites.add(autre)
                    file.append(autre)
        groupes_trouves.append(groupe)
    return groupes_trouves


def nombre_groupes(birds, rayon=None, params=PARAMS):
    """Retourne le nombre de groupes d'oiseaux."""
    return len(groupes(birds, rayon, params))


def animer(n=100, params=PARAMS, nb_predateurs=None):
    import tkinter

    fen = tkinter.Tk()
    fen.title("Simulation Boids avec prédateurs")

    can = tkinter.Canvas(
        fen,
        width=params["largeur"],
        height=params["hauteur"],
        bg="white"
    )
    can.pack()

    birds = [Bird.aleatoire(params) for _ in range(n)]


    if nb_predateurs is None:
        nb_predateurs = params["predator_count"]
    predators = [Predator.aleatoire(params) for _ in range(nb_predateurs)]

    def boucle():
        # Mise à jour des oiseaux et des prédateurs
        step(birds, params, predators=predators)

        # Calcul de la polarisation
        phi = polarisation(birds)

        # Effacer les anciens dessins
        can.delete("oiseau")
        can.delete("polarisation")
        can.delete("predateur")

        # Dessiner les zones de détection avant les oiseaux.
        for p in predators:
            if params["show_predator_range"]:
                r = params["predator_range"]
                can.create_oval(p.x-r, p.y-r, p.x+r, p.y+r,
                                outline="#e8a4a4", dash=(4, 4),
                                tags="predateur")

        # Dessiner les oiseaux
        for b in birds:
            v = math.hypot(b.vx, b.vy)

            if v > 0:
                can.create_line(
                    b.x, b.y,
                    b.x + 10 * b.vx / v,
                    b.y + 10 * b.vy / v,
                    arrow="last",
                    width=2,
                    fill="black",
                    tags="oiseau"
                )

        # Dessiner les prédateurs en rouge, avec leur direction.
        for p in predators:
            can.create_oval(p.x-5, p.y-5, p.x+5, p.y+5,
                            fill="red", outline="darkred", tags="predateur")
            v = math.hypot(p.vx, p.vy)
            if v > 0:
                can.create_line(p.x, p.y, p.x+16*p.vx/v, p.y+16*p.vy/v,
                                arrow="last", width=3, fill="red",
                                tags="predateur")

        # Afficher la polarisation en haut à gauche
        can.create_text(
            10, 10,
            text=f"Polarisation : {phi:.3f}  |  Prédateurs : {len(predators)}",
            anchor="nw",
            font=("Arial", 14, "bold"),
            fill="blue",
            tags="polarisation"
        )

        fen.after(30, boucle)
    boucle()
    fen.mainloop()


if __name__ == "__main__":
    animer()
