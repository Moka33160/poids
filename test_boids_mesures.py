"""Tests des mesures de la séance 2 (ex. 2.5 et 2.7) : python -m pytest -q test_boids_mesures.py"""
import math
import random

from boids import Bird, PARAMS, groupes, nombre_groupes, polarisation


def test_groupes_deux_amas():
    a = [Bird(100 + 5 * i, 100, 1, 0) for i in range(5)]
    b = [Bird(500 + 5 * i, 300, -1, 0) for i in range(4)]
    assert nombre_groupes(a + b) == 2
    assert sorted(len(g) for g in groupes(a + b)) == [4, 5]


def test_groupes_chaine():
    # chaque oiseau ne voit que son voisin, mais la chaîne est un seul groupe
    chaine = [Bird(30 * i, 50, 1, 0) for i in range(10)]
    assert nombre_groupes(chaine) == 1


def test_groupes_isoles():
    assert nombre_groupes([Bird(100 * i, 50, 1, 0) for i in range(5)]) == 5


def test_polarisation_scindee_trompe():
    # deux groupes parfaitement alignés mais opposés : φ global nul, φ de chaque groupe 1
    a = [Bird(100 + 5 * i, 100, 3, 0) for i in range(5)]
    b = [Bird(500 + 5 * i, 300, -3, 0) for i in range(5)]
    assert abs(polarisation(a + b)) < 1e-9
    assert all(abs(polarisation(g) - 1) < 1e-9 for g in groupes(a + b))


def test_polarisation_hasard():
    rng = random.Random(1)
    phis = [polarisation([Bird.aleatoire(PARAMS, rng) for _ in range(100)]) for _ in range(200)]
    m = sum(phis) / len(phis)
    assert abs(m - math.sqrt(math.pi) / (2 * 10)) < 0.015   # ≈ 0,089
