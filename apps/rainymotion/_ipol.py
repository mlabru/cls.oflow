"""
``rainymotion._ipol``: substituto mínimo de ``wradlib.ipol.Idw``
===============================================================================

[25.oflow] o wradlib não está no virtualenv dos backends; models.py usa este
módulo quando ``import wradlib.ipol`` falha. Mesmo algoritmo do wradlib:
ponderação pelo inverso da distância (1 / d^p) sobre os ``nnearest`` vizinhos
mais próximos (cKDTree); alvo coincidente com uma fonte recebe o valor exato.
"""

import numpy as np
from scipy.spatial import cKDTree


class Idw:
    """
    interpolação Inverse Distance Weighting (interface de wradlib.ipol.Idw)

    :param src: coordenadas das fontes, shape (n_src, ndim)
    :param trg: coordenadas dos alvos, shape (n_trg, ndim)
    :param nnearest: número de vizinhos mais próximos considerados
    :param p: expoente da distância
    """

    def __init__(self, src, trg, nnearest=4, p=2.0):

        src = np.asarray(src, dtype=float)
        trg = np.asarray(trg, dtype=float)

        # não há como pedir mais vizinhos do que fontes
        self.nnearest = max(1, min(int(nnearest), src.shape[0]))
        self.p = p

        # distâncias e índices dos vizinhos de cada alvo
        dists, ix = cKDTree(src).query(trg, k=self.nnearest)

        if 1 == self.nnearest:
            dists = dists[:, None]
            ix = ix[:, None]

        self.dists = dists
        self.ix = ix

    def __call__(self, vals):
        """
        interpola ``vals`` (um valor por fonte) para os alvos
        """
        vals = np.asarray(vals)

        # valores dos vizinhos de cada alvo: (n_trg, nnearest)
        nbrs = vals[self.ix]

        # pesos 1/d^p; alvo coincidente com uma fonte -> valor exato
        exact = self.dists[:, 0] == 0
        with np.errstate(divide="ignore"):
            weights = 1.0 / self.dists ** self.p
        weights[exact] = 0.0
        weights[exact, 0] = 1.0

        return np.sum(weights * nbrs, axis=1) / np.sum(weights, axis=1)
