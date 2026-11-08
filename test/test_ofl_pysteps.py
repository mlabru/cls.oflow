# -*- coding: utf-8 -*-
"""
Centro Logístico de Simulação Meteorológica
Copyright (c) 1995-2026, Instituto de Controle do Espaço Aéreo

test_ofl_pysteps
testes unitários de ofl_pysteps.gera_nowcast -- espelha test_ofl_opencv.py
para permitir comparação entre backends. Módulo inteiro pulado se a
biblioteca 'pysteps' não estiver instalada neste ambiente.

2026.ago  mlabru  initial version (Linux/Python)
"""
# < imports >----------------------------------------------------------------------------

# pytest
import pytest

pytest.importorskip("pysteps")

# python library
import pathlib

# numPy
import numpy as np

# model
import work.ofl_backend_comum as obc
import work.ofl_pysteps as nc

# < fixtures >---------------------------------------------------------------------------

@pytest.fixture
def ft_radar():
    # (latitude, longitude, altitude, raio do mapa em km)
    return obc.GeometriaRadar(-30.0, -52.0, 200.0, 240.0)

# < gera_nowcast >-----------------------------------------------------------------------

def test_gera_nowcast_todos_valores_nao_finitos_levanta_valueerror(ft_radar):
    lnp_refl = np.full((4, 20, 20), np.nan)

    with pytest.raises(ValueError, match="não finitos"):
        nc.gera_nowcast(lnp_refl, ft_radar, fi_num_passos=2, fs_prefixo_saida="x")

# -------------------------------------------------------------------------------------
def test_gera_nowcast_um_unico_frame_triplica_e_gera_previsao(ft_radar, tmp_path):
    lnp_refl = np.random.default_rng(5).uniform(20, 45, size=(20, 20))
    ls_prefix = str(tmp_path / "nowcast")

    lz_f, lr_f, ldct_meta = nc.gera_nowcast(lnp_refl, ft_radar, fi_num_passos=3,
                                             fs_prefixo_saida=ls_prefix)

    assert (3, 20, 20) == lz_f.shape
    assert (3, 20, 20) == lr_f.shape
    assert isinstance(ldct_meta, dict)

    for li in range(1, 4):
        assert pathlib.Path(f"{ls_prefix}_{li:02d}.png").exists()

# -------------------------------------------------------------------------------------
def test_gera_nowcast_sequencia_gera_previsao(ft_radar, tmp_path):
    lrng = np.random.default_rng(6)
    lnp_base = lrng.uniform(20, 45, size=(24, 24))
    lnp_shifted = np.roll(lnp_base, shift=1, axis=1)
    lnp_refl = np.stack([lnp_base, lnp_base, lnp_base, lnp_shifted])

    ls_prefix = str(tmp_path / "nowcast")

    lz_f, lr_f, _ = nc.gera_nowcast(lnp_refl, ft_radar, fi_num_passos=2, fs_prefixo_saida=ls_prefix)

    assert (2, 24, 24) == lz_f.shape

# < the end >----------------------------------------------------------------------------
