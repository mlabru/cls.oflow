# -*- coding: utf-8 -*-
"""
Centro Logístico de Simulação Meteorológica
Copyright (c) 1995-2026, Instituto de Controle do Espaço Aéreo

test_ofl_persistencia
testes unitários do painel de persistência (último frame, com o limiar de
chuva, em todos os passos)

2026.nov  mlabru  initial version (Linux/Python)
"""
# < imports >----------------------------------------------------------------------------

# numPy
import numpy as np

# pytest
import pytest

# nowcast comum (pacote cls_common, repo cls.common, via CLS_PYLIB)
import cls_common.nowcast.nwc_backend_comum as obc

# model
import work.ofl_persistencia as op

# < fixtures >---------------------------------------------------------------------------

@pytest.fixture
def ft_radar():
    return obc.GeometriaRadar(-30.0, -52.0, 200.0, 10.0)

# < testes >-----------------------------------------------------------------------------

def test_repete_o_ultimo_frame_com_limiar(ft_radar):
    lnp_refl = np.full((4, 8, 8), -32.0, dtype=np.float32)
    lnp_refl[0, 1, 1] = 50.0          # frame antigo: ignorado
    lnp_refl[-1, 4, 4] = 45.0         # acima do limiar
    lnp_refl[-1, 5, 5] = 30.0         # abaixo do limiar
    lnp_refl[-1, 0, 0] = np.nan       # fora da cobertura

    lz_f, lr_f, _ = op.gera_nowcast(lnp_refl, ft_radar, fi_num_passos=3, ff_limiar_dbz=36.0)

    assert (3, 8, 8) == lz_f.shape
    assert (3, 8, 8) == lr_f.shape

    for li_passo in range(3):
        assert 45.0 == lz_f[li_passo, 4, 4]
        assert np.isnan(lz_f[li_passo, 5, 5])
        assert np.isnan(lz_f[li_passo, 1, 1])
        assert np.isfinite(lr_f[li_passo]).all()

    # a entrada não é alterada
    assert 30.0 == lnp_refl[-1, 5, 5]

# -------------------------------------------------------------------------------------
def test_sem_eco_acima_do_limiar_retorna_none(ft_radar):
    lnp_refl = np.full((4, 8, 8), 30.0, dtype=np.float32)

    lz_f, lr_f, ldct_meta = op.gera_nowcast(lnp_refl, ft_radar, ff_limiar_dbz=36.0)

    assert lz_f is None
    assert lr_f is None
    assert isinstance(ldct_meta, dict)

    # limiar desligado: o mesmo campo vira o painel
    lz_f, _, _ = op.gera_nowcast(lnp_refl, ft_radar, fi_num_passos=2, ff_limiar_dbz=-32.0)

    assert (2, 8, 8) == lz_f.shape

# -------------------------------------------------------------------------------------
def test_entrada_toda_invalida_levanta_valueerror(ft_radar):
    with pytest.raises(ValueError, match="não finitos"):
        op.gera_nowcast(np.full((4, 8, 8), np.nan), ft_radar)

# < the end >----------------------------------------------------------------------------
