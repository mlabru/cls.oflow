# -*- coding: utf-8 -*-
"""
Centro Logístico de Simulação Meteorológica
Copyright (c) 1995-2026, Instituto de Controle do Espaço Aéreo

test_ofl_rainymotion
testes unitários de ofl_rainymotion.gera_nowcast --
espelha test_ofl_opencv.py para permitir comparação entre backends. O
rainymotion é uma cópia local em apps/rainymotion (não instalável via
pip/conda); o importorskip só pula se faltar alguma dependência dele.

2026.nov  mlabru  Dense com DIS PRESET_MEDIUM e interpolação "nearest";
                  preset None no Dense mantém o upstream.

2026.ago  mlabru  initial version (Linux/Python)
"""
# < imports >----------------------------------------------------------------------------

# pytest
import pytest

pytest.importorskip("rainymotion")

# python library
import pathlib

# numPy
import numpy as np

# model
import work.ofl_backend_comum as obc
import work.ofl_rainymotion as nc

# < gera_nowcast >-----------------------------------------------------------------------

@pytest.fixture
def ft_radar():
    # (latitude, longitude, altitude, raio do mapa em km)
    return obc.GeometriaRadar(-30.0, -52.0, 200.0, 240.0)

# -------------------------------------------------------------------------------------
def test_gera_nowcast_todos_valores_nao_finitos_levanta_valueerror(ft_radar):
    lnp_refl = np.full((2, 20, 20), np.nan)

    with pytest.raises(ValueError, match="não finitos"):
        nc.gera_nowcast(lnp_refl, ft_radar, fi_num_passos=2, fs_prefixo_saida="x")

# -------------------------------------------------------------------------------------
def test_gera_nowcast_um_unico_frame_duplica_e_gera_previsao(ft_radar, tmp_path):
    lnp_refl = np.random.default_rng(7).uniform(20, 45, size=(20, 20))
    ls_prefix = str(tmp_path / "nowcast")

    lz_f, lr_f, ldct_meta = nc.gera_nowcast(lnp_refl, ft_radar, fi_num_passos=3,
                                                 fs_prefixo_saida=ls_prefix)

    assert (3, 20, 20) == lz_f.shape
    assert (3, 20, 20) == lr_f.shape
    assert isinstance(ldct_meta, dict)

    for li in range(1, 4):
        assert pathlib.Path(f"{ls_prefix}_{li:02d}.png").exists()

# -------------------------------------------------------------------------------------
def test_gera_nowcast_eco_abaixo_do_limiar_e_sem_chuva(ft_radar, tmp_path):
    # eco de 30 dBZ: abaixo do limiar padrão (36) não há o que prever
    lnp_refl = np.full((2, 20, 20), -32.0)
    lnp_refl[:, 5:10, 5:10] = 30.0

    lz_f, lr_f, _ = nc.gera_nowcast(lnp_refl, ft_radar, fi_num_passos=2,
                                    fs_prefixo_saida=str(tmp_path / "x"))

    assert lz_f is None
    assert lr_f is None

    # limiar desligado (-32): o mesmo eco é previsto
    lz_f, _, _ = nc.gera_nowcast(lnp_refl, ft_radar, fi_num_passos=2,
                                 fs_prefixo_saida=str(tmp_path / "x"), ff_limiar_dbz=-32.0)

    assert (2, 20, 20) == lz_f.shape

# -------------------------------------------------------------------------------------
def test_executa_modelo_dense_usa_dis_medium_e_nearest(monkeypatch):
    import rainymotion.models as rmm

    ldct_visto = {}
    lf_run_original = rmm.Dense.run

    def _run(fself):
        ldct_visto["preset"] = fself.dis_preset
        ldct_visto["interpolacao"] = fself.interpolation
        return lf_run_original(fself)

    monkeypatch.setattr(rmm.Dense, "run", _run)

    nc.executa_modelo_dense(np.ones((2, 16, 16)), 2)

    assert nc.CI_DIS_PRESET == ldct_visto["preset"]
    assert "nearest" == ldct_visto["interpolacao"]

# -------------------------------------------------------------------------------------
def test_dense_sem_preset_mantem_o_padrao_do_upstream():
    from rainymotion.models import Dense

    assert Dense().dis_preset is None
    assert "idw" == Dense().interpolation

# -------------------------------------------------------------------------------------
def test_gera_nowcast_eco_em_translacao_mantem_o_acerto_no_horizonte(ft_radar, tmp_path):
    # eco gaussiano andando (3, 4) px/passo. Com o DIS padrão (FAST) e o IDW o
    # CSI36 em +6 era ~0,66
    lnp_y, lnp_x = np.mgrid[0:200, 0:200]

    def _eco(fi_passo):
        lnp_bolha = 45.0 - ((lnp_y - 60 - 3 * fi_passo) ** 2 +
                            (lnp_x - 40 - 4 * fi_passo) ** 2) / 12.0
        return np.where(lnp_bolha > 15.0, lnp_bolha, -32.0)

    lnp_refl = np.stack([_eco(li) for li in range(4)])

    lz_f, _, _ = nc.gera_nowcast(lnp_refl, ft_radar, fi_num_passos=6,
                                 fs_prefixo_saida=str(tmp_path / "x"))

    lnp_previsto = lz_f[-1] >= 36.0
    lnp_observado = _eco(3 + 6) >= 36.0
    li_acertos = int(np.sum(lnp_previsto & lnp_observado))
    li_erros = int(np.sum(lnp_previsto ^ lnp_observado))

    assert li_acertos / (li_acertos + li_erros) > 0.85

# < the end >----------------------------------------------------------------------------
