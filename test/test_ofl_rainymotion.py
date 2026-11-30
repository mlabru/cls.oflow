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

# numPy
import numpy as np

# nowcast comum (pacote cls_common, repo cls.common, via CLS_PYLIB)
import cls_common.nowcast.nwc_backend_comum as obc

# model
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
        nc.gera_nowcast(lnp_refl, ft_radar, fi_num_passos=2)

# -------------------------------------------------------------------------------------
def test_gera_nowcast_um_unico_frame_duplica_e_gera_previsao(ft_radar, tmp_path):
    lnp_refl = np.random.default_rng(7).uniform(20, 45, size=(20, 20))

    lz_f, lr_f, ldct_meta = nc.gera_nowcast(lnp_refl, ft_radar, fi_num_passos=3)

    assert (3, 20, 20) == lz_f.shape
    assert (3, 20, 20) == lr_f.shape
    assert isinstance(ldct_meta, dict)

# -------------------------------------------------------------------------------------
def test_gera_nowcast_eco_abaixo_do_limiar_e_sem_chuva(ft_radar, tmp_path):
    # eco de 30 dBZ: abaixo do limiar padrão (36) não há o que prever
    lnp_refl = np.full((2, 20, 20), -32.0)
    lnp_refl[:, 5:10, 5:10] = 30.0

    lz_f, lr_f, _ = nc.gera_nowcast(lnp_refl, ft_radar, fi_num_passos=2)

    assert lz_f is None
    assert lr_f is None

    # limiar desligado (-32): o mesmo eco é previsto
    lz_f, _, _ = nc.gera_nowcast(lnp_refl, ft_radar, fi_num_passos=2, ff_limiar_dbz=-32.0)

    assert (2, 20, 20) == lz_f.shape

# -------------------------------------------------------------------------------------
def test_executa_modelo_dense_usa_dis_medium_e_nearest(monkeypatch):
    import rainymotion.models as rmm

    ldct_visto = {}
    lf_run_original = rmm.Dense.run

    def _run(fself):
        ldct_visto["preset"] = fself.dis_preset
        ldct_visto["escala"] = fself.escala_fluxo
        ldct_visto["interpolacao"] = fself.interpolation
        return lf_run_original(fself)

    monkeypatch.setattr(rmm.Dense, "run", _run)

    nc.executa_modelo_dense(np.ones((2, 16, 16)), 2)

    assert nc.CI_DIS_PRESET == ldct_visto["preset"]
    assert "nearest" == ldct_visto["interpolacao"]
    # série regular: fluxo sem escala
    assert 1.0 == ldct_visto["escala"]

# -------------------------------------------------------------------------------------
def test_executa_modelo_dense_escala_o_fluxo_pelo_ultimo_intervalo(monkeypatch):
    import rainymotion.models as rmm

    ldct_visto = {}
    monkeypatch.setattr(rmm.Dense, "run",
                        lambda fself: ldct_visto.setdefault("escala", fself.escala_fluxo))

    nc.executa_modelo_dense(np.ones((2, 16, 16)), 2, 1.25)

    assert 0.8 == ldct_visto["escala"]

# -------------------------------------------------------------------------------------
def test_dense_escala_dobra_o_deslocamento():
    from rainymotion.models import Dense

    # eco quadrado andando 2 px/frame em x; escala 0,5 -> 1 px por passo
    lnp_y, lnp_x = np.mgrid[0:48, 0:48]
    llst = []
    for li in range(2):
        llst.append(np.where((abs(lnp_x - 16 - 2 * li) < 5) & (abs(lnp_y - 24) < 5), 20.0, 0.0))

    llst_centros = []
    for lf_escala in (1.0, 0.5):
        lmodelo = Dense()
        lmodelo.input_data = np.stack(llst)
        lmodelo.lead_steps = 2
        lmodelo.interpolation = "nearest"
        lmodelo.escala_fluxo = lf_escala
        lnp_prev = lmodelo.run()[-1]
        llst_centros.append(float((lnp_prev.sum(axis=0) * np.arange(48)).sum() /
                                  lnp_prev.sum()))

    # +2 passos a partir de x=18: ~22 sem escala, ~20 com escala 0,5
    assert llst_centros[0] > llst_centros[1] + 1.0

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

    lz_f, _, _ = nc.gera_nowcast(lnp_refl, ft_radar, fi_num_passos=6)

    lnp_previsto = lz_f[-1] >= 36.0
    lnp_observado = _eco(3 + 6) >= 36.0
    li_acertos = int(np.sum(lnp_previsto & lnp_observado))
    li_erros = int(np.sum(lnp_previsto ^ lnp_observado))

    assert li_acertos / (li_acertos + li_erros) > 0.85

# < limiar de movimento >---------------------------------------------------------------

def _eco_fraco_com_nucleo() -> np.ndarray:
    lnp = np.full((4, 32, 32), -32.0, dtype=np.float32)
    lnp[:, 4:28, 4:28] = 25.0
    lnp[:, 14:18, 14:18] = 45.0
    return lnp

# -------------------------------------------------------------------------------------
def test_dense_fluxo_no_campo_amplo_e_advecta_so_a_chuva(ft_radar, monkeypatch):
    import rainymotion.models as rmm

    ldct_visto = {}
    lf_run_original = rmm.Dense.run

    def _run(fself):
        ldct_visto["entrada"] = fself.input_data
        ldct_visto["advectado"] = fself.campo_advectado
        return lf_run_original(fself)

    monkeypatch.setattr(rmm.Dense, "run", _run)

    lt = nc.gera_nowcast(_eco_fraco_com_nucleo(), ft_radar, fi_num_passos=2,
                         ff_limiar_dbz=36.0, ff_limiar_movimento_dbz=20.0)

    assert ldct_visto["entrada"][-1, 5, 5] > 0.0
    assert 0.0 == ldct_visto["advectado"][5, 5]
    assert np.isinf(lt.previsao_dbz[0, 5, 5])

# -------------------------------------------------------------------------------------
def test_dense_sem_campo_advectado_mantem_o_upstream():
    from rainymotion.models import Dense

    assert Dense().campo_advectado is None

# < the end >----------------------------------------------------------------------------
