# -*- coding: utf-8 -*-
"""
Centro Logístico de Simulação Meteorológica
Copyright (c) 1995-2026, Instituto de Controle do Espaço Aéreo

test_ofl_opencv
testes unitários de ofl_opencv (conversões Z-R, preparo de imagem, optical
flow de Farnebäck, advecção e o pipeline gera_nowcast)

2026.out  mlabru  novos nomes (gera_nowcast, desloca_campo, ...); conversões
                  Z-R testadas em test_ofl_backend_comum.py

2026.ago  mlabru  initial version (Linux/Python)
"""
# < imports >----------------------------------------------------------------------------

# python library
import pathlib

# numPy
import numpy as np

# pytest
import pytest

# model
import work.ofl_backend_comum as obc
import work.ofl_opencv as nc

# < converte_dbz_para_imagem_cinza >-----------------------------------------------------

def test_converte_dbz_para_imagem_cinza_escala_fixa_em_dbz():
    lnp_field = np.array([[0., 30.], [60., 15.]])

    lnp_img = nc.converte_dbz_para_imagem_cinza(lnp_field)

    assert np.uint8 == lnp_img.dtype
    assert [[0, 128], [255, 64]] == lnp_img.tolist()

# -------------------------------------------------------------------------------------
def test_converte_dbz_para_imagem_cinza_nao_depende_do_maximo_do_quadro():
    # o mesmo eco de 30 dBZ tem o mesmo nível nos dois quadros, mesmo com
    # máximos diferentes (com normalização por quadro: 255 num, ~128 no outro)
    lnp_a = np.array([[30., 0.]])
    lnp_b = np.array([[30., 60.]])

    assert nc.converte_dbz_para_imagem_cinza(lnp_a)[0, 0] == nc.converte_dbz_para_imagem_cinza(lnp_b)[0, 0]

# -------------------------------------------------------------------------------------
def test_converte_dbz_para_imagem_cinza_satura_fora_da_escala():
    lnp_img = nc.converte_dbz_para_imagem_cinza(np.array([[-32., -9999., 75., np.inf]]))

    assert [[0, 0, 255, 255]] == lnp_img.tolist()

# -------------------------------------------------------------------------------------
def test_converte_dbz_para_imagem_cinza_trata_nan_como_piso():
    lnp_field = np.array([[np.nan, 10.], [0., 20.]])

    lnp_img = nc.converte_dbz_para_imagem_cinza(lnp_field)

    # NaN (fora da cobertura) -> CF_DBZ_MIN -> 0
    assert 0 == lnp_img[0, 0]

# < calcula_fluxo_optico >---------------------------------------------------------------

def test_calcula_fluxo_optico_shape():
    lnp_prev = np.random.default_rng(0).uniform(0, 50, size=(32, 32))
    lnp_curr = np.random.default_rng(1).uniform(0, 50, size=(32, 32))

    lnp_flow = nc.calcula_fluxo_optico(lnp_prev, lnp_curr)

    assert (32, 32, 2) == lnp_flow.shape

# -------------------------------------------------------------------------------------
def test_calcula_fluxo_optico_campos_identicos_produz_fluxo_proximo_de_zero():
    lnp_field = np.random.default_rng(2).uniform(0, 50, size=(32, 32))

    lnp_flow = nc.calcula_fluxo_optico(lnp_field, lnp_field)

    assert np.allclose(lnp_flow, 0., atol=1.0)

# -------------------------------------------------------------------------------------
def test_calcula_fluxo_optico_recupera_deslocamento_de_eco_em_dbz():
    # eco gaussiano de 45 dBZ sobre fundo sem eco (-32), deslocado 3 px em x
    lnp_y, lnp_x = np.mgrid[0:64, 0:64]
    lnp_prev = -32. + 77. * np.exp(-((lnp_x - 28.) ** 2 + (lnp_y - 32.) ** 2) / 50.)
    lnp_curr = np.roll(lnp_prev, shift=3, axis=1)

    lnp_flow = nc.calcula_fluxo_optico(lnp_prev, lnp_curr)

    # no núcleo do eco o fluxo é ~(+3, 0)
    lnp_dx, lnp_dy = lnp_flow[32, 31]
    assert abs(lnp_dx - 3.) < 0.75
    assert abs(lnp_dy) < 0.75

# < desloca_campo >----------------------------------------------------------------------

def test_desloca_campo_valida_campo_nao_2d():
    lnp_field = np.zeros((2, 4, 4))
    lnp_flow = np.zeros((4, 4, 2))

    with pytest.raises(ValueError, match="deve ser 2D"):
        nc.desloca_campo(lnp_field, lnp_flow, 1.0)

# -------------------------------------------------------------------------------------
def test_desloca_campo_valida_shape_do_flow():
    lnp_field = np.zeros((4, 4))
    lnp_flow = np.zeros((5, 5, 2))

    with pytest.raises(ValueError, match="incompatível"):
        nc.desloca_campo(lnp_field, lnp_flow, 1.0)

# -------------------------------------------------------------------------------------
def test_desloca_campo_fluxo_nulo_preserva_campo():
    lnp_field = np.arange(16, dtype=float).reshape(4, 4)
    lnp_flow = np.zeros((4, 4, 2))

    lnp_result = nc.desloca_campo(lnp_field, lnp_flow, 3.0)

    assert np.allclose(lnp_field, lnp_result, atol=1e-5)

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
def test_gera_nowcast_sem_chuva_retorna_none(ft_radar):
    # dBZ extremamente baixo faz Z=10**(dbz/10) sofrer underflow para 0.0
    # (float64), zerando R.max() exatamente e disparando o guard de "sem chuva"
    lnp_refl = np.full((2, 20, 20), -4000.0)

    lz_f, lr_f, ldct_meta = nc.gera_nowcast(lnp_refl, ft_radar, fi_num_passos=2, fs_prefixo_saida="x")

    assert lz_f is None
    assert lr_f is None
    assert isinstance(ldct_meta, dict)

# -------------------------------------------------------------------------------------
def test_gera_nowcast_um_unico_frame_duplica_e_gera_previsao(ft_radar, tmp_path, caplog):
    lnp_refl = np.random.default_rng(3).uniform(20, 45, size=(20, 20))
    ls_prefix = str(tmp_path / "nowcast")

    lz_f, lr_f, ldct_meta = nc.gera_nowcast(lnp_refl, ft_radar, fi_num_passos=3,
                                            fs_prefixo_saida=ls_prefix)

    assert (3, 20, 20) == lz_f.shape
    assert (3, 20, 20) == lr_f.shape
    assert np.all(lr_f >= 0.)

    for li in range(1, 4):
        assert pathlib.Path(f"{ls_prefix}_{li:02d}.png").exists()

# -------------------------------------------------------------------------------------
def test_gera_nowcast_sequencia_gera_previsao_com_movimento(ft_radar, tmp_path):
    lrng = np.random.default_rng(4)
    lnp_base = lrng.uniform(20, 45, size=(30, 30))

    # segundo frame deslocado -- gera um optical flow não-nulo
    lnp_shifted = np.roll(lnp_base, shift=2, axis=1)
    lnp_refl = np.stack([lnp_base, lnp_shifted])

    ls_prefix = str(tmp_path / "nowcast")

    lz_f, lr_f, _ = nc.gera_nowcast(lnp_refl, ft_radar, fi_num_passos=2, fs_prefixo_saida=ls_prefix)

    assert (2, 30, 30) == lz_f.shape
    assert np.isfinite(lz_f).any()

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

# < the end >----------------------------------------------------------------------------
