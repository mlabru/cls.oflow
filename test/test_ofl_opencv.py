# -*- coding: utf-8 -*-
"""
Centro Logístico de Simulação Meteorológica
Copyright (c) 1995-2026, Instituto de Controle do Espaço Aéreo

test_ofl_opencv
testes unitários de ofl_opencv (conversões Z-R, preparo de imagem, optical
flow de Farnebäck, advecção e o pipeline gera_nowcast)

2026.nov  mlabru  fluxo médio ponderado dos pares (calcula_fluxo_medio,
                  OFL_OPENCV_PARES_FLUXO).

2026.nov  mlabru  advecção semi-Lagrangiana e fluxo preenchido fora do eco
                  (origens por passo, desloca_campo com origens).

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
    lnp_origem = np.zeros((4, 4), dtype=np.float32)

    with pytest.raises(ValueError, match="deve ser 2D"):
        nc.desloca_campo(np.zeros((2, 4, 4)), lnp_origem, lnp_origem)

# -------------------------------------------------------------------------------------
def test_desloca_campo_valida_shape_das_origens():
    lnp_origem = np.zeros((5, 5), dtype=np.float32)

    with pytest.raises(ValueError, match="incompatível"):
        nc.desloca_campo(np.zeros((4, 4)), lnp_origem, lnp_origem)

# < calcula_fluxo_medio >----------------------------------------------------------------

def _eco_gaussiano(fi_deslocamento_x: float) -> np.ndarray:
    lnp_y, lnp_x = np.mgrid[0:64, 0:64]
    return -32. + 77. * np.exp(-((lnp_x - 20. - fi_deslocamento_x) ** 2 +
                                 (lnp_y - 32.) ** 2) / 50.)

# -------------------------------------------------------------------------------------
def test_fluxo_medio_com_um_par_e_o_fluxo_do_ultimo_par():
    lnp_seq = np.stack([_eco_gaussiano(li * 3.0) for li in range(4)])

    lnp_esperado = nc.preenche_fluxo_fora_do_eco(
        nc.calcula_fluxo_optico(lnp_seq[-2], lnp_seq[-1]),
        nc.monta_mascara_de_eco(lnp_seq[-2], lnp_seq[-1]))

    # 1 par = comportamento anterior, exatamente
    assert np.array_equal(lnp_esperado, nc.calcula_fluxo_medio(lnp_seq, 1))
    # 2 frames = 1 par, qualquer que seja fi_num_pares
    assert np.array_equal(lnp_esperado, nc.calcula_fluxo_medio(lnp_seq[-2:], 3))

# -------------------------------------------------------------------------------------
def test_fluxo_medio_pondera_1_2_3(monkeypatch):
    # fluxo de cada par: 1, 2 e 3 px em x (do mais antigo ao mais recente)
    llst_fluxos = [np.full((8, 8, 2), float(li)) for li in (1, 2, 3)]
    monkeypatch.setattr(nc, "calcula_fluxo_optico", lambda fa, fb: llst_fluxos.pop(0))

    lnp_seq = np.full((4, 8, 8), 40.0)

    lnp_fluxo = nc.calcula_fluxo_medio(lnp_seq, 3)

    # (1*1 + 2*2 + 3*3) / (1 + 2 + 3)
    assert np.allclose(lnp_fluxo, 14.0 / 6.0)

# -------------------------------------------------------------------------------------
@pytest.mark.parametrize("fs_valor, fi_esperado", [(None, 3), ("1", 1), ("2", 2),
                                                    ("0", 3), ("abc", 3)])
def test_num_pares_fluxo_configurado(monkeypatch, fs_valor, fi_esperado):
    if fs_valor is None:
        monkeypatch.delenv("OFL_OPENCV_PARES_FLUXO", raising=False)
    else:
        monkeypatch.setenv("OFL_OPENCV_PARES_FLUXO", fs_valor)

    assert fi_esperado == nc.num_pares_fluxo_configurado()

# < calcula_origens_por_passo >----------------------------------------------------------

def test_origens_com_fluxo_nulo_sao_a_propria_grade():
    llst = nc.calcula_origens_por_passo(np.zeros((4, 5, 2)), 3)

    assert 3 == len(llst)
    lnp_coluna, lnp_linha = llst[-1]
    assert np.array_equal(np.tile(np.arange(5), (4, 1)), lnp_coluna)
    assert np.array_equal(np.tile(np.arange(4)[:, None], (1, 5)), lnp_linha)

# -------------------------------------------------------------------------------------
def test_origens_com_fluxo_uniforme_andam_k_vezes_o_fluxo():
    lnp_fluxo = np.zeros((10, 10, 2))
    lnp_fluxo[..., 0] = 1.5     # dx
    lnp_fluxo[..., 1] = -0.5    # dy

    llst = nc.calcula_origens_por_passo(lnp_fluxo, 4)

    for li_passo, (lnp_coluna, lnp_linha) in enumerate(llst, start=1):
        assert np.allclose(lnp_coluna[5, 5], 5 - 1.5 * li_passo)
        assert np.allclose(lnp_linha[5, 5], 5 + 0.5 * li_passo)

# -------------------------------------------------------------------------------------
def test_origens_seguem_o_fluxo_da_origem_e_nao_do_destino():
    # fluxo de 2 px/passo só nas colunas < 6; no destino (coluna 7) é 0.
    # Um salto único x - 2*u(x) não andaria; a trajetória volta pela origem
    lnp_fluxo = np.zeros((3, 12, 2))
    lnp_fluxo[:, :6, 0] = 2.0

    llst = nc.calcula_origens_por_passo(lnp_fluxo, 2)

    assert np.allclose(llst[0][0][1, 7], 7.0)
    lnp_fluxo[:, 6:, 0] = 2.0
    llst = nc.calcula_origens_por_passo(lnp_fluxo, 2)
    assert np.allclose(llst[1][0][1, 7], 3.0)

# < preenche_fluxo_fora_do_eco >---------------------------------------------------------

def test_preenche_fluxo_fora_do_eco_usa_o_movimento_do_eco_vizinho():
    lnp_mascara = np.zeros((60, 60), dtype=bool)
    lnp_mascara[25:35, 25:35] = True

    # Farnebäck: (3, -1) no eco, ~0 fora
    lnp_fluxo = np.zeros((60, 60, 2))
    lnp_fluxo[lnp_mascara] = (3.0, -1.0)

    lnp_preenchido = nc.preenche_fluxo_fora_do_eco(lnp_fluxo, lnp_mascara)

    # dentro do eco: o calculado; à frente do eco: o do eco
    assert np.allclose(lnp_preenchido[30, 30], (3.0, -1.0))
    assert np.allclose(lnp_preenchido[30, 45], (3.0, -1.0), atol=1e-4)

# -------------------------------------------------------------------------------------
def test_preenche_fluxo_sem_eco_nao_altera():
    lnp_fluxo = np.full((8, 8, 2), 0.25)

    lnp_preenchido = nc.preenche_fluxo_fora_do_eco(lnp_fluxo, np.zeros((8, 8), dtype=bool))

    assert np.allclose(lnp_fluxo, lnp_preenchido)

# < extrapola_chuva >--------------------------------------------------------------------

def test_extrapola_chuva_fluxo_nulo_preserva_campo():
    lnp_campo = np.arange(16, dtype=float).reshape(4, 4)

    lnp_previsao = nc.extrapola_chuva(lnp_campo, np.zeros((4, 4, 2)), 3)

    assert (3, 4, 4) == lnp_previsao.shape
    assert np.allclose(lnp_campo, lnp_previsao[-1], atol=1e-5)

# -------------------------------------------------------------------------------------
def test_extrapola_chuva_translacao_inteira_e_exata():
    # bloco de chuva andando 2 colunas por passo, com fluxo preenchido
    lnp_campo = np.zeros((20, 40))
    lnp_campo[8:12, 5:9] = 10.0
    lnp_fluxo = np.zeros((20, 40, 2))
    lnp_fluxo[..., 0] = 2.0

    lnp_previsao = nc.extrapola_chuva(lnp_campo, lnp_fluxo, 6)

    # +6 passos = 12 colunas, sem borrar (amostragem do campo original)
    assert np.array_equal(np.roll(lnp_campo, 12, axis=1), lnp_previsao[-1])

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

# -------------------------------------------------------------------------------------
def test_gera_nowcast_eco_em_translacao_mantem_o_acerto_no_horizonte(ft_radar, tmp_path):
    # eco gaussiano andando (3, 4) px/passo: com o fluxo preenchido e a
    # advecção semi-Lagrangiana o +6 cai sobre o eco verdadeiro (antes: um
    # salto com fluxo ~0 à frente do eco deixava o eco quase parado)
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

    # CSI36 em +6
    assert li_acertos / (li_acertos + li_erros) > 0.8

# < the end >----------------------------------------------------------------------------
