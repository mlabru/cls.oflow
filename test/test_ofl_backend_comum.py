# -*- coding: utf-8 -*-
"""
Centro Logístico de Simulação Meteorológica
Copyright (c) 1995-2026, Instituto de Controle do Espaço Aéreo

test_ofl_backend_comum
testes unitários das peças compartilhadas pelos backends (conversões Z-R,
preparo/validação da entrada, caixa geográfica e metadados; o desenho dos
frames está em test_ofl_desenho)

2026.nov  mlabru  testes do desenho movidos para test_ofl_desenho

2026.out  mlabru  initial version (Linux/Python)
"""
# < imports >----------------------------------------------------------------------------

# numPy
import numpy as np

# pytest
import pytest

# model
import work.ofl_backend_comum as obc

# < fixtures >---------------------------------------------------------------------------

@pytest.fixture
def ft_radar():
    # (latitude, longitude, altitude, raio do mapa em km)
    return obc.GeometriaRadar(-30.0, -52.0, 200.0, 240.0)

# < conversão Z-R >----------------------------------------------------------------------

def test_conversao_dbz_mm_h_ida_e_volta():
    lnp_dbz = np.array([0., 10., 20., 30., 40., 50.])

    lnp_mm_h = obc.converte_dbz_para_mm_h(lnp_dbz)

    assert np.allclose(lnp_dbz, obc.converte_mm_h_para_dbz(lnp_mm_h), atol=1e-6)

# -------------------------------------------------------------------------------------
def test_zero_dbz_nao_e_zero_mm_h():
    # Z = 200 * R^1.6; em 0 dBZ, Z = 1 => R = (1/200)^(1/1.6), pequeno mas > 0
    assert obc.converte_dbz_para_mm_h(np.array([0.]))[0] > 0.

# -------------------------------------------------------------------------------------
def test_zero_mm_h_vira_menos_infinito_sem_aviso():
    with np.errstate(all="raise"):
        assert -np.inf == obc.converte_mm_h_para_dbz(np.array([0.]))[0]

# < preparação e validação >-------------------------------------------------------------

def test_frame_unico_vira_sequencia_de_copias():
    lnp_frame = np.arange(4.).reshape(2, 2)

    lnp_sequencia = obc.converte_frame_unico_em_sequencia(lnp_frame, fi_num_copias=3)

    assert (3, 2, 2) == lnp_sequencia.shape
    assert all(np.array_equal(lnp_frame, lnp) for lnp in lnp_sequencia)

# -------------------------------------------------------------------------------------
def test_sequencia_3d_nao_e_alterada():
    lnp_sequencia = np.zeros((4, 2, 2))

    assert lnp_sequencia is obc.converte_frame_unico_em_sequencia(lnp_sequencia, 2)

# -------------------------------------------------------------------------------------
def test_valida_refletividade_recusa_tudo_nan():
    with pytest.raises(ValueError, match="não finitos"):
        obc.valida_refletividade(np.full((2, 3, 3), np.nan))

# -------------------------------------------------------------------------------------
def test_existe_chuva():
    assert obc.existe_chuva(np.array([[0., 0.1]]))
    assert not obc.existe_chuva(np.zeros((2, 2)))

# -------------------------------------------------------------------------------------
def test_substitui_invalidos_por_zero():
    lnp = obc.substitui_invalidos_por_zero(np.array([np.nan, np.inf, -np.inf, 2.]))

    assert [0., 0., 0., 2.] == lnp.tolist()

# -------------------------------------------------------------------------------------
def test_aplica_limiar_de_chuva():
    lnp_dbz = np.array([[40.0, 36.0], [35.9, -32.0], [np.nan, 50.0]], dtype=np.float32)

    lnp_resultado = obc.aplica_limiar_de_chuva(lnp_dbz, 36.0)

    # abaixo do limiar vira NaN; o limiar em si fica; NaN continua NaN
    assert np.array_equal(np.array([[40.0, 36.0], [np.nan, np.nan], [np.nan, 50.0]]),
                          lnp_resultado, equal_nan=True)
    # float32 dos CAPPIs é mantido; o original não muda
    assert np.float32 == lnp_resultado.dtype
    assert -32.0 == lnp_dbz[1, 1]

# -------------------------------------------------------------------------------------
def test_aplica_limiar_de_chuva_desligado_nao_altera_nada():
    lnp_dbz = np.array([[40.0, -32.0], [np.nan, 10.0]], dtype=np.float32)

    lnp_resultado = obc.aplica_limiar_de_chuva(lnp_dbz, -32.0)

    assert np.array_equal(lnp_dbz, lnp_resultado, equal_nan=True)

# -------------------------------------------------------------------------------------
def test_aplica_limiar_de_chuva_em_inteiros_vira_float():
    lnp_resultado = obc.aplica_limiar_de_chuva(np.array([10, 40]), 36.0)

    assert np.isnan(lnp_resultado[0])
    assert 40.0 == lnp_resultado[1]

# < geografia e metadados >--------------------------------------------------------------

def test_caixa_geografica_no_equador_e_simetrica():
    lt_radar = obc.GeometriaRadar(0.0, 0.0, 0.0, obc.CF_KM_POR_GRAU)

    lt_caixa = obc.calcula_caixa_geografica(lt_radar)

    # 111.32 km = 1 grau nos dois eixos (cos(0) = 1)
    assert np.allclose([-1., 1., -1., 1.], lt_caixa.como_extensao())

# -------------------------------------------------------------------------------------
def test_caixa_geografica_longitude_cresce_com_a_latitude(ft_radar):
    lt_caixa = obc.calcula_caixa_geografica(ft_radar)

    lf_largura_lng = lt_caixa.lng_max - lt_caixa.lng_min
    lf_altura_lat = lt_caixa.lat_max - lt_caixa.lat_min

    # a 30° S o grau de longitude é menor (em km) -> mais graus para o mesmo raio
    assert lf_largura_lng > lf_altura_lat

# -------------------------------------------------------------------------------------
def test_metadados_descrevem_a_grade(ft_radar):
    ldct = obc.monta_metadados(ft_radar, np.zeros((4, 20, 30)))

    assert (30, 20) == (ldct["xsize"], ldct["ysize"])
    assert (obc.CF_ZR_A, obc.CF_ZR_B) == (ldct["zr_a"], ldct["zr_b"])
    assert np.isclose(ldct["xpixelsize"] * 30, ldct["x2"] - ldct["x1"])

# < normaliza_intervalos_relativos >----------------------------------------------------

def test_intervalos_none_e_serie_regular():
    assert (1.0, 1.0, 1.0) == obc.normaliza_intervalos_relativos(None, 4)
    assert () == obc.normaliza_intervalos_relativos(None, 1)

# -------------------------------------------------------------------------------------
def test_intervalos_dados_viram_tupla_de_float():
    assert (0.98, 1.3) == obc.normaliza_intervalos_relativos([0.98, 1.3], 3)

# -------------------------------------------------------------------------------------
@pytest.mark.parametrize("ft_intervalos, fs_erro", [((1.0,), "esperados 3"),
                                                    ((1.0, 0.0, 1.0), "inválido"),
                                                    ((1.0, -1.0, 1.0), "inválido")])
def test_intervalos_invalidos_levantam_valueerror(ft_intervalos, fs_erro):
    with pytest.raises(ValueError, match=fs_erro):
        obc.normaliza_intervalos_relativos(ft_intervalos, 4)

# < limiar de movimento >---------------------------------------------------------------

def test_resolve_limiar_de_movimento(caplog):
    assert 36.0 == obc.resolve_limiar_de_movimento(None, 36.0)
    assert 20.0 == obc.resolve_limiar_de_movimento(20.0, 36.0)
    # acima do de chuva: vira o de chuva, com aviso
    assert 36.0 == obc.resolve_limiar_de_movimento(40.0, 36.0)
    assert "acima do de chuva" in caplog.text

# -------------------------------------------------------------------------------------
def test_aplica_limiares_iguais_devolve_o_mesmo_array():
    lnp = np.array([[10.0, 25.0, 40.0]], dtype=np.float32)

    lt = obc.aplica_limiares(lnp, 36.0, None)

    assert lt.movimento_dbz is lt.chuva_dbz
    assert np.array_equal(obc.aplica_limiar_de_chuva(lnp, 36.0), lt.chuva_dbz, equal_nan=True)

# -------------------------------------------------------------------------------------
def test_aplica_limiares_separa_movimento_e_chuva():
    lnp = np.array([[10.0, 25.0, 40.0]], dtype=np.float32)

    lt = obc.aplica_limiares(lnp, 36.0, 20.0)

    assert np.array_equal([[np.nan, 25.0, 40.0]], lt.movimento_dbz, equal_nan=True)
    assert np.array_equal([[np.nan, np.nan, 40.0]], lt.chuva_dbz, equal_nan=True)
    assert np.float32 == lt.movimento_dbz.dtype

# < the end >----------------------------------------------------------------------------
