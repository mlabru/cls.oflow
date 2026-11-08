# -*- coding: utf-8 -*-
"""
Centro Logístico de Simulação Meteorológica
Copyright (c) 1995-2026, Instituto de Controle do Espaço Aéreo

test_ofl_verify
testes unitários de ofl_verify (POD/FAR/CSI, MAE/bias, exclusão dos pixels
fora da cobertura e escolha do passo previsto que corresponde ao target)

2026.nov  mlabru  FSS (calcula_fss, fss por limiar/escala).

2026.out  mlabru  nomes novos das funções testadas (refatoração de legibilidade)

2026.out  mlabru  initial version (Linux/Python)
"""
# < imports >----------------------------------------------------------------------------

# python library
import json

# numPy
import numpy as np

# model
import work.ofl_verify as ov

# < helpers >----------------------------------------------------------------------------

def _campo(fl_eco, fn=4):
    """
    campo fn x fn em -32 dBZ (sem eco), com 40 dBZ nas posições fl_eco.
    """
    lnp = np.full((fn, fn), -32.0)
    for lt in fl_eco:
        lnp[lt] = 40.0
    return lnp

# < calcula_passo_do_target >------------------------------------------------------------

def test_calcula_passo_do_target():
    assert 1 == ov.calcula_passo_do_target(1000, 1600, 10)
    assert 2 == ov.calcula_passo_do_target(1000, 2190, 10)
    # nunca menor que 1
    assert 1 == ov.calcula_passo_do_target(1000, 1000, 10)

# < calcula_metricas >-------------------------------------------------------------------

def test_calcula_metricas_contagem_e_razoes():
    # obs: eco em (0,0) e (0,1); prev: eco em (0,1) e (1,1)
    ldct = ov.calcula_metricas(_campo([(0, 1), (1, 1)]), _campo([(0, 0), (0, 1)]))
    ld = ldct["limiares"]["36"]

    assert (1, 1, 1) == (ld["hits"], ld["misses"], ld["false_alarms"])
    assert 0.5 == ld["pod"]
    assert 0.5 == ld["far"]
    assert 1.0 / 3.0 == ld["csi"]
    assert 16 == ldct["pixels"]

# -------------------------------------------------------------------------------------
def test_calcula_metricas_ignora_pixels_fora_da_cobertura():
    lnp_obs = _campo([(0, 0)])
    lnp_obs[3, :] = np.nan
    # falso alarme só na linha fora da cobertura -> não conta
    lnp_prev = _campo([(0, 0), (3, 0)])

    ld = ov.calcula_metricas(lnp_prev, lnp_obs)["limiares"]["36"]

    assert (1, 0, 0) == (ld["hits"], ld["misses"], ld["false_alarms"])
    assert 1.0 == ld["csi"]

# -------------------------------------------------------------------------------------
def test_calcula_metricas_sem_evento_retorna_none_e_trata_menos_inf():
    # previsão R=0 convertida em dBZ vira -inf; obs sem eco
    lnp_prev = np.full((3, 3), -np.inf)
    ldct = ov.calcula_metricas(lnp_prev, np.full((3, 3), -32.0))

    assert ldct["limiares"]["20"]["pod"] is None
    assert ldct["limiares"]["20"]["csi"] is None
    assert ldct["mae_dbz"] is None
    assert -32.0 == ldct["max_prev"]

# -------------------------------------------------------------------------------------
def test_calcula_metricas_mae_e_bias_so_sobre_eco():
    lnp_obs = _campo([(0, 0)])
    lnp_prev = lnp_obs.copy()
    lnp_prev[0, 0] = 30.0

    ldct = ov.calcula_metricas(lnp_prev, lnp_obs)

    assert 1 == ldct["pixels_eco"]
    assert 10.0 == ldct["mae_dbz"]
    assert -10.0 == ldct["bias_dbz"]

# -------------------------------------------------------------------------------------
def test_calcula_metricas_mae_eco_perdido_custa_ate_o_limiar_de_eco():
    # eco de 40 dBZ observado, previsão sem eco (-32): erro = 40 - 10, não 72
    ldct = ov.calcula_metricas(_campo([]), _campo([(0, 0)]))

    assert 30.0 == ldct["mae_dbz"]
    assert -30.0 == ldct["bias_dbz"]

# < verifica_previsoes / grava_json >----------------------------------------------------

def test_verifica_previsoes_por_backend_mais_persistencia(tmp_path):
    lnp_obs = _campo([(1, 1)])
    lnp_zf = np.stack([_campo([(1, 1)]), _campo([(2, 2)])])

    ldct = ov.verifica_previsoes({"opencv": lnp_zf, "curto": lnp_zf[:1]}, _campo([(0, 0)]), lnp_obs, 2)

    # passo 2 previu (2,2) -> erro; "curto" não alcança o passo 2 -> omitido
    assert 0.0 == ldct["backends"]["opencv"]["limiares"]["36"]["csi"]
    assert "curto" not in ldct["backends"]
    assert 0.0 == ldct["persistencia"]["limiares"]["36"]["csi"]
    assert 2 == len(ov.formata_resumo(ldct))

    ov.grava_json(ldct, tmp_path / "v.json")
    assert 2 == json.loads((tmp_path / "v.json").read_text())["lead"]

# < FSS >--------------------------------------------------------------------------------

def test_fss_perfeito_deslocado_e_indefinido():
    lnp_cob = np.ones((30, 30), dtype=bool)
    lnp_obs = np.zeros((30, 30), dtype=bool)
    lnp_obs[10:14, 10:14] = True

    # previsão idêntica: 1 em qualquer escala
    assert 1.0 == ov.calcula_fss(lnp_obs, lnp_obs, lnp_cob, 1)

    # deslocada 2 pixels: ruim pixel a pixel, melhor numa escala maior
    lnp_prev = np.roll(lnp_obs, 2, axis=1)
    lf_fss_1 = ov.calcula_fss(lnp_prev, lnp_obs, lnp_cob, 1)
    lf_fss_11 = ov.calcula_fss(lnp_prev, lnp_obs, lnp_cob, 11)
    assert lf_fss_1 < lf_fss_11 < 1.0

    # sem evento em nenhum dos dois: indefinido
    lnp_vazio = np.zeros((30, 30), dtype=bool)
    assert ov.calcula_fss(lnp_vazio, lnp_vazio, lnp_cob, 5) is None

# -------------------------------------------------------------------------------------
def test_fss_ignora_eventos_fora_da_cobertura():
    lnp_obs_dbz = np.full((20, 20), -32.0)
    lnp_obs_dbz[:, :10] = np.nan            # metade fora da cobertura
    lnp_obs_dbz[5:8, 12:15] = 45.0

    lnp_prev_dbz = np.full((20, 20), -32.0)
    lnp_prev_dbz[5:8, 12:15] = 45.0
    lnp_prev_dbz[5:8, 2:5] = 45.0           # eco previsto fora da cobertura

    ldct = ov.calcula_metricas(lnp_prev_dbz, lnp_obs_dbz)

    assert 1.0 == ldct["limiares"]["36"]["fss"]["1"]
    assert ["1", "5", "11", "21"] == list(ldct["limiares"]["36"]["fss"])

# < the end >----------------------------------------------------------------------------
