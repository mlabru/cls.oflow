# -*- coding: utf-8 -*-
"""
Centro Logístico de Simulação Meteorológica
Copyright (c) 1995-2026, Instituto de Controle do Espaço Aéreo

test_oflResVerif

testes do resumo da verificação acumulada (oflResVerif): leitura dos
.jsonl, casos por lead, agregação pela soma das tabelas, bootstrap e ganho
sobre a persistência.

2026.nov  mlabru  initial version (Linux/Python)
"""
# < imports >----------------------------------------------------------------------------

# python library
import json
import sys

# numPy
import numpy as np

# pytest
import pytest

# model
import oflResVerif as orv

# < helpers >----------------------------------------------------------------------------

def _limiar(fi_acertos: int, fi_perdas: int, fi_falsos: int, ff_fss: float=0.5) -> dict:
    """
    métricas de um limiar como no verify.json.
    """
    return {"hits": fi_acertos, "misses": fi_perdas, "false_alarms": fi_falsos,
            "fss": {"1": ff_fss, "5": None}}


def _metricas(ft_tabela: tuple, fi_pixels_eco: int=10, ff_mae: float=2.0) -> dict:
    """
    métricas de um avaliado com um limiar "36".
    """
    return {"limiares": {"36": _limiar(*ft_tabela)}, "pixels_eco": fi_pixels_eco,
            "mae_dbz": ff_mae, "bias_dbz": -ff_mae}


def _lead(fi_referencia: int, ft_backend: tuple, ft_persistencia: tuple) -> dict:
    """
    um lead de por_lead: um backend (opencv) + persistência.
    """
    return {"lead": 1, "referencia": fi_referencia,
            "backends": {"opencv": _metricas(ft_backend)},
            "persistencia": _metricas(ft_persistencia)}


def _linha_operacional(fi_target: int, fdct_leads: dict, ff_limiar: float=36.0) -> dict:
    """
    uma linha do .jsonl no modo operacional.
    """
    ldct = dict(next(iter(fdct_leads.values())))
    ldct.update({"radar": "STI", "alcance": 250, "limiar_dbz": ff_limiar,
                 "limiar_movimento_dbz": 20.0, "target": fi_target, "por_lead": fdct_leads,
                 "modo": "operacional"})
    return ldct


def _grava_jsonl(fpth, flst_linhas: list, fv_lixo: bool=False):
    """
    grava as linhas (uma por linha, como o acumula_verificacao).
    """
    llst_texto = [json.dumps(ldct) for ldct in flst_linhas]

    if fv_lixo:
        llst_texto.append("{quebrado")

    fpth.write_text("\n".join(llst_texto) + "\n")
    return fpth

# < extração dos casos >-----------------------------------------------------------------

def test_extrai_casos_um_por_lead_no_modo_operacional():
    ldct = _linha_operacional(1200, {"1": _lead(600, (1, 0, 0), (0, 1, 0)),
                                     "2": _lead(0, (1, 0, 0), (0, 1, 0))})

    llst = orv.extrai_casos(ldct, "x")

    assert [1, 2] == sorted(lt.grupo.lead for lt in llst)
    assert {"STI_250"} == {lt.grupo.par for lt in llst}
    assert {(36.0, 20.0)} == {(lt.grupo.limiar_dbz, lt.grupo.limiar_movimento_dbz)
                              for lt in llst}
    assert {"opencv", "persistencia"} == set(llst[0].avaliados)

# -------------------------------------------------------------------------------------
def test_extrai_casos_modo_sequencia_usa_o_topo():
    ldct = _lead(600, (1, 0, 0), (0, 1, 0))
    ldct.update({"lead": 1, "target": 1200, "limiar_dbz": 36.0})

    llst = orv.extrai_casos(ldct, "CGU_400")

    assert 1 == len(llst)
    # sem radar/alcance na linha: o nome do arquivo
    assert "CGU_400" == llst[0].grupo.par
    # linhas antigas, sem limiar de movimento
    assert llst[0].grupo.limiar_movimento_dbz is None

# -------------------------------------------------------------------------------------
def test_remove_repetidos():
    ldct = _linha_operacional(1200, {"1": _lead(600, (1, 0, 0), (0, 1, 0))})

    llst = orv.remove_repetidos(orv.extrai_casos(ldct, "x") * 2)

    assert 1 == len(llst)

# -------------------------------------------------------------------------------------
def test_linha_quebrada_e_ignorada(tmp_path, caplog):
    lpth = _grava_jsonl(tmp_path / "STI_250_verify.jsonl",
                        [_linha_operacional(1200, {"1": _lead(600, (1, 0, 0), (0, 1, 0))})],
                        fv_lixo=True)

    assert 1 == len(orv.le_linhas_jsonl(lpth))
    assert "ignorada" in caplog.text

# < agregação >--------------------------------------------------------------------------

def test_csi_agregado_e_da_soma_e_nao_da_media():
    # caso pequeno perfeito (CSI 1) + caso grande todo perdido (CSI 0): a
    # média seria 0,5; a soma dá 1/100
    lnp_tabela = np.array([[1, 0, 0], [0, 99, 0]])
    lnp_indices = orv.sorteia_reamostragens(2, 200, np.random.default_rng(0))

    lt = orv.csi_agregado(lnp_tabela, lnp_indices, 0.95)

    assert 0.01 == pytest.approx(lt.valor)
    assert lt.inferior <= lt.valor <= lt.superior

# -------------------------------------------------------------------------------------
def test_csi_agregado_indefinido():
    lnp_indices = orv.sorteia_reamostragens(1, 10, np.random.default_rng(0))

    assert orv.Intervalo(None, None, None) == orv.csi_agregado(np.zeros((0, 3)), lnp_indices,
                                                               0.95)
    assert orv.Intervalo(None, None, None) == orv.csi_agregado(np.zeros((1, 3)), lnp_indices,
                                                               0.95)

# -------------------------------------------------------------------------------------
def test_ganho_sobre_persistencia_pareado():
    # backend melhor que a persistência em todos os casos
    llst_casos = []
    for li in range(20):
        ldct = _linha_operacional(1200 + li * 600,
                                  {"1": _lead(600 + li * 600, (8, 2, 0), (4, 6, 0))})
        llst_casos.extend(orv.extrai_casos(ldct, "x"))

    lt = orv.ganho_sobre_persistencia(llst_casos, "opencv", "36", 300, 0.95,
                                      np.random.default_rng(0))

    assert 0.4 == pytest.approx(lt.valor)
    # todos os casos iguais: o intervalo não tem largura e não contém 0
    assert lt.inferior > 0.0
    assert "*" in orv._formata_intervalo(lt._asdict(), True)

# -------------------------------------------------------------------------------------
def test_ganho_so_nos_casos_com_os_dois():
    ldct_com = _linha_operacional(1200, {"1": _lead(600, (5, 5, 0), (5, 5, 0))})
    ldct_sem_backend = _linha_operacional(1800, {"1": _lead(1200, (0, 0, 0), (0, 10, 0))})
    del ldct_sem_backend["por_lead"]["1"]["backends"]["opencv"]

    llst_casos = orv.extrai_casos(ldct_com, "x") + orv.extrai_casos(ldct_sem_backend, "x")

    lt = orv.ganho_sobre_persistencia(llst_casos, "opencv", "36", 50, 0.95,
                                      np.random.default_rng(0))

    # o caso sem backend (persistência ruim) não entra: ganho 0
    assert 0.0 == pytest.approx(lt.valor)

# -------------------------------------------------------------------------------------
def test_mae_ponderado_pelos_pixels_de_eco():
    ldct_a = _linha_operacional(1200, {"1": _lead(600, (1, 0, 0), (1, 0, 0))})
    ldct_a["por_lead"]["1"]["backends"]["opencv"].update({"pixels_eco": 1, "mae_dbz": 10.0})
    ldct_b = _linha_operacional(1800, {"1": _lead(1200, (1, 0, 0), (1, 0, 0))})
    ldct_b["por_lead"]["1"]["backends"]["opencv"].update({"pixels_eco": 3, "mae_dbz": 2.0})

    llst = orv.extrai_casos(ldct_a, "x") + orv.extrai_casos(ldct_b, "x")

    assert 4.0 == pytest.approx(orv.media_ponderada_pelo_eco(llst, "opencv", "mae_dbz"))

# -------------------------------------------------------------------------------------
def test_fss_medio_ignora_none():
    llst = orv.extrai_casos(_linha_operacional(1200, {"1": _lead(600, (1, 0, 0),
                                                                 (1, 0, 0))}), "x")

    assert {"1": 0.5, "5": None} == orv.fss_medio(llst, "opencv", "36")

# -------------------------------------------------------------------------------------
def test_grupos_com_limiares_diferentes_nao_se_misturam():
    ldct_36 = _linha_operacional(1200, {"1": _lead(600, (1, 0, 0), (1, 0, 0))}, 36.0)
    ldct_20 = _linha_operacional(1800, {"1": _lead(1200, (1, 0, 0), (1, 0, 0))}, 20.0)

    ldct_grupos = orv.agrupa_casos(orv.extrai_casos(ldct_36, "x") +
                                   orv.extrai_casos(ldct_20, "x"))

    assert 2 == len(ldct_grupos)

# -------------------------------------------------------------------------------------
def test_persistencia_por_ultimo():
    llst = orv.extrai_casos(_linha_operacional(1200, {"1": _lead(600, (1, 0, 0),
                                                                 (1, 0, 0))}), "x")
    llst[0].avaliados["alpha"] = llst[0].avaliados["opencv"]

    assert ["alpha", "opencv", "persistencia"] == orv.lista_avaliados(llst)

# < main >-------------------------------------------------------------------------------

def test_main_imprime_e_grava_json(tmp_path, monkeypatch, capsys):
    llst_linhas = []
    for li in range(5):
        llst_linhas.append(_linha_operacional(1200 + li * 600,
                                              {"1": _lead(600 + li * 600, (8, 2, 0), (4, 6, 0)),
                                               "2": _lead(li * 600, (6, 4, 0), (2, 8, 0))}))
    lpth = _grava_jsonl(tmp_path / "STI_250_verify.jsonl", llst_linhas)
    lpth_json = tmp_path / "resumo.json"

    monkeypatch.setattr(sys, "argv", ["oflResVerif.py", str(lpth), "--amostras", "100",
                                      "--json", str(lpth_json)])

    assert orv.CI_SAIDA_OK == orv.main()

    ls_saida = capsys.readouterr().out
    assert "STI_250  lead +1" in ls_saida
    assert "STI_250  lead +2" in ls_saida

    llst_resumo = json.loads(lpth_json.read_text())
    assert [1, 2] == [ldct["lead"] for ldct in llst_resumo]
    ldct_opencv = llst_resumo[0]["limiares"]["36"]["opencv"]
    assert 5 == ldct_opencv["casos"]
    assert 0.8 == pytest.approx(ldct_opencv["csi"]["valor"])
    assert 0.4 == pytest.approx(ldct_opencv["ganho_csi"]["valor"])

# -------------------------------------------------------------------------------------
def test_main_filtro_de_lead_e_sem_casos(tmp_path, monkeypatch):
    lpth = _grava_jsonl(tmp_path / "STI_250_verify.jsonl",
                        [_linha_operacional(1200, {"1": _lead(600, (1, 0, 0), (1, 0, 0))})])

    monkeypatch.setattr(sys, "argv", ["oflResVerif.py", str(lpth), "--lead", "3"])

    assert orv.CI_SAIDA_SEM_CASOS == orv.main()

# -------------------------------------------------------------------------------------
@pytest.mark.parametrize("flst_args", [["--amostras", "0"], ["--confianca", "1.5"]])
def test_arg_parse_recusa_valores_invalidos(tmp_path, monkeypatch, flst_args):
    monkeypatch.setattr(sys, "argv", ["oflResVerif.py", str(tmp_path / "x.jsonl")] + flst_args)

    with pytest.raises(SystemExit):
        orv.arg_parse()

# -------------------------------------------------------------------------------------
def test_fss_medio_le_o_formato_novo_e_o_antigo():
    # novo (cls_common.nowcast.nwc_verify): "fss" no topo; antigo: limiares.<lim>.fss.
    # Um histórico que atravessa 2026.nov tem os dois, e a média junta ambos
    ldct_novo = {"fss": {"36": {"5": 0.8}}, "limiares": {"36": {}}}
    ldct_antigo = {"limiares": {"36": {"fss": {"5": 0.4}}}}

    assert {"5": 0.8} == orv._fss_por_escala(ldct_novo, "36")
    assert {"5": 0.4} == orv._fss_por_escala(ldct_antigo, "36")
    assert orv._fss_por_escala(ldct_antigo, "30") is None

    llst_casos = [orv.Caso(None, None, None, {"opencv": ldct}) for ldct in
                  (ldct_novo, ldct_antigo)]
    assert {"5": pytest.approx(0.6)} == orv.fss_medio(llst_casos, "opencv", "36")

# < the end >----------------------------------------------------------------------------
