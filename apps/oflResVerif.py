# -*- coding: utf-8 -*-
"""
Centro Logístico de Simulação Meteorológica
Copyright (c) 1995-2026, Instituto de Controle do Espaço Aéreo

oflResVerif

resumo da verificação acumulada: lê os <R>_<A>_verify.jsonl (uma linha por
verify.json, ver ofl_common.sh:acumula_verificacao) e mostra, para cada
grupo (par, lead, limiar de chuva, limiar de movimento), a habilidade de
cada backend e da persistência AGREGADA sobre todos os casos.

por que agregar assim:
  - CSI/POD/FAR vêm da SOMA das tabelas de contingência (acertos, perdas,
    falsos alarmes) de todos os casos, e não da média dos CSIs de cada
    rodada. A média dá o mesmo peso a um caso com 3 pixels de eco e a um
    com 3000, e um CSI de caso pequeno é quase só ruído;
  - intervalo de confiança por bootstrap dos CASOS (reamostra as rodadas
    com reposição e recalcula a soma): mostra se a diferença entre dois
    backends é maior que a variação de caso para caso;
  - ganho sobre a persistência (dCSI = CSI do backend - CSI da
    persistência) por bootstrap PAREADO -- os mesmos casos sorteados para
    os dois. É a pergunta que importa: "o backend agrega algo?". Um
    intervalo que não contém 0 é marcado com "*";
  - MAE/bias: média ponderada pelos pixels de eco de cada caso;
  - FSS: média simples dos casos (o verify.json não guarda as somas de que
    um FSS agregado precisaria).

casos repetidos (a mesma previsão verificada duas vezes no mesmo lead, ex.:
replay do ambiente de teste) entram uma vez só. Grupos com limiares
diferentes nunca se misturam: um caso com limiar de chuva 36 e outro com
20 não medem a mesma coisa.

$ python oflResVerif.py data/output/STI_250_verify.jsonl [outro.jsonl ...]
                        [--lead 1] [--amostras 1000] [--confianca 0.95]
                        [--semente 0] [--json resumo.json]

2026.nov  mlabru  FSS lido do topo das métricas (cls_common.nowcast.nwc_verify) ou,
                  nos verify.json anteriores, de limiares.<limiar>.fss
2026.nov  mlabru  initial version (Linux/Python)
"""
# < imports >----------------------------------------------------------------------------

# python library
import argparse
import json
import logging
import pathlib
import sys
import typing

# numPy
import numpy as np

# < constants >--------------------------------------------------------------------------

# nome da persistência no verify.json (a referência do dCSI)
CS_PERSISTENCIA = "persistencia"

# bootstrap: número de reamostragens, nível de confiança e semente (fixa:
# o mesmo arquivo dá sempre o mesmo intervalo)
CI_AMOSTRAS_PADRAO = 1000
CF_CONFIANCA_PADRAO = 0.95
CI_SEMENTE_PADRAO = 0

# códigos de saída
CI_SAIDA_OK = 0
CI_SAIDA_SEM_CASOS = 1

# < logging >----------------------------------------------------------------------------

# logger
M_LOG = logging.getLogger(__name__)
M_LOG.setLevel(logging.INFO)

# < tipos >------------------------------------------------------------------------------

class ChaveGrupo(typing.NamedTuple):
    """
    o que precisa ser igual para dois casos serem agregados juntos.
    """
    par: str
    lead: int
    limiar_dbz: typing.Optional[float]
    limiar_movimento_dbz: typing.Optional[float]


class Caso(typing.NamedTuple):
    """
    uma previsão verificada num lead: as métricas de cada avaliado
    (backends e persistência), como estão no verify.json.
    """
    grupo: ChaveGrupo
    referencia: typing.Optional[int]
    target: typing.Optional[int]
    avaliados: dict


class Intervalo(typing.NamedTuple):
    """
    estimativa agregada e o intervalo de confiança (None = indefinido).
    """
    valor: typing.Optional[float]
    inferior: typing.Optional[float]
    superior: typing.Optional[float]

# < leitura >----------------------------------------------------------------------------

def le_linhas_jsonl(fpth_arquivo: pathlib.Path) -> list:
    """
    lê um .jsonl (um verify.json por linha). Linha inválida é pulada com
    aviso -- uma passada interrompida não pode derrubar o resumo.

    :param fpth_arquivo: caminho do .jsonl

    :returns: lista de dicionários
    """
    llst_linhas = []

    for li_numero, ls_linha in enumerate(fpth_arquivo.read_text().splitlines(), start=1):
        if not ls_linha.strip():
            continue

        try:
            llst_linhas.append(json.loads(ls_linha))

        except json.JSONDecodeError as le_erro:
            M_LOG.warning(f"[!] {fpth_arquivo.name}:{li_numero} ignorada: {le_erro}")

    return llst_linhas

# -------------------------------------------------------------------------------------
def _nome_do_par(fdct_linha: dict, fs_reserva: str) -> str:
    """
    "<radar>_<alcance>" da linha, ou fs_reserva (nome do arquivo) se faltar.
    """
    if "radar" in fdct_linha and "alcance" in fdct_linha:
        return f"{fdct_linha['radar']}_{fdct_linha['alcance']}"

    return fs_reserva

# -------------------------------------------------------------------------------------
def _avaliados_do_lead(fdct_lead: dict) -> dict:
    """
    backends + persistência de um lead: nome -> métricas.
    """
    ldct_avaliados = dict(fdct_lead.get("backends", {}))

    if CS_PERSISTENCIA in fdct_lead:
        ldct_avaliados[CS_PERSISTENCIA] = fdct_lead[CS_PERSISTENCIA]

    return ldct_avaliados

# -------------------------------------------------------------------------------------
def extrai_casos(fdct_linha: dict, fs_par_reserva: str) -> list:
    """
    os casos de uma linha do .jsonl: um por lead de "por_lead" (modo
    operacional) ou só o do topo (modo por sequência, sem "por_lead").

    :param fdct_linha: um verify.json
    :param fs_par_reserva: nome do par se a linha não tiver radar/alcance

    :returns: lista de Caso
    """
    ls_par = _nome_do_par(fdct_linha, fs_par_reserva)

    ldct_leads = fdct_linha.get("por_lead")
    if not ldct_leads:
        ldct_leads = {str(fdct_linha.get("lead", 1)): fdct_linha}

    llst_casos = []

    for ls_lead, ldct_lead in ldct_leads.items():
        lt_grupo = ChaveGrupo(par=ls_par,
                              lead=int(ls_lead),
                              limiar_dbz=fdct_linha.get("limiar_dbz"),
                              limiar_movimento_dbz=fdct_linha.get("limiar_movimento_dbz"))

        llst_casos.append(Caso(grupo=lt_grupo,
                               referencia=ldct_lead.get("referencia"),
                               target=fdct_linha.get("target"),
                               avaliados=_avaliados_do_lead(ldct_lead)))
    return llst_casos

# -------------------------------------------------------------------------------------
def remove_repetidos(flst_casos: list) -> list:
    """
    a mesma previsão (referência) verificada contra o mesmo volume (target)
    no mesmo grupo entra uma vez só (a primeira).

    :param flst_casos: lista de Caso

    :returns: lista de Caso sem repetições, na mesma ordem
    """
    lset_vistos = set()
    llst_unicos = []

    for lt_caso in flst_casos:
        lt_chave = (lt_caso.grupo, lt_caso.referencia, lt_caso.target)

        if lt_chave in lset_vistos:
            continue

        lset_vistos.add(lt_chave)
        llst_unicos.append(lt_caso)

    return llst_unicos

# -------------------------------------------------------------------------------------
def agrupa_casos(flst_casos: list) -> dict:
    """
    :param flst_casos: lista de Caso

    :returns: ChaveGrupo -> lista de Caso
    """
    ldct_grupos = {}

    for lt_caso in flst_casos:
        ldct_grupos.setdefault(lt_caso.grupo, []).append(lt_caso)

    return ldct_grupos

# < contingência e bootstrap >-----------------------------------------------------------

def _razao_ou_none(ff_numerador: float, ff_denominador: float) -> typing.Optional[float]:
    """
    divisão que devolve None quando o denominador é zero.
    """
    if 0 == ff_denominador:
        return None

    return float(ff_numerador) / float(ff_denominador)

# -------------------------------------------------------------------------------------
def tabela_de_contingencia(flst_casos: list, fs_avaliado: str, fs_limiar: str) -> np.ndarray:
    """
    acertos, perdas e falsos alarmes de cada caso, para um avaliado e um
    limiar. Casos sem esse avaliado/limiar ficam de fora.

    :returns: array (casos, 3) de inteiros: [acertos, perdas, falsos]
    """
    llst_linhas = []

    for lt_caso in flst_casos:
        ldct_limiar = lt_caso.avaliados.get(fs_avaliado, {}).get("limiares", {}).get(fs_limiar)

        if ldct_limiar is None:
            continue

        llst_linhas.append([ldct_limiar["hits"], ldct_limiar["misses"],
                            ldct_limiar["false_alarms"]])

    return np.array(llst_linhas, dtype=np.int64).reshape(-1, 3)

# -------------------------------------------------------------------------------------
def csi_das_somas(fnp_somas: np.ndarray) -> np.ndarray:
    """
    CSI de somas [acertos, perdas, falsos] (última dimensão); NaN onde o
    denominador é zero.
    """
    lnp_denominador = fnp_somas[..., 0] + fnp_somas[..., 1] + fnp_somas[..., 2]

    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(lnp_denominador > 0, fnp_somas[..., 0] / lnp_denominador, np.nan)

# -------------------------------------------------------------------------------------
def sorteia_reamostragens(fi_num_casos: int, fi_amostras: int,
                          frng: np.random.Generator) -> np.ndarray:
    """
    índices de casos sorteados com reposição: (fi_amostras, fi_num_casos).
    """
    return frng.integers(0, fi_num_casos, size=(fi_amostras, fi_num_casos))


# -------------------------------------------------------------------------------------
def _percentis(fnp_valores: np.ndarray, ff_confianca: float) -> tuple:
    """
    limites do intervalo de confiança (percentis), ignorando NaN; (None,
    None) se não sobrar nenhum valor.
    """
    lnp_finitos = fnp_valores[np.isfinite(fnp_valores)]

    if 0 == lnp_finitos.size:
        return None, None

    lf_cauda = 100.0 * (1.0 - ff_confianca) / 2.0

    return (float(np.percentile(lnp_finitos, lf_cauda)),
            float(np.percentile(lnp_finitos, 100.0 - lf_cauda)))

# -------------------------------------------------------------------------------------
def csi_agregado(fnp_tabela: np.ndarray, fnp_indices: np.ndarray,
                 ff_confianca: float) -> Intervalo:
    """
    CSI da soma das tabelas, com o intervalo do bootstrap.

    :param fnp_tabela: (casos, 3), de tabela_de_contingencia
    :param fnp_indices: (amostras, casos), de sorteia_reamostragens
    :param ff_confianca: nível de confiança (ex.: 0.95)

    :returns: Intervalo
    """
    if 0 == fnp_tabela.shape[0]:
        return Intervalo(None, None, None)

    lf_csi = float(csi_das_somas(fnp_tabela.sum(axis=0)))

    if np.isnan(lf_csi):
        return Intervalo(None, None, None)

    lnp_csi_amostras = csi_das_somas(fnp_tabela[fnp_indices].sum(axis=1))
    lf_inferior, lf_superior = _percentis(lnp_csi_amostras, ff_confianca)

    return Intervalo(lf_csi, lf_inferior, lf_superior)

# -------------------------------------------------------------------------------------
def _tem_limiar(ft_caso: Caso, fs_avaliado: str, fs_limiar: str) -> bool:
    """
    o caso tem métricas deste avaliado neste limiar?
    """
    return fs_limiar in ft_caso.avaliados.get(fs_avaliado, {}).get("limiares", {})

# -------------------------------------------------------------------------------------
def ganho_sobre_persistencia(flst_casos: list, fs_avaliado: str, fs_limiar: str,
                             fi_amostras: int, ff_confianca: float,
                             frng: np.random.Generator) -> Intervalo:
    """
    dCSI = CSI(backend) - CSI(persistência), só nos casos em que os dois
    foram avaliados, com bootstrap PAREADO (o mesmo sorteio para os dois).

    :returns: Intervalo (None se não houver caso comum ou CSI indefinido)
    """
    llst_comuns = []

    for lt_caso in flst_casos:
        if _tem_limiar(lt_caso, fs_avaliado, fs_limiar) and \
           _tem_limiar(lt_caso, CS_PERSISTENCIA, fs_limiar):
            llst_comuns.append(lt_caso)

    if not llst_comuns:
        return Intervalo(None, None, None)

    # mesma ordem de casos nas duas tabelas: a linha i é o mesmo caso
    lnp_backend = tabela_de_contingencia(llst_comuns, fs_avaliado, fs_limiar)
    lnp_persistencia = tabela_de_contingencia(llst_comuns, CS_PERSISTENCIA, fs_limiar)

    lf_ganho = float(csi_das_somas(lnp_backend.sum(axis=0)) -
                     csi_das_somas(lnp_persistencia.sum(axis=0)))

    if np.isnan(lf_ganho):
        return Intervalo(None, None, None)

    lnp_indices = sorteia_reamostragens(lnp_backend.shape[0], fi_amostras, frng)
    lnp_ganhos = (csi_das_somas(lnp_backend[lnp_indices].sum(axis=1)) -
                  csi_das_somas(lnp_persistencia[lnp_indices].sum(axis=1)))

    lf_inferior, lf_superior = _percentis(lnp_ganhos, ff_confianca)

    return Intervalo(lf_ganho, lf_inferior, lf_superior)

# < métricas contínuas e FSS >-----------------------------------------------------------

def media_ponderada_pelo_eco(flst_casos: list, fs_avaliado: str,
                             fs_chave: str) -> typing.Optional[float]:
    """
    média de "mae_dbz" ou "bias_dbz" ponderada por "pixels_eco".
    """
    lf_soma = 0.0
    li_pixels = 0

    for lt_caso in flst_casos:
        ldct_metricas = lt_caso.avaliados.get(fs_avaliado)

        if ldct_metricas is None or ldct_metricas.get(fs_chave) is None:
            continue

        lf_soma += ldct_metricas[fs_chave] * ldct_metricas["pixels_eco"]
        li_pixels += ldct_metricas["pixels_eco"]

    return _razao_ou_none(lf_soma, li_pixels)

# -------------------------------------------------------------------------------------
def _fss_por_escala(fdct_metricas: dict, fs_limiar: str) -> typing.Optional[dict]:
    """
    FSS de um limiar, por escala, nas métricas de um avaliado: no topo ("fss", formato
    de cls_common.nowcast.nwc_verify desde 2026.nov) ou, nos verify.json anteriores, em
    limiares.<limiar>.fss.

    :returns: escala -> FSS, ou None se o limiar não foi avaliado
    """
    ldct_topo = fdct_metricas.get("fss", {}).get(fs_limiar)

    if ldct_topo is not None:
        return ldct_topo

    ldct_limiar = fdct_metricas.get("limiares", {}).get(fs_limiar)

    if ldct_limiar is None:
        return None

    return ldct_limiar.get("fss", {})

# -------------------------------------------------------------------------------------
def fss_medio(flst_casos: list, fs_avaliado: str, fs_limiar: str) -> dict:
    """
    FSS médio dos casos, por escala (os None de cada caso ficam de fora). Lê os dois
    formatos do verify.json (_fss_por_escala). As escalas (1/5/11/21 km) são as mesmas
    antes e depois de 2026.nov; só a fração na borda da cobertura passou a ser
    mascarada, então casos antigos e novos diferem pouco, e só perto da borda.

    :returns: escala (km, texto) -> média, ou None se nenhum caso definido
    """
    ldct_valores = {}

    for lt_caso in flst_casos:
        ldct_fss = _fss_por_escala(lt_caso.avaliados.get(fs_avaliado, {}), fs_limiar)

        if ldct_fss is None:
            continue

        for ls_escala, lf_fss in ldct_fss.items():
            ldct_valores.setdefault(ls_escala, [])

            if lf_fss is not None:
                ldct_valores[ls_escala].append(lf_fss)

    ldct_medias = {}

    for ls_escala, llst_valores in ldct_valores.items():
        ldct_medias[ls_escala] = None

        if llst_valores:
            ldct_medias[ls_escala] = float(np.mean(llst_valores))

    return ldct_medias

# < resumo de um grupo >-----------------------------------------------------------------

def lista_avaliados(flst_casos: list) -> list:
    """
    nomes dos avaliados do grupo: backends em ordem alfabética, persistência
    por último (a referência).
    """
    lset_nomes = set()

    for lt_caso in flst_casos:
        lset_nomes.update(lt_caso.avaliados)

    llst_backends = sorted(lset_nomes - {CS_PERSISTENCIA})

    if CS_PERSISTENCIA in lset_nomes:
        llst_backends.append(CS_PERSISTENCIA)

    return llst_backends

# -------------------------------------------------------------------------------------
def lista_limiares(flst_casos: list) -> list:
    """
    limiares (texto, como no verify.json) presentes no grupo, em ordem
    numérica.
    """
    lset_limiares = set()

    for lt_caso in flst_casos:
        for ldct_metricas in lt_caso.avaliados.values():
            lset_limiares.update(ldct_metricas.get("limiares", {}))

    return sorted(lset_limiares, key=float)

# -------------------------------------------------------------------------------------
def resume_avaliado(flst_casos: list, fs_avaliado: str, fs_limiar: str,
                    fi_amostras: int, ff_confianca: float, frng: np.random.Generator) -> dict:
    """
    tudo o que a tabela mostra para um avaliado num limiar.

    :returns: {"casos", "acertos", "perdas", "falsos_alarmes", "csi",
               "pod", "far", "ganho_csi", "mae_dbz", "bias_dbz", "fss"}
               (csi e ganho_csi: {"valor", "inferior", "superior"})
    """
    lnp_tabela = tabela_de_contingencia(flst_casos, fs_avaliado, fs_limiar)
    lnp_somas = lnp_tabela.sum(axis=0)

    lnp_indices = sorteia_reamostragens(max(1, lnp_tabela.shape[0]), fi_amostras, frng)
    lt_csi = csi_agregado(lnp_tabela, lnp_indices, ff_confianca)

    lt_ganho = Intervalo(None, None, None)
    if CS_PERSISTENCIA != fs_avaliado:
        lt_ganho = ganho_sobre_persistencia(flst_casos, fs_avaliado, fs_limiar,
                                            fi_amostras, ff_confianca, frng)

    li_acertos, li_perdas, li_falsos = (int(lnp_somas[0]), int(lnp_somas[1]),
                                        int(lnp_somas[2]))

    return {"casos": int(lnp_tabela.shape[0]),
            "acertos": li_acertos,
            "perdas": li_perdas,
            "falsos_alarmes": li_falsos,
            "csi": lt_csi._asdict(),
            "pod": _razao_ou_none(li_acertos, li_acertos + li_perdas),
            "far": _razao_ou_none(li_falsos, li_acertos + li_falsos),
            "ganho_csi": lt_ganho._asdict(),
            "mae_dbz": media_ponderada_pelo_eco(flst_casos, fs_avaliado, "mae_dbz"),
            "bias_dbz": media_ponderada_pelo_eco(flst_casos, fs_avaliado, "bias_dbz"),
            "fss": fss_medio(flst_casos, fs_avaliado, fs_limiar)}

# -------------------------------------------------------------------------------------
def resume_grupo(fs_grupo: ChaveGrupo, flst_casos: list, fi_amostras: int,
                 ff_confianca: float, fi_semente: int) -> dict:
    """
    resumo de um grupo: por limiar, por avaliado (resume_avaliado).

    a semente é fixa por grupo: rodar de novo dá o mesmo intervalo.

    :returns: {"par", "lead", "limiar_dbz", "limiar_movimento_dbz", "casos",
               "limiares": {"36": {nome: resumo}}}
    """
    lrng = np.random.default_rng(fi_semente)

    ldct_limiares = {}

    for ls_limiar in lista_limiares(flst_casos):
        ldct_avaliados = {}

        for ls_avaliado in lista_avaliados(flst_casos):
            ldct_avaliados[ls_avaliado] = resume_avaliado(flst_casos, ls_avaliado, ls_limiar,
                                                          fi_amostras, ff_confianca, lrng)
        ldct_limiares[ls_limiar] = ldct_avaliados

    ldct_resumo = fs_grupo._asdict()
    ldct_resumo["casos"] = len(flst_casos)
    ldct_resumo["limiares"] = ldct_limiares

    return ldct_resumo

# < saída >------------------------------------------------------------------------------

def _formata(fx_valor: typing.Optional[float], fs_formato: str=".2f") -> str:
    """
    número formatado, ou "-" se None.
    """
    if fx_valor is None:
        return "-"

    return format(fx_valor, fs_formato)

# -------------------------------------------------------------------------------------
def _formata_intervalo(fdct_intervalo: dict, fv_com_sinal: bool=False) -> str:
    """
    "0.42 [0.35,0.49]", com "*" quando o intervalo não contém 0 (só para
    o ganho, fv_com_sinal).
    """
    ls_formato = "+.2f" if fv_com_sinal else ".2f"

    if fdct_intervalo["valor"] is None:
        return "-"

    ls_texto = (f"{_formata(fdct_intervalo['valor'], ls_formato)} "
                f"[{_formata(fdct_intervalo['inferior'], ls_formato)},"
                f"{_formata(fdct_intervalo['superior'], ls_formato)}]")

    if not fv_com_sinal or fdct_intervalo["inferior"] is None:
        return ls_texto

    if fdct_intervalo["inferior"] > 0.0 or fdct_intervalo["superior"] < 0.0:
        return ls_texto + "*"

    return ls_texto

# -------------------------------------------------------------------------------------
def formata_grupo(fdct_resumo: dict, ff_confianca: float) -> list:
    """
    linhas de texto da tabela de um grupo.
    """
    llst_linhas = [f"{fdct_resumo['par']}  lead +{fdct_resumo['lead']}  "
                   f"limiar {_formata(fdct_resumo['limiar_dbz'], 'g')} dBZ  "
                   f"movimento {_formata(fdct_resumo['limiar_movimento_dbz'], 'g')} dBZ  "
                   f"({fdct_resumo['casos']} caso(s); IC {ff_confianca:.0%})"]

    for ls_limiar, ldct_avaliados in fdct_resumo["limiares"].items():
        llst_linhas.append(f"  >= {ls_limiar} dBZ   {'casos':>5}  {'CSI [IC]':<19}"
                           f"{'POD':>5} {'FAR':>5}  {'dCSI vs persist. [IC]':<24}"
                           f"{'MAE':>5} {'bias':>6}")

        for ls_nome, ldct in ldct_avaliados.items():
            llst_linhas.append(f"  {ls_nome:<13}{ldct['casos']:>5}  "
                               f"{_formata_intervalo(ldct['csi']):<19}"
                               f"{_formata(ldct['pod']):>5} {_formata(ldct['far']):>5}  "
                               f"{_formata_intervalo(ldct['ganho_csi'], True):<24}"
                               f"{_formata(ldct['mae_dbz'], '.1f'):>5} "
                               f"{_formata(ldct['bias_dbz'], '+.1f'):>6}")
    return llst_linhas

# < argumentos e main >------------------------------------------------------------------

def arg_parse() -> argparse.Namespace:
    """
    lê os argumentos da linha de comando.

    :returns: argumentos lidos
    """
    lparser = argparse.ArgumentParser(
        description="Resumo da verificação acumulada (*_verify.jsonl): CSI/POD/FAR da soma "
                    "das tabelas de contingência, com intervalo de confiança (bootstrap) e "
                    "ganho sobre a persistência")

    lparser.add_argument("arquivos", nargs="+", type=pathlib.Path,
                         help="arquivos <R>_<A>_verify.jsonl")
    lparser.add_argument("--lead", type=int, default=None,
                         help="só este lead (passos); padrão: todos")
    lparser.add_argument("--amostras", type=int, default=CI_AMOSTRAS_PADRAO,
                         help=f"reamostragens do bootstrap (padrão {CI_AMOSTRAS_PADRAO})")
    lparser.add_argument("--confianca", type=float, default=CF_CONFIANCA_PADRAO,
                         help=f"nível do intervalo de confiança (padrão {CF_CONFIANCA_PADRAO})")
    lparser.add_argument("--semente", type=int, default=CI_SEMENTE_PADRAO,
                         help="semente do bootstrap (resultado reproduzível)")
    lparser.add_argument("--json", type=pathlib.Path, default=None,
                         help="grava também o resumo em JSON neste arquivo")

    largs = lparser.parse_args()

    if largs.amostras < 1:
        lparser.error("--amostras deve ser >= 1")

    if not 0.0 < largs.confianca < 1.0:
        lparser.error("--confianca deve estar entre 0 e 1")

    return largs

# -------------------------------------------------------------------------------------
def carrega_casos(flst_arquivos: list, fi_lead: typing.Optional[int]) -> list:
    """
    todos os casos dos arquivos (sem repetidos), filtrados pelo lead.

    :returns: lista de Caso
    """
    llst_casos = []

    for lpth_arquivo in flst_arquivos:
        if not lpth_arquivo.exists():
            M_LOG.warning(f"[!] {lpth_arquivo} não existe; ignorado.")
            continue

        ls_par_reserva = lpth_arquivo.name.replace("_verify.jsonl", "")

        for ldct_linha in le_linhas_jsonl(lpth_arquivo):
            llst_casos.extend(extrai_casos(ldct_linha, ls_par_reserva))

    if fi_lead is not None:
        llst_casos = [lt_caso for lt_caso in llst_casos if fi_lead == lt_caso.grupo.lead]

    return remove_repetidos(llst_casos)

# -------------------------------------------------------------------------------------
def _ordem_do_grupo(ft_grupo: ChaveGrupo) -> tuple:
    """
    chave de ordenação: par, lead, limiares (None primeiro).
    """
    return (ft_grupo.par, ft_grupo.lead,
            -1e9 if ft_grupo.limiar_dbz is None else ft_grupo.limiar_dbz,
            -1e9 if ft_grupo.limiar_movimento_dbz is None else ft_grupo.limiar_movimento_dbz)

# -------------------------------------------------------------------------------------
def main() -> int:
    """
    lê os .jsonl, agrega por grupo e imprime (e, com --json, grava) o resumo.

    :returns: CI_SAIDA_OK, ou CI_SAIDA_SEM_CASOS se não houver caso algum
    """
    largs = arg_parse()

    llst_casos = carrega_casos(largs.arquivos, largs.lead)

    if not llst_casos:
        M_LOG.error("[x] nenhum caso de verificação nos arquivos dados.")
        return CI_SAIDA_SEM_CASOS

    ldct_grupos = agrupa_casos(llst_casos)

    llst_resumos = []

    for lt_grupo in sorted(ldct_grupos, key=_ordem_do_grupo):
        ldct_resumo = resume_grupo(lt_grupo, ldct_grupos[lt_grupo], largs.amostras,
                                   largs.confianca, largs.semente)
        llst_resumos.append(ldct_resumo)

        for ls_linha in formata_grupo(ldct_resumo, largs.confianca):
            print(ls_linha)
        print()

    print("dCSI com * = o intervalo não contém 0 (diferença maior que a variação entre casos).")

    if largs.json is not None:
        largs.json.write_text(json.dumps(llst_resumos, indent=2, ensure_ascii=False))

    return CI_SAIDA_OK

# -------------------------------------------------------------------------------------
# this is the bootstrap process

if "__main__" == __name__:
    # logger
    logging.basicConfig(level=logging.INFO)

    # run
    sys.exit(main())

# < the end >----------------------------------------------------------------------------
