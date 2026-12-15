# -*- coding: utf-8 -*-
"""
Centro Logístico de Simulação Meteorológica
Copyright (c) 1995-2026, Instituto de Controle do Espaço Aéreo

oflMain

gera a previsão de curto prazo (nowcast) de UM par radar/alcance, com os
três backends de optical flow (pysteps, rainymotion, opencv) rodando em
paralelo, a partir de CAPPIs já prontos (catálogo SQLite + .npy, gerados
pelo pipeline do 27.nowcast/cls.nowcast).

dois modos de escolher as entradas:
  - operacional (--operacional / --ultima-entrada): os 4 CAPPIs OBSERVADOS
    mais recentes de cappi_products, com espaçamento conferido -- a previsão
    parte do último volume observado. É o modo do ofl_run.sh;
  - por sequência (padrão / --target): uma linha de sequences (4 entradas +
    1 target observado), para reprocessar e verificar casos passados.

fluxo de main():
  1. busca a série de entrada (operacional) ou a sequência no catálogo;
  2. confere que os 4 .npy existem e os carrega (do mais antigo ao mais novo);
  3. busca a posição do radar e calcula o raio do mapa pela grade;
  4. grava <saida>/referencia.json (horário de referência, passo, ordem dos
     backends -- lido pelo oflMakGIF para o GIF montado) e roda cada backend
     disponível num processo próprio (multiprocessing): cada um grava
     <saida>/<backend>/<prefix>_NN.png e <prefix>.npy;
  5. com --verify, grava <saida>/verify.json: no modo por sequência, a
     previsão contra o target observado; no modo operacional (sem target),
     verificação TARDIA: as previsões das passadas anteriores guardadas no
     histórico (--historico-previsoes, ver nwc_historico) contra o volume
     mais novo, que acabou de ser observado -- um lead por previsão
     guardada (+1, +2, ... até o horizonte);
  6. com --historico-previsoes (modo operacional), guarda a previsão desta
     passada no histórico e apaga as que venceram.

código de saída: 0 se ao menos um backend concluiu; 2 se o modo operacional
não achou uma série válida (buraco ou volumes faltando -- não é falha
passageira); 1 nos demais erros.

$ python oflMain.py --radar CGU --alcance 400 [--catalog catalog.db]
                    [--cappi-dir ./data/cappi] [--saida ./teste] [-p nowcast]
                    [--preset nwc400v2] [--limiar-dbz 36]
                    [--limiar-movimento-dbz 20]
                    [--operacional [--ultima-entrada EPOCH]
                                   [--historico-previsoes DIR]]
                    [--quality-max 0] [--target EPOCH] [--verify]

2026.nov  mlabru  --limiar-movimento-dbz (padrão OFL_LIMIAR_MOVIMENTO_DBZ ou
                  20 dBZ): o movimento é estimado sobre o campo >= este
                  limiar e só o campo >= --limiar-dbz é extrapolado (ver
                  obc.aplica_limiares); gravado em referencia.json e
                  verify.json ("limiar_movimento_dbz"). Igual ao
                  --limiar-dbz = comportamento anterior.

2026.nov  mlabru  passo NOMINAL: a previsão sai sempre em passos de
                  CI_PASSO_PREVISAO_MINUTOS (10 min), e não mais no último
                  intervalo arredondado (7..13 min, conforme o volume
                  atrasasse); os backends recebem a duração real de cada
                  intervalo em passos nominais (calcula_intervalos_relativos,
                  TarefaBackend.intervalos_relativos) e normalizam o
                  movimento por ela. Verificação com o limiar de chuva:
                  persistência com o mesmo limiar e só os limiares >= ele
                  (ov.verifica_previsoes(..., ff_limiar_dbz)).

2026.nov  mlabru  painel de persistência no mosaico (ofl_persistencia, uma
                  tarefa a mais no Pool, só desenhada; referencia.json
                  ganha "paineis").

2026.nov  mlabru  os backends só calculam; os frames PNG são desenhados aqui
                  (executa_backend -> ofl_desenho), com a mesma paleta
                  para todos.

2026.nov  mlabru  modo operacional (--operacional/--ultima-entrada): entradas
                  lidas de cappi_products (os 4 volumes observados mais
                  recentes), sem o atraso de um volume das linhas de
                  sequences; código de saída 2 para série inválida;
                  verificação da previsão anterior (--previsao-anterior);
                  referencia.json ganha "preset" e "modo".

2026.nov  mlabru  --limiar-dbz (padrão OFL_LIMIAR_CHUVA_DBZ ou 36 dBZ):
                  limiar de chuva repassado aos backends; gravado em
                  referencia.json e verify.json ("limiar_dbz").

2026.nov  mlabru  verificação tardia de todos os leads: --previsao-anterior
                  (só a passada anterior, lead +1) virou
                  --historico-previsoes (ofl_historico); verify.json ganha
                  "por_lead" (o topo continua sendo o menor lead) e FSS.

2026.out  mlabru  grava <saida>/referencia.json para o GIF montado
                  (backends lado a lado) do oflMakGIF.

2026.out  mlabru  main() quebrada em funções de uma responsabilidade;
                  registro explícito de backends (MDCT_MODULOS_BACKEND), todos
                  com a mesma entrada gera_nowcast(); tarefas e resultados do
                  Pool como NamedTuple; removido o parâmetro de depuração
                  nunca usado (fv_debug).

2026.out  mlabru  dados reais do 27.nowcast (ambiente de teste 03.dat/tst):
                  caminho do CAPPI com preset (sequences.preset), -9999 ->
                  NaN, passo de tempo derivado da sequência (10 min nas
                  séries reais, não mais 5 fixo), raio do mapa derivado da
                  grade (nwc400v2 é ±300 km, não 400), filtros
                  --preset/--quality-max/--target e verificação opcional
                  (--verify) contra o volume observado "target" da
                  sequência (ofl_verify.py, grava <saida>/verify.json).
                  --mask e --shape removidos; --prefix nomeia os arquivos
                  de cada backend (padrão "nowcast").

2026.ago  mlabru  não lê mais arquivos .mvol brutos -- a conversão .mvol ->
                  CAPPI já é feita pelo pipeline do 27.nowcast, que cataloga
                  volumes/sequências prontas num SQLite (catalog.db). A
                  geometria do radar vem da tabela radar_sites. Sequência
                  de 4 CAPPIs de entrada.

2026.ago  mlabru  os três backends rodam em paralelo (um processo por
                  backend, via multiprocessing.Pool). Processos separados
                  evitam problemas de thread-safety do matplotlib/cartopy.
                  executa_backend() roda no processo filho e nunca propaga
                  exceção.

2026.jun  mlabru  passa a chamar os três backends de nowcast (pysteps,
                  rainymotion, opencv), cada um no seu subdiretório de
                  <saida>. Import de cada backend é opcional; falha de UM
                  backend não impede os demais.

2025.nov  mlabru  initial version (Linux/Python)
"""
# < imports >----------------------------------------------------------------------------

# python library
import argparse
import importlib
import logging
import multiprocessing as mp
import os
import pathlib
import sqlite3
import sys
import typing

# matplotlib sem tela (Agg) -- os frames só são salvos em arquivo. Precisa
# vir ANTES de importar os backends (eles importam pyplot). Com DISPLAY
# definido o matplotlib escolhia QtAgg, e o Qt (plugins do cv2) abortava
# dentro dos processos do Pool: o worker morria e o Pool esperava para
# sempre, até o timeout do shell. Um MPLBACKEND explícito ainda prevalece
# (ex.: MPLBACKEND=QtAgg para depurar com janela).
os.environ.setdefault("MPLBACKEND", "Agg")

# numPy
import numpy as np

# nowcast comum (pacote cls_common, repo cls.common, via CLS_PYLIB)
import cls_common.nowcast.nwc_backend_comum as obc
import cls_common.nowcast.nwc_catalog as oc
import cls_common.nowcast.nwc_desenho as ode
import cls_common.nowcast.nwc_historico as ofh
import cls_common.nowcast.nwc_verify as ov

# < constants >--------------------------------------------------------------------------

# backends de nowcast: nome -> módulo Python. Todo módulo listado aqui
# expõe gera_nowcast() (ver nwc_backend_comum). A ordem é a ordem do log.
# Ao adicionar um backend, incluí-lo também em OFL_BACKENDS (ofl_cfg.sh).
MDCT_MODULOS_BACKEND = {
    "pysteps": "work.ofl_pysteps",
    "rainymotion": "work.ofl_rainymotion",
    "opencv": "work.ofl_opencv",
}

# painéis extras do mosaico: nome -> módulo com o mesmo gera_nowcast(),
# rodados e desenhados como um backend, mas fora da verificação, do
# histórico e do código de saída. O nome casa com
# oflMakGIF.CS_PAINEL_PERSISTENCIA (sem GIF próprio, só no mosaico).
CS_PAINEL_PERSISTENCIA = "persistencia"

MDCT_MODULOS_PAINEL = {
    CS_PAINEL_PERSISTENCIA: "work.ofl_persistencia",
}

# número de passos previstos por backend (6 x 10 min = 1 hora)
CI_NUM_PASSOS_PREVISAO = 6

# passo da previsão (minutos): sempre o nominal das séries do 27.nowcast. O
# espaçamento real dos volumes (aceito em 600 ± 180 s) é compensado nos
# backends pelos intervalos relativos (calcula_intervalos_relativos)
CI_PASSO_PREVISAO_MINUTOS = oc.CI_PASSO_NOMINAL_SEGUNDOS // 60

# dados da execução para o GIF montado (lido pelo oflMakGIF) e para a
# verificação da passada seguinte (modo operacional)
CS_ARQUIVO_REFERENCIA = "referencia.json"

# códigos de saída (o ofl_common.sh trata o 2 como "nada a prever", não erro)
CI_SAIDA_OK = 0
CI_SAIDA_ERRO = 1
CI_SAIDA_SEM_SERIE_VALIDA = 2

# < logging >----------------------------------------------------------------------------

# logger
M_LOG = logging.getLogger(__name__)
M_LOG.setLevel(logging.INFO)

# < tipos >------------------------------------------------------------------------------

class TarefaBackend(typing.NamedTuple):
    """
    tudo o que um processo filho precisa para rodar um backend.
    """
    nome_backend: str
    refletividade_dbz: np.ndarray
    radar: obc.GeometriaRadar
    num_passos: int
    passo_minutos: int
    prefixo_saida: str
    limiar_dbz: float
    # duração de cada intervalo entre entradas, em passos nominais
    # (None = série regular; ver calcula_intervalos_relativos)
    intervalos_relativos: typing.Optional[tuple] = None
    # limiar do campo de movimento (None = o limiar de chuva)
    limiar_movimento_dbz: typing.Optional[float] = None


class ResultadoBackend(typing.NamedTuple):
    """
    o que um processo filho devolve (nunca uma exceção).
    """
    nome_backend: str
    sucesso: bool
    mensagem_erro: typing.Optional[str]

# < backends disponíveis >---------------------------------------------------------------

def _lista_backends_disponiveis() -> list:
    """
    tenta importar cada backend de MDCT_MODULOS_BACKEND. Se a biblioteca de
    um deles não estiver instalada nesta máquina, ele é pulado com um aviso
    -- os demais continuam funcionando.

    :returns: nomes dos backends importáveis, na ordem de MDCT_MODULOS_BACKEND
    """
    llst_disponiveis = []

    for ls_nome_backend, ls_modulo in MDCT_MODULOS_BACKEND.items():
        try:
            importlib.import_module(ls_modulo)

        except ImportError as le_erro:
            M_LOG.warning(f"[!] {ls_modulo} indisponível: {le_erro}")
            continue

        llst_disponiveis.append(ls_nome_backend)

    return llst_disponiveis


# calculado uma vez, ao importar este módulo
MLST_BACKENDS_DISPONIVEIS = _lista_backends_disponiveis()

# < execução de um backend (processo filho) >--------------------------------------------

def _grava_previsao(fnp_previsao_dbz: typing.Optional[np.ndarray], fs_prefixo_saida: str) -> None:
    """
    grava a previsão em dBZ em <prefixo>.npy, para a verificação no
    processo pai -- por arquivo, para não mandar arrays grandes de volta
    pelo Pool. None (backend não viu chuva) não grava nada.
    """
    if fnp_previsao_dbz is None:
        return

    np.save(f"{fs_prefixo_saida}.npy", np.asarray(fnp_previsao_dbz, dtype=np.float32))

# -------------------------------------------------------------------------------------
def _desenha_previsao(fnp_previsao_dbz: typing.Optional[np.ndarray],
                      ft_tarefa: TarefaBackend) -> None:
    """
    grava <prefixo>_NN.png, um por passo, com o desenho comum a todos os
    backends (nwc_desenho). None (backend não viu chuva) não desenha nada:
    o shell mostra "sem previsão" no lugar.
    """
    if fnp_previsao_dbz is None:
        return

    ode.salva_frames_da_previsao(fnp_previsao_dbz, ft_tarefa.radar, ft_tarefa.nome_backend,
                                 ft_tarefa.passo_minutos, ft_tarefa.prefixo_saida)

# -------------------------------------------------------------------------------------
def executa_backend(ft_tarefa: TarefaBackend) -> ResultadoBackend:
    """
    roda um backend (chamada pelo Pool, dentro do processo filho).

    o módulo do backend é importado aqui dentro, e não herdado do processo
    pai, para não depender de como o multiprocessing cria os filhos
    (fork/spawn).

    NUNCA propaga exceção: qualquer erro vira ResultadoBackend(sucesso=False),
    para que o Pool sempre complete todas as tarefas e o pai decida o que
    logar.

    :param ft_tarefa: entrada do backend

    :returns: nome, sucesso e mensagem de erro (None se sucesso)
    """
    ls_nome_backend = ft_tarefa.nome_backend

    try:
        ls_modulo = MDCT_MODULOS_BACKEND.get(ls_nome_backend,
                                             MDCT_MODULOS_PAINEL.get(ls_nome_backend))
        if ls_modulo is None:
            raise ValueError(f"backend desconhecido: {ls_nome_backend}")

        lmodulo_backend = importlib.import_module(ls_modulo)

        # diretório <saida>/<backend>/
        pathlib.Path(ft_tarefa.prefixo_saida).parent.mkdir(parents=True, exist_ok=True)

        lresultado = lmodulo_backend.gera_nowcast(
            ft_tarefa.refletividade_dbz, ft_tarefa.radar,
            fi_num_passos=ft_tarefa.num_passos,
            ff_limiar_dbz=ft_tarefa.limiar_dbz,
            ft_intervalos_relativos=ft_tarefa.intervalos_relativos,
            ff_limiar_movimento_dbz=ft_tarefa.limiar_movimento_dbz)

        # só os backends são verificados/guardados; um painel só é desenhado
        if ls_nome_backend in MDCT_MODULOS_BACKEND:
            _grava_previsao(lresultado.previsao_dbz, ft_tarefa.prefixo_saida)

        _desenha_previsao(lresultado.previsao_dbz, ft_tarefa)

        return ResultadoBackend(ls_nome_backend, True, None)

    # falha contida: não derruba os demais processos do Pool
    except Exception as le_erro:
        return ResultadoBackend(ls_nome_backend, False, str(le_erro))

# < argumentos >-------------------------------------------------------------------------

def arg_parse() -> argparse.Namespace:
    """
    lê os argumentos da linha de comando.

    --catalog e --cappi-dir têm como padrão as variáveis de ambiente
    OFL_CATALOG_DB e OFL_CAPPI_DIR (ver nwc_catalog).

    :returns: argumentos lidos
    """
    lparser = argparse.ArgumentParser(
        description="Gera previsão de curto prazo (nowcast via optical flow: "
                    "opencv, pysteps e rainymotion) a partir da sequência mais "
                    "recente catalogada para um radar/alcance")

    lparser.add_argument("-r", "--radar", type=str, required=True,
                         help="código do site de radar (ex: CGU)")
    lparser.add_argument("-a", "--alcance", type=int, required=True,
                         help="alcance em km (ex: 400)")
    lparser.add_argument("--catalog", type=str, default=oc.caminho_catalogo_padrao("OFL"),
                         help="caminho do catálogo SQLite")
    lparser.add_argument("--cappi-dir", type=str, default=oc.diretorio_cappi_padrao("OFL"),
                         help="diretório dos CAPPI (.npy)")
    lparser.add_argument("-p", "--prefix", type=str, default="nowcast",
                         help="prefixo dos frames (<prefix>_NN.png) e da previsão "
                              "(<prefix>.npy) de cada backend")
    lparser.add_argument("-s", "--saida", type=str, default="./data/cache/nowcast",
                         help="diretório de saída dos plots")
    lparser.add_argument("--preset", type=str, default=None,
                         help="preset do CAPPI (ex: nwc250v2); se omitido, qualquer um")
    # padrão em texto: o argparse aplica type=float também ao padrão, então
    # um OFL_LIMIAR_CHUVA_DBZ inválido vira uma mensagem de uso, não um traceback
    lparser.add_argument("--limiar-dbz", type=float,
                         default=os.environ.get("OFL_LIMIAR_CHUVA_DBZ",
                                                f"{obc.CF_LIMIAR_CHUVA_DBZ_PADRAO:g}"),
                         help="limiar de chuva (dBZ): abaixo dele o pixel não entra no "
                              "nowcast; padrão OFL_LIMIAR_CHUVA_DBZ ou "
                              f"{obc.CF_LIMIAR_CHUVA_DBZ_PADRAO:g}; <= -32 desliga")
    lparser.add_argument("--limiar-movimento-dbz", type=float,
                         default=os.environ.get("OFL_LIMIAR_MOVIMENTO_DBZ",
                                                f"{obc.CF_LIMIAR_MOVIMENTO_DBZ_PADRAO:g}"),
                         help="limiar do campo de movimento (dBZ): o optical flow usa os "
                              "pixels >= ele; só os >= --limiar-dbz são extrapolados. "
                              "Padrão OFL_LIMIAR_MOVIMENTO_DBZ ou "
                              f"{obc.CF_LIMIAR_MOVIMENTO_DBZ_PADRAO:g}; acima de "
                              "--limiar-dbz vale o --limiar-dbz (= um limiar só)")
    lparser.add_argument("--operacional", action="store_true",
                         help="entradas = os 4 CAPPIs observados mais recentes "
                              "(cappi_products), em vez de uma linha de sequences")
    lparser.add_argument("--ultima-entrada", type=int, default=None,
                         help="(implica --operacional) epoch UTC do volume mais novo "
                              "da série; se omitido, o mais recente do catálogo")
    lparser.add_argument("--historico-previsoes", type=str, default=None,
                         help="(modo operacional) diretório do histórico de previsões "
                              "do par: com --verify, as guardadas são verificadas contra "
                              "o volume mais novo; a desta passada é guardada lá")
    lparser.add_argument("--quality-max", type=int, default=None,
                         help="quality máximo da sequência "
                              "(0 = só observados, 1 = com interpolado)")
    lparser.add_argument("--target", type=int, default=None,
                         help="target (epoch UTC) da sequência; se omitido, a mais recente")
    lparser.add_argument("--verify", action="store_true",
                         help="verifica o nowcast contra o volume observado (target) "
                              "e grava verify.json")

    largs = lparser.parse_args()

    # acima do limiar de chuva não faz sentido (ver obc.resolve_limiar_de_movimento)
    largs.limiar_movimento_dbz = obc.resolve_limiar_de_movimento(largs.limiar_movimento_dbz,
                                                                 largs.limiar_dbz)

    if largs.ultima_entrada is not None:
        largs.operacional = True

    # filtros só da tabela sequences
    if largs.operacional and (largs.target is not None or largs.quality_max is not None):
        lparser.error("--target/--quality-max não se aplicam ao modo operacional")

    # o histórico é indexado pela última entrada observada: só faz sentido
    # no modo operacional
    if largs.historico_previsoes is not None and not largs.operacional:
        lparser.error("--historico-previsoes só se aplica ao modo operacional")

    return largs

# < passos de main() >-------------------------------------------------------------------

def busca_sequencia(fconexao: sqlite3.Connection,
                    fargs: argparse.Namespace) -> typing.Optional[dict]:
    """
    passo 1: busca a sequência a prever (a mais recente, ou a de --target).

    :param fconexao: conexão com o catálogo
    :param fargs: argumentos da linha de comando

    :returns: a sequência, ou None (já logado) se não houver
    """
    ldct_sequencia = oc.busca_sequencia_mais_recente(fconexao, fargs.radar, fargs.alcance,
                                                     fs_preset=fargs.preset,
                                                     fi_quality_maxima=fargs.quality_max,
                                                     fi_target=fargs.target)
    if ldct_sequencia is None:
        M_LOG.error(f"[x] nenhuma sequência catalogada para "
                    f"radar={fargs.radar} alcance={fargs.alcance} "
                    f"preset={fargs.preset} quality<={fargs.quality_max}.")

    return ldct_sequencia

# -------------------------------------------------------------------------------------
def busca_serie_operacional(fconexao: sqlite3.Connection,
                            fargs: argparse.Namespace) -> typing.Optional[dict]:
    """
    passo 1 (modo operacional): os CAPPIs observados mais recentes do par,
    com o espaçamento conferido.

    :param fconexao: conexão com o catálogo
    :param fargs: argumentos da linha de comando

    :returns: a série (mesmas chaves de uma sequência, target = None), ou
              None (já logado) se não houver série válida
    """
    ldct_serie = oc.busca_entradas_operacionais(fconexao, fargs.radar, fargs.alcance,
                                                fs_preset=fargs.preset,
                                                fi_ultima_entrada=fargs.ultima_entrada)
    if ldct_serie is None:
        M_LOG.warning(f"[!] nenhum CAPPI observado pronto para radar={fargs.radar} "
                      f"alcance={fargs.alcance} preset={fargs.preset}.")
        return None

    llst_timestamps = oc.lista_timestamps_de_entrada(ldct_serie)

    # --ultima-entrada pedida, mas esse volume não é observado/pronto
    if fargs.ultima_entrada is not None and llst_timestamps[-1] != fargs.ultima_entrada:
        M_LOG.warning(f"[!] volume {fargs.ultima_entrada} não é um CAPPI observado pronto "
                      f"(radar={fargs.radar} alcance={fargs.alcance}).")
        return None

    ls_motivo = oc.verifica_espacamento(llst_timestamps)

    if ls_motivo is not None:
        M_LOG.warning(f"[!] série de entrada inválida para radar={fargs.radar} "
                      f"alcance={fargs.alcance} (última entrada={llst_timestamps[-1]}): "
                      f"{ls_motivo}.")
        return None

    return ldct_serie

# -------------------------------------------------------------------------------------
def _loga_cappi_ausente(fconexao: sqlite3.Connection, fargs: argparse.Namespace,
                        fi_timestamp: int, fs_preset: typing.Optional[str],
                        fpth_procurado: pathlib.Path) -> None:
    """
    explica no log por que um CAPPI não foi encontrado: o caminho procurado
    e, se o catálogo souber, onde o 27.nowcast diz tê-lo gravado. Raízes
    diferentes indicam --cappi-dir/OFL_CAPPI_DIR apontando para o lugar
    errado.
    """
    M_LOG.error(f"[x] CAPPI ausente para radar={fargs.radar} "
                f"alcance={fargs.alcance} timestamp={fi_timestamp}: "
                f"{fpth_procurado} (--cappi-dir={fargs.cappi_dir}).")

    ls_caminho_registrado = oc.busca_caminho_cappi_registrado(fconexao, fargs.radar,
                                                              fargs.alcance, fi_timestamp,
                                                              fs_preset)
    if not ls_caminho_registrado:
        return

    if pathlib.Path(ls_caminho_registrado).exists():
        ls_situacao = "existe"
    else:
        ls_situacao = "também ausente"

    M_LOG.error(f"[x] o catálogo registra este CAPPI em {ls_caminho_registrado} "
                f"({ls_situacao} nesta máquina).")

# -------------------------------------------------------------------------------------
def resolve_caminhos_cappi(fconexao: sqlite3.Connection, fargs: argparse.Namespace,
                           fdct_sequencia: dict) -> typing.Optional[list]:
    """
    passo 2: monta o caminho de cada CAPPI de entrada e confere que existe.

    :param fconexao: conexão com o catálogo (só para o diagnóstico)
    :param fargs: argumentos da linha de comando
    :param fdct_sequencia: a sequência (passo 1)

    :returns: caminhos do mais antigo ao mais novo, ou None (já logado) se
              faltar algum
    """
    ls_preset = fdct_sequencia.get("preset")

    llst_caminhos = []

    for li_timestamp in oc.lista_timestamps_de_entrada(fdct_sequencia):
        lpth_cappi = oc.monta_caminho_cappi(fargs.cappi_dir, fargs.radar, fargs.alcance,
                                            li_timestamp, ls_preset)
        if not lpth_cappi.exists():
            _loga_cappi_ausente(fconexao, fargs, li_timestamp, ls_preset, lpth_cappi)
            return None

        llst_caminhos.append(lpth_cappi)

    return llst_caminhos

# -------------------------------------------------------------------------------------
def monta_geometria_radar(fconexao: sqlite3.Connection, fs_radar: str,
                          ft_shape_pilha: tuple) -> typing.Optional[obc.GeometriaRadar]:
    """
    passo 3: posição do radar (catálogo) + raio do mapa (pela grade do CAPPI,
    não pelo alcance nominal: o nwc400v2 tem grade de ±300 km).

    :param fconexao: conexão com o catálogo
    :param fs_radar: código do radar
    :param ft_shape_pilha: shape da pilha de CAPPIs

    :returns: GeometriaRadar, ou None (já logado) se o radar não estiver em
              radar_sites
    """
    lt_posicao = oc.busca_posicao_radar(fconexao, fs_radar)

    if lt_posicao is None:
        M_LOG.error(f"[x] geometria não catalogada para radar={fs_radar} "
                    f"(tabela radar_sites).")
        return None

    return obc.GeometriaRadar(latitude=lt_posicao.latitude,
                              longitude=lt_posicao.longitude,
                              altitude_m=lt_posicao.altitude_m,
                              raio_mapa_km=oc.calcula_raio_da_grade_km(ft_shape_pilha))

# -------------------------------------------------------------------------------------
def calcula_intervalos_relativos(flst_timestamps: list) -> tuple:
    """
    duração de cada intervalo entre CAPPIs de entrada consecutivos, em
    passos nominais (oc.CI_PASSO_NOMINAL_SEGUNDOS): 588 s -> 0.98, 780 s
    -> 1.3. Os backends dividem o movimento medido em cada intervalo por
    esse valor, para que ele vire "pixels por passo nominal" -- a previsão
    sai sempre em passos de CI_PASSO_PREVISAO_MINUTOS.

    :param flst_timestamps: timestamps de entrada (epoch UTC), em ordem

    :returns: tupla com len(flst_timestamps) - 1 valores
    """
    llst_intervalos = []

    for li_anterior, li_seguinte in zip(flst_timestamps[:-1], flst_timestamps[1:]):
        llst_intervalos.append((li_seguinte - li_anterior) / float(oc.CI_PASSO_NOMINAL_SEGUNDOS))

    return tuple(llst_intervalos)

# -------------------------------------------------------------------------------------
def monta_tarefas(fargs: argparse.Namespace, fnp_pilha_dbz: np.ndarray,
                  ft_radar: obc.GeometriaRadar, fi_passo_minutos: int,
                  ft_intervalos_relativos: typing.Optional[tuple]=None) -> list:
    """
    passo 4a: uma tarefa por backend disponível, mais o painel de
    persistência (o primeiro). Entradas idênticas; saída de cada um no seu
    subdiretório <saida>/<nome>/, para que frames de backends diferentes
    nunca se misturem no mesmo GIF.

    :param ft_intervalos_relativos: ver calcula_intervalos_relativos

    :returns: lista de TarefaBackend
    """
    llst_tarefas = []

    # persistência primeiro: é o painel mais à esquerda do mosaico
    for ls_nome_backend in [CS_PAINEL_PERSISTENCIA] + MLST_BACKENDS_DISPONIVEIS:
        lpth_prefixo = pathlib.Path(fargs.saida) / ls_nome_backend / fargs.prefix

        llst_tarefas.append(TarefaBackend(nome_backend=ls_nome_backend,
                                          refletividade_dbz=fnp_pilha_dbz,
                                          radar=ft_radar,
                                          num_passos=CI_NUM_PASSOS_PREVISAO,
                                          passo_minutos=fi_passo_minutos,
                                          prefixo_saida=str(lpth_prefixo),
                                          limiar_dbz=fargs.limiar_dbz,
                                          intervalos_relativos=ft_intervalos_relativos,
                                          limiar_movimento_dbz=fargs.limiar_movimento_dbz))
    return llst_tarefas

# -------------------------------------------------------------------------------------
def executa_backends_em_paralelo(flst_tarefas: list) -> list:
    """
    passo 4b: um processo por backend (processos, não threads: matplotlib e
    cartopy não são thread-safe, e um processo isola a falha do outro).

    :param flst_tarefas: lista de TarefaBackend

    :returns: lista de ResultadoBackend, na mesma ordem
    """
    llst_nomes = [lt_tarefa.nome_backend for lt_tarefa in flst_tarefas]
    M_LOG.info(f"[+] executando {len(flst_tarefas)} backend(s) em paralelo: "
               f"{', '.join(llst_nomes)}...")

    with mp.Pool(processes=len(flst_tarefas)) as lpool:
        return lpool.map(executa_backend, flst_tarefas)

# -------------------------------------------------------------------------------------
def separa_resultados_dos_paineis(flst_resultados: list) -> list:
    """
    tira da lista os painéis extras (persistência): falha num deles só é
    avisada, nunca conta como backend (nem com sucesso, nem com falha).

    :param flst_resultados: lista de ResultadoBackend (backends e painéis)

    :returns: só os resultados dos backends
    """
    llst_backends = []

    for lt_resultado in flst_resultados:
        if lt_resultado.nome_backend not in MDCT_MODULOS_PAINEL:
            llst_backends.append(lt_resultado)
            continue

        if not lt_resultado.sucesso:
            M_LOG.warning(f"[!] painel {lt_resultado.nome_backend} falhou: "
                          f"{lt_resultado.mensagem_erro}")

    return llst_backends

# -------------------------------------------------------------------------------------
def registra_resultados(flst_resultados: list) -> list:
    """
    loga o resultado de cada backend.

    :param flst_resultados: lista de ResultadoBackend

    :returns: nomes dos backends que concluíram com sucesso
    """
    llst_backends_ok = []

    for lt_resultado in flst_resultados:
        if lt_resultado.sucesso:
            M_LOG.info(f"[✓] nowcast via {lt_resultado.nome_backend} concluído.")
            llst_backends_ok.append(lt_resultado.nome_backend)
        else:
            M_LOG.error(f"[x] nowcast via {lt_resultado.nome_backend} falhou: "
                        f"{lt_resultado.mensagem_erro}")

    return llst_backends_ok

# -------------------------------------------------------------------------------------
def grava_referencia(fargs: argparse.Namespace, fdct_sequencia: dict,
                     fi_passo_minutos: int, flst_tarefas: list) -> dict:
    """
    passo 4 (antes dos backends): grava <saida>/referencia.json, com o que o
    oflMakGIF precisa para carimbar o GIF montado: horário de referência
    (última entrada observada, epoch UTC), passo e a ordem dos backends.
    Falha aqui nunca derruba o nowcast (o GIF montado sai sem horário).

    :param fargs: argumentos da linha de comando
    :param fdct_sequencia: a sequência
    :param fi_passo_minutos: passo da previsão
    :param flst_tarefas: lista de TarefaBackend

    :returns: o conteúdo gravado (também guardado no histórico de previsões)
    """
    # "paineis": todas as tarefas, na ordem do mosaico; "backends": só os
    # backends (verificação/histórico)
    llst_paineis = [lt_tarefa.nome_backend for lt_tarefa in flst_tarefas]
    llst_backends = [ls_nome for ls_nome in llst_paineis if ls_nome in MDCT_MODULOS_BACKEND]

    ls_modo = "sequencia"
    if fargs.operacional:
        ls_modo = "operacional"

    ldct_referencia = {"radar": fargs.radar,
                       "alcance": fargs.alcance,
                       "preset": fdct_sequencia.get("preset"),
                       "modo": ls_modo,
                       "limiar_dbz": fargs.limiar_dbz,
                       "limiar_movimento_dbz": fargs.limiar_movimento_dbz,
                       "referencia": fdct_sequencia["input_4"],
                       "target": fdct_sequencia["target"],
                       "timestep_min": fi_passo_minutos,
                       "num_passos": CI_NUM_PASSOS_PREVISAO,
                       "backends": llst_backends,
                       "paineis": llst_paineis}

    lpth_json = pathlib.Path(fargs.saida) / CS_ARQUIVO_REFERENCIA

    try:
        lpth_json.parent.mkdir(parents=True, exist_ok=True)
        ov.grava_json(ldct_referencia, lpth_json)

    except OSError as le_erro:
        M_LOG.warning(f"[!] não gravou {lpth_json}: {le_erro}")

    return ldct_referencia

# < verificação (--verify) >-------------------------------------------------------------

def _carrega_previsoes_gravadas(fs_saida: str, fs_prefixo: str,
                                flst_backends_ok: list) -> dict:
    """
    lê o <saida>/<backend>/<prefixo>.npy de cada backend que concluiu.

    :returns: nome do backend -> previsão em dBZ (backends sem arquivo, que
              não viram chuva, ficam de fora)
    """
    ldct_previsoes = {}

    for ls_nome_backend in flst_backends_ok:
        lpth_previsao = pathlib.Path(fs_saida) / ls_nome_backend / f"{fs_prefixo}.npy"

        if not lpth_previsao.exists():
            M_LOG.warning(f"[!] verificação: {ls_nome_backend} sem previsão (sem chuva?).")
            continue

        ldct_previsoes[ls_nome_backend] = np.load(lpth_previsao)

    return ldct_previsoes

# -------------------------------------------------------------------------------------
def verifica_contra_target(fargs: argparse.Namespace, fdct_sequencia: dict,
                           fnp_ultima_entrada_dbz: np.ndarray, fi_passo_minutos: int,
                           flst_backends_ok: list) -> bool:
    """
    passo 5 (--verify): compara o passo previsto que cai no horário do target
    com o CAPPI observado do target, para cada backend e para a persistência,
    e grava <saida>/verify.json. Falha aqui nunca derruba o nowcast.

    :param fargs: argumentos da linha de comando
    :param fdct_sequencia: a sequência
    :param fnp_ultima_entrada_dbz: último CAPPI de entrada (persistência)
    :param fi_passo_minutos: passo da previsão
    :param flst_backends_ok: backends que concluíram

    :returns: True se a verificação foi gravada
    """
    ls_preset = fdct_sequencia.get("preset")

    lpth_observado = oc.monta_caminho_cappi(fargs.cappi_dir, fargs.radar, fargs.alcance,
                                            fdct_sequencia["target"], ls_preset)
    if not lpth_observado.exists():
        M_LOG.warning(f"[!] verificação: CAPPI do target ausente ({lpth_observado.name}).")
        return False

    ldct_previsoes = _carrega_previsoes_gravadas(fargs.saida, fargs.prefix, flst_backends_ok)

    li_passo = ov.calcula_passo_do_target(fdct_sequencia["input_4"], fdct_sequencia["target"],
                                          fi_passo_minutos)

    ldct_resultado = ov.verifica_previsoes(ldct_previsoes, fnp_ultima_entrada_dbz,
                                           oc.carrega_cappi(lpth_observado), li_passo,
                                           fargs.limiar_dbz)

    # dados da execução, para identificar a linha no histórico (.jsonl)
    ldct_resultado.update({"radar": fargs.radar,
                           "alcance": fargs.alcance,
                           "preset": ls_preset,
                           "quality": fdct_sequencia.get("quality"),
                           "limiar_dbz": fargs.limiar_dbz,
                           "limiar_movimento_dbz": fargs.limiar_movimento_dbz,
                           "target": fdct_sequencia["target"],
                           "timestep_min": fi_passo_minutos})

    ov.grava_json(ldct_resultado, pathlib.Path(fargs.saida) / "verify.json")

    for ls_linha in ov.formata_resumo(ldct_resultado):
        M_LOG.info(f"[=] {ls_linha}")

    return True

# -------------------------------------------------------------------------------------
def _calcula_lead(fdct_referencia: dict, fi_observado: int) -> typing.Optional[int]:
    """
    qual passo de uma previsão guardada cai no horário do volume observado
    agora. O horário tem de bater com o de um passo (± a tolerância do
    espaçamento) e caber no horizonte da previsão.

    :param fdct_referencia: referencia.json da previsão guardada
    :param fi_observado: epoch UTC do volume observado mais novo

    :returns: o passo (1..num_passos), ou None se não há passo comparável
    """
    li_referencia = int(fdct_referencia["referencia"])
    li_passo_minutos = int(fdct_referencia["timestep_min"])

    if fi_observado <= li_referencia:
        return None

    li_passo = ov.calcula_passo_do_target(li_referencia, fi_observado, li_passo_minutos)

    li_diferenca = abs(fi_observado - (li_referencia + li_passo * li_passo_minutos * 60))

    if li_diferenca > ofh.CI_TOLERANCIA_LEAD_SEGUNDOS:
        M_LOG.info(f"[=] verificação: volume {fi_observado} não coincide com nenhum passo "
                   f"da previsão {li_referencia} (diferença de {li_diferenca} s).")
        return None

    if li_passo > int(fdct_referencia["num_passos"]):
        return None

    return li_passo

# -------------------------------------------------------------------------------------
def _verifica_previsao_guardada(fargs: argparse.Namespace, ft_entrada: ofh.PrevisaoGuardada,
                                fi_lead: int, fs_preset_serie: typing.Optional[str],
                                fnp_observado_dbz: np.ndarray) -> typing.Optional[dict]:
    """
    verifica uma previsão do histórico no lead fi_lead contra o observado.
    A persistência é o CAPPI do horário de referência daquela previsão (o
    volume em que ela se baseou).

    :returns: {"lead", "referencia", "backends", "persistencia"}, ou None
              (já logado) se o CAPPI da referência não existe mais
    """
    ls_preset = ft_entrada.dados_referencia.get("preset") or fs_preset_serie

    lpth_persistencia = oc.monta_caminho_cappi(fargs.cappi_dir, fargs.radar, fargs.alcance,
                                               ft_entrada.referencia, ls_preset)
    if not lpth_persistencia.exists():
        M_LOG.warning(f"[!] verificação: CAPPI da referência {ft_entrada.referencia} "
                      f"ausente ({lpth_persistencia.name}); lead +{fi_lead} não verificado.")
        return None

    # o limiar com que AQUELA previsão foi feita (pode ter mudado desde então)
    lf_limiar_dbz = ft_entrada.dados_referencia.get("limiar_dbz", fargs.limiar_dbz)

    ldct_resultado = ov.verifica_previsoes(ofh.carrega_previsoes(ft_entrada),
                                           oc.carrega_cappi(lpth_persistencia),
                                           fnp_observado_dbz, fi_lead, lf_limiar_dbz)

    ldct_resultado["referencia"] = ft_entrada.referencia

    return ldct_resultado

# -------------------------------------------------------------------------------------
def verifica_historico(fargs: argparse.Namespace, fdct_serie: dict,
                       fnp_observado_dbz: np.ndarray) -> bool:
    """
    passo 5 (--verify, modo operacional): não há target -- o volume seguinte
    ainda não existe. Verifica então as previsões das passadas anteriores
    guardadas no histórico (--historico-previsoes) contra o volume mais
    novo desta série, que é observado: a de 1 passada atrás no lead +1, a
    de 2 passadas atrás no lead +2, e assim por diante.

    grava <saida>/verify.json: o topo tem as mesmas chaves do modo por
    sequência, com o MENOR lead verificado (normalmente +1 -- é o que o
    tst_report.sh lê); "por_lead" traz todos ({"1": {...}, "2": {...}}).
    Falha aqui nunca derruba o nowcast.

    :param fargs: argumentos da linha de comando
    :param fdct_serie: a série desta passada
    :param fnp_observado_dbz: o CAPPI mais novo da série (observado)

    :returns: True se a verificação foi gravada
    """
    if fargs.historico_previsoes is None:
        M_LOG.info("[=] verificação: modo operacional sem --historico-previsoes.")
        return False

    li_observado = fdct_serie["input_4"]

    ldct_por_lead = {}

    for lt_entrada in ofh.lista_previsoes(pathlib.Path(fargs.historico_previsoes)):
        li_lead = _calcula_lead(lt_entrada.dados_referencia, li_observado)

        if li_lead is None:
            continue

        # duas previsões no mesmo lead (espaçamento irregular): fica a mais nova
        ldct_resultado = _verifica_previsao_guardada(fargs, lt_entrada, li_lead,
                                                     fdct_serie.get("preset"),
                                                     fnp_observado_dbz)
        if ldct_resultado is not None:
            ldct_por_lead[str(li_lead)] = ldct_resultado

    if not ldct_por_lead:
        M_LOG.info(f"[=] verificação: nenhuma previsão guardada alcança {li_observado}.")
        return False

    llst_leads = sorted(ldct_por_lead, key=int)

    # topo = menor lead (contrato do tst_report.sh); "por_lead" = todos
    ldct_verificacao = dict(ldct_por_lead[llst_leads[0]])
    ldct_verificacao["por_lead"] = ldct_por_lead

    ldct_verificacao.update({"radar": fargs.radar,
                             "alcance": fargs.alcance,
                             "preset": fdct_serie.get("preset"),
                             "quality": 0,
                             "modo": "operacional",
                             "limiar_dbz": fargs.limiar_dbz,
                             "limiar_movimento_dbz": fargs.limiar_movimento_dbz,
                             "target": li_observado,
                             "timestep_min": CI_PASSO_PREVISAO_MINUTOS})

    ov.grava_json(ldct_verificacao, pathlib.Path(fargs.saida) / "verify.json")

    for ls_lead in llst_leads:
        for ls_linha in ov.formata_resumo(ldct_por_lead[ls_lead]):
            M_LOG.info(f"[=] {ls_linha}")

    return True

# < histórico (--historico-previsoes) >--------------------------------------------------

def guarda_no_historico(fargs: argparse.Namespace, fdct_referencia: dict,
                        flst_backends_ok: list) -> None:
    """
    passo 6 (modo operacional, --historico-previsoes): guarda a previsão
    desta passada para as verificações tardias das próximas e apaga do
    histórico as que já passaram do horizonte. Falha aqui nunca derruba o
    nowcast.

    :param fargs: argumentos da linha de comando
    :param fdct_referencia: o referencia.json desta passada
    :param flst_backends_ok: backends que concluíram
    """
    lpth_historico = pathlib.Path(fargs.historico_previsoes)

    ldct_previsoes = _carrega_previsoes_gravadas(fargs.saida, fargs.prefix, flst_backends_ok)

    try:
        ofh.guarda_previsao(lpth_historico, fdct_referencia, ldct_previsoes)

        li_removidas = ofh.remove_previsoes_vencidas(lpth_historico,
                                                     int(fdct_referencia["referencia"]),
                                                     ofh.CI_TOLERANCIA_LEAD_SEGUNDOS)
    except OSError as le_erro:
        M_LOG.warning(f"[!] histórico {lpth_historico}: {le_erro}")
        return

    if li_removidas:
        M_LOG.info(f"[=] histórico: {li_removidas} previsão(ões) vencida(s) apagada(s).")

# < main >-------------------------------------------------------------------------------

def main() -> int:
    """
    gera o nowcast de um par radar/alcance (ver o fluxo no topo do módulo).

    :returns: CI_SAIDA_OK se ao menos um backend concluiu,
              CI_SAIDA_SEM_SERIE_VALIDA se o modo operacional não achou
              série válida, CI_SAIDA_ERRO nos demais casos
    """
    largs = arg_parse()

    lconexao = oc.abre_catalogo_somente_leitura(largs.catalog)

    # 1. série de entrada (operacional) ou sequência
    if largs.operacional:
        ldct_sequencia = busca_serie_operacional(lconexao, largs)

        if ldct_sequencia is None:
            return CI_SAIDA_SEM_SERIE_VALIDA

    else:
        ldct_sequencia = busca_sequencia(lconexao, largs)

        if ldct_sequencia is None:
            return CI_SAIDA_ERRO

    # 2. CAPPIs de entrada
    llst_caminhos = resolve_caminhos_cappi(lconexao, largs, ldct_sequencia)

    if llst_caminhos is None:
        return CI_SAIDA_ERRO

    lnp_pilha_dbz = oc.carrega_pilha_cappi(llst_caminhos)

    # 3. radar
    lt_radar = monta_geometria_radar(lconexao, largs.radar, lnp_pilha_dbz.shape)

    if lt_radar is None:
        return CI_SAIDA_ERRO

    # 4. backends
    if not MLST_BACKENDS_DISPONIVEIS:
        M_LOG.error("[x] nenhum backend de optical flow disponível "
                    "(opencv/pysteps/rainymotion todos ausentes).")
        return CI_SAIDA_ERRO

    # passo da previsão sempre nominal; o espaçamento real vai aos backends
    li_passo_minutos = CI_PASSO_PREVISAO_MINUTOS
    lt_intervalos = calcula_intervalos_relativos(oc.lista_timestamps_de_entrada(ldct_sequencia))

    llst_tarefas = monta_tarefas(largs, lnp_pilha_dbz, lt_radar, li_passo_minutos, lt_intervalos)
    ldct_referencia = grava_referencia(largs, ldct_sequencia, li_passo_minutos, llst_tarefas)

    llst_resultados = executa_backends_em_paralelo(llst_tarefas)
    llst_backends_ok = registra_resultados(separa_resultados_dos_paineis(llst_resultados))

    # 5. verificação
    if largs.verify and largs.operacional:
        verifica_historico(largs, ldct_sequencia, lnp_pilha_dbz[-1])

    elif largs.verify:
        verifica_contra_target(largs, ldct_sequencia, lnp_pilha_dbz[-1], li_passo_minutos,
                               llst_backends_ok)

    # 6. histórico (depois da verificação: esta previsão só será verificada
    #    pelas próximas passadas)
    if largs.historico_previsoes is not None:
        guarda_no_historico(largs, ldct_referencia, llst_backends_ok)

    M_LOG.info("[✓] processamento concluído.\n")

    if not llst_backends_ok:
        return CI_SAIDA_ERRO

    return CI_SAIDA_OK

# -------------------------------------------------------------------------------------
# this is the bootstrap process

if "__main__" == __name__:
    # logger
    logging.basicConfig(level=logging.INFO)

    # run
    sys.exit(main())

# < the end >----------------------------------------------------------------------------
